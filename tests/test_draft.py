"""Drafting: several tokens checked in one pass, and the draft head that
guesses them, proved without any model's weights.

What is proved here, on the small NemoChonk-layout model of
test_nemochonk.py and a draft head written for it:

  * a pass of K tokens gives, bit for bit, the scores and the running state
    of K passes of one token; accepting only the first j guesses leaves the
    model exactly where plain decoding would be
  * the draft head computes what the published description says, against a
    float64 reading written here
  * generating with a drafter -- one that is always right, always wrong,
    right now and then, and the real draft head -- produces the same tokens
    as generating without, greedy and sampled with a seed, and guesses are
    counted as they should be
  * `revo pull` fetches a model's draft head to where the engine finds it

Only a run of the real files says how often the real draft head is right."""
import asyncio
import ctypes
import types

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
from families import Writer  # noqa: E402

import test_nemochonk as T  # noqa: E402
from revo.native import corelib, draft  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")

E, H, V, NH, HD = T.E, T.H, T.V, T.NH, T.HD
LAT, F, NUSED, NL = T.LAT, T.F, T.NUSED, T.NL
DEXP = 10                                 # experts in the draft block
EPS, CLAMP, WSCALE = T.EPS, T.CLAMP, T.WSCALE


def _build_draft(folder, rng, W, own="", quantised=False, name="mtp-tiny-Q8_0.gguf"):
    """Write a draft head for the model whose weights are W: the block after
    its last. own: "" = no embedding or vocabulary matrix in the file,
    "same" = the model's own stored again, "other" = different ones.
    Returns (path, float64 weights)."""
    w = Writer("nemochonk")
    w.set(block_count=NL + 1, nextn_predict_layers=1, context_length=4096,
          embedding_length=E, attention__head_count=NH,
          attention__layer_norm_rms_epsilon=EPS,
          attention__key_length=HD, attention__value_length=HD,
          expert_count=DEXP, expert_used_count=NUSED, expert_shared_count=1,
          expert_weights_scale=WSCALE, expert_weights_norm=True, expert_gating_func=2,
          moe_latent_size=LAT, router_bias_space="score", hyper_connection__count=H)
    D = {}
    Q8 = gguf.GGMLQuantizationType.Q8_0

    def mat(n, *shape, s=None, around=0.0, value=None):
        a = (value if value is not None else
             around + rng.standard_normal(shape) * (s or 1.5 / np.sqrt(shape[-1]))).astype(np.float32)
        if quantised and n.endswith("_exps.weight"):
            q = gguf.quants.quantize(a, Q8)
            D[n] = gguf.quants.dequantize(q, Q8).astype(np.float64).reshape(shape)
            w.tensors.append((n, q, True))
        else:
            D[n] = a.astype(np.float64)
            w.raw_mat(n, a)

    vec = lambda n, k, around=1.0, s=0.2: mat(n, k, s=s, around=around)
    if own == "same":
        mat("token_embd.weight", V, E, value=W["token_embd.weight"])
        mat("output.weight", V, E, value=W["output.weight"])
    elif own == "other":
        mat("token_embd.weight", V, E, s=1.0)
        mat("output.weight", V, E, s=2.0)
    p = f"blk.{NL}."
    mat(p + "nextn.eh_proj.weight", E, 2 * E)
    vec(p + "nextn.enorm.weight", E)
    vec(p + "nextn.hnorm.weight", E)
    vec(p + "nextn.shared_head_norm.weight", E)
    vec(p + "attn_norm.weight", E)
    mat(p + "attn_q.weight", NH * HD, E)
    mat(p + "attn_k.weight", HD, E)
    mat(p + "attn_v.weight", HD, E)
    mat(p + "attn_output.weight", E, NH * HD)
    vec(p + "ffn_norm.weight", E)
    vec(p + "ffn_pre_exp_norm.weight", E)
    mat(p + "ffn_gate_inp.weight", DEXP, E, s=0.25)
    vec(p + "exp_probs_b.bias", DEXP, around=0.0, s=0.3)
    mat(p + "ffn_latent_down.weight", LAT, E)
    mat(p + "ffn_latent_up.weight", E, LAT)
    vec(p + "ffn_routed_norm.weight", LAT)
    mat(p + "ffn_up_exps.weight", DEXP, F, LAT, s=3.0 / np.sqrt(LAT))
    mat(p + "ffn_down_exps.weight", DEXP, LAT, F)
    mat(p + "ffn_up_shexp.weight", F, E, s=3.0 / np.sqrt(E))
    mat(p + "ffn_down_shexp.weight", E, F, s=0.3 / np.sqrt(F))
    folder.mkdir(parents=True, exist_ok=True)
    return w.write(folder / name, V, pre="tekken-num3"), D


def _hidden(W, tokens):
    """What the model's vocabulary matrix is given after each token, float64:
    the reference of test_nemochonk with that matrix replaced by 1."""
    return T._reference(dict(W, **{"output.weight": np.eye(E)}), tokens)


class DraftRef:
    """The draft head in float64, from the published description:
        x   = eh . [norm(e) ; norm(h)]
        res = x + attention(norm(x))            its own keys and values
        out = norm(res + experts(norm(res), routed = norm(x)))"""

    def __init__(self, D, embd, out):
        self.D, self.embd, self.out = D, embd, out
        self.keys, self.vals = {}, {}
        self.p = f"blk.{NL}."

    @staticmethod
    def rms(x, wt):
        return x / np.sqrt(np.mean(x * x) + EPS) * wt

    @staticmethod
    def act(u):
        return np.maximum(CLAMP * np.tanh(u / CLAMP), 0.0) ** 2

    def step(self, token, h, pos, first=0, full=True):
        D, p = self.D, self.p
        e = self.embd[token]
        x = D[p + "nextn.eh_proj.weight"] @ np.concatenate(
            [self.rms(e, D[p + "nextn.enorm.weight"]), self.rms(h, D[p + "nextn.hnorm.weight"])])
        cur = self.rms(x, D[p + "attn_norm.weight"])
        self.keys[pos] = D[p + "attn_k.weight"] @ cur
        self.vals[pos] = D[p + "attn_v.weight"] @ cur
        if not full:
            return None, None
        q = (D[p + "attn_q.weight"] @ cur).reshape(NH, HD)
        K = np.stack([self.keys[i] for i in range(first, pos + 1)])
        Vs = np.stack([self.vals[i] for i in range(first, pos + 1)])
        att = np.empty((NH, HD))
        for i in range(NH):
            sc = K @ q[i] / np.sqrt(HD)
            pr = np.exp(sc - sc.max())
            att[i] = (pr / pr.sum()) @ Vs
        res = x + D[p + "attn_output.weight"] @ att.reshape(-1)
        cur = self.rms(res, D[p + "ffn_norm.weight"])
        routed = self.rms(x, D[p + "ffn_pre_exp_norm.weight"])
        probs = 1.0 / (1.0 + np.exp(-(D[p + "ffn_gate_inp.weight"] @ routed)))
        idx = np.argsort(-(probs + D[p + "exp_probs_b.bias"]))[:NUSED]
        wt = probs[idx]
        wt = wt / max(wt.sum(), 6.103515625e-5) * WSCALE
        lat = D[p + "ffn_latent_down.weight"] @ routed
        up, down = D[p + "ffn_up_exps.weight"], D[p + "ffn_down_exps.weight"]
        mixd = sum(wj * (down[ei] @ self.act(up[ei] @ lat)) for wj, ei in zip(wt, idx))
        mixd = self.rms(mixd, D[p + "ffn_routed_norm.weight"])
        f = D[p + "ffn_latent_up.weight"] @ mixd \
            + D[p + "ffn_down_shexp.weight"] @ self.act(D[p + "ffn_up_shexp.weight"] @ cur)
        out = self.rms(res + f, D[p + "nextn.shared_head_norm.weight"])
        return out, self.out @ out


def _scores(d, token, n):
    """d.propose(token, n) with the scores of every step kept."""
    kept = []
    run = d._run

    def spy(e, h, pos, want, logits=None):
        run(e, h, pos, want, logits)
        if logits is not None:
            kept.append(logits.astype(np.float64).copy())
    d._run = spy
    try:
        toks = d.propose(token, n)
    finally:
        d._run = run
    return toks, kept


@pytest.mark.parametrize("own", ["", "same", "other"])
def test_draft_head_matches_float64(tmp_path, own):
    from revo.native.fast import FastModel
    rng = np.random.default_rng(41)
    (tmp_path / "q").mkdir()
    path, W = T._build(tmp_path / "q", rng)
    dpath, D = _build_draft(tmp_path / "draft", rng, W, own=own)
    assert draft.find_draft_file(path) == dpath
    tokens = [int(x) for x in rng.integers(0, V, 14)]
    hs = _hidden(W, tokens)
    m = FastModel(path, n_ctx=64, n_threads=2, device="cpu")
    try:
        d = m.make_drafter(lookup=False)
        assert d is not None, m.draft_note
        # the file's own embedding and vocabulary matrix are used only when
        # they are not the model's stored again
        assert (d.own_embd, d.own_out) == ((own == "other"),) * 2
        if own == "same":
            assert min(d.same.values()) > 0.999
        if own == "other":
            assert max(d.same.values()) < 0.5
        src = D if own == "other" else W
        ref = DraftRef(D, src["token_embd.weight"], src["output.weight"])
        zero = np.zeros(E)
        for p, t in enumerate(tokens):
            if p >= 2:
                # guess three tokens ahead before the model takes token p
                toks, got = _scores(d, t, 3)
                chain = DraftRef(D, ref.embd, ref.out)
                chain.keys, chain.vals = dict(ref.keys), dict(ref.vals)
                h, tok = hs[p - 1], t
                for i in range(3):
                    h, want = chain.step(tok, h, p + i)
                    err = np.abs(got[i] - want).max() / np.abs(want).max()
                    assert err < 1e-3, (own, p, i, err)          # measured: 3e-5
                    assert toks[i] == int(want.argmax())
                    tok = toks[i]
            m.forward([t])                                       # the model moves on
            ref.step(t, hs[p - 1] if p else zero, p, full=False)
            # the model's final state, as the draft head is handed it
            assert np.abs(d.H[p] - hs[p]).max() < 1e-3 * np.abs(hs[p]).max()
        assert d.filled == len(tokens) and d.first == 0
    finally:
        m.close()


def test_draft_head_follows_the_model_back_and_over_gaps(tmp_path):
    """After the model goes back, and after it has taken tokens the drafter
    did not see, the drafter's guesses are still the reference's for the
    history it does hold."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(43)
    (tmp_path / "q").mkdir()
    path, W = T._build(tmp_path / "q", rng)
    _, D = _build_draft(tmp_path / "draft", rng, W)
    tokens = [int(x) for x in rng.integers(0, V, 12)]
    other = [int(x) for x in rng.integers(0, V, 6)]
    m = FastModel(path, n_ctx=64, n_threads=2, device="cpu")
    try:
        m.forward(tokens[:5])              # read before any drafter is attached
        d = m.make_drafter(lookup=False)
        assert d.propose(tokens[5], 2) == []          # it has seen nothing yet
        m.forward([tokens[5]])
        assert d.first == 6 and d.propose(tokens[6], 2)      # from here on it can
        for t in tokens[6:]:
            m.forward([t])
        hs = _hidden(W, tokens)
        ref = DraftRef(D, W["token_embd.weight"], W["output.weight"])
        for p in range(6, 12):
            ref.step(tokens[p], hs[p - 1], p, full=False)
        m.snapshot()
        nxt = other[0]
        toks, got = _scores(d, nxt, 2)
        h, want = ref.step(nxt, hs[11], 12, first=6)
        assert np.abs(got[0] - want).max() < 1e-3 * np.abs(want).max()
        assert toks[0] == int(want.argmax())
        # on, then back to the snapshot: the same guess again
        for t in other:
            m.forward([t])
        assert m.truncate(12) == 12 and d.filled == 12
        toks2, got2 = _scores(d, nxt, 2)
        assert toks2 == toks and np.array_equal(got2[0], got[0])
        m.reset()
        assert d.filled == 0 and d.first == 0
    finally:
        m.close()


def _pair(path, **kw):
    from revo.native.fast import FastModel
    return (FastModel(path, n_ctx=96, n_threads=2, device="cpu", **kw),
            FastModel(path, n_ctx=96, n_threads=2, device="cpu", **kw))


def _same_state(a, b):
    return (a.pos == b.pos and np.array_equal(a.rS, b.rS) and np.array_equal(a.rconv, b.rconv)
            and np.array_equal(a.kq[:, :a.pos], b.kq[:, :b.pos])
            and np.array_equal(a.vq[:, :a.pos], b.vq[:, :b.pos])
            and np.array_equal(a.ks[:, :a.pos], b.ks[:, :b.pos])
            and np.array_equal(a.vs[:, :a.pos], b.vs[:, :b.pos]))


@pytest.mark.parametrize("where", ["memory", "drive"])
@pytest.mark.parametrize("K", [2, 3, 4, 8])
def test_k_tokens_in_one_pass_equal_k_passes(tmp_path, monkeypatch, K, where):
    """Scores for every position and all the running state afterwards, bit
    for bit; with the experts in memory and read from the drive."""
    rng = np.random.default_rng(100 + K)
    path, _ = T._build(tmp_path, rng, quantised=True)
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1" if where == "drive" else "0")
    # read from the drive the two models' caches come to hold different
    # experts in different slots; the numbers must not depend on that
    a, b = _pair(path, ram_cap_gb=1e-4 if where == "drive" else 0)
    try:
        assert bool(a.xc_slots) == (where == "drive") and a.multi_max() >= 8
        tokens = [int(x) for x in rng.integers(0, V, 6 * K + 3)]
        a.forward(tokens[:3]); b.forward(tokens[:3])
        for i in range(3, len(tokens), K):
            want = np.concatenate([a.forward([t]) for t in tokens[i:i + K]])
            got = b.decode_multi(tokens[i:i + K])
            assert b.pos == i + 1 and b.multi_pending() == K - 1
            for _ in range(K - 1):
                b.multi_accept()
            assert b.multi_pending() == 0
            assert np.array_equal(got, want), (K, where, i)
            assert _same_state(a, b), (K, where, i)
        assert a.tokens_run == b.tokens_run
    finally:
        a.close(); b.close()


@pytest.mark.parametrize("where", ["memory", "drive"])
def test_k_tokens_in_one_pass_with_the_published_expert_formats(tmp_path, monkeypatch, where):
    """The experts as the real file stores them (2-bit up, 1-bit down, 256
    wide in and out), which go through a kernel of their own; and with the
    faster routes of the one-token pass turned off, which it must equal
    either way."""
    monkeypatch.setattr(T, "LAT", 256)
    monkeypatch.setattr(T, "F", 512)
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1" if where == "drive" else "0")
    rng = np.random.default_rng(91)
    path, _ = T._build(tmp_path, rng, packed=(16, 19))
    a, b = _pair(path, ram_cap_gb=1e-4 if where == "drive" else 0)
    try:
        tokens = [int(x) for x in rng.integers(0, V, 40)]
        i = 0
        for opt, K in ((15, 3), (0, 4), (15, 2), (5, 3)):
            for _ in range(3):
                a.lib.rc_nemo_opt(opt)
                want = np.concatenate([a.forward([t]) for t in tokens[i:i + K]])
                a.lib.rc_nemo_opt(15)
                got = b.decode_multi(tokens[i:i + K])
                for _ in range(K - 1):
                    b.multi_accept()
                assert np.array_equal(got, want), (opt, K)
                assert _same_state(a, b)
                i += K
    finally:
        a.lib.rc_nemo_opt(15)
        a.close(); b.close()


@pytest.mark.parametrize("K", [2, 3, 4])
def test_a_wrong_guess_is_taken_back_exactly(tmp_path, K):
    """The first j of K - 1 guesses right, for every j: after taking those
    and dropping the rest, the state and every later score are plain
    decoding's."""
    rng = np.random.default_rng(200 + K)
    path, _ = T._build(tmp_path, rng)
    a, b = _pair(path)
    try:
        tokens = [int(x) for x in rng.integers(0, V, 60)]
        a.forward(tokens[:4]); b.forward(tokens[:4])
        i = 4
        for rnd in range(8):
            j = rnd % K                                   # guesses that are right
            guess = list(tokens[i + 1:i + K])
            for g in range(j, K - 1):
                guess[g] = (guess[g] + 1 + rnd) % V           # wrong from the j-th on
            got = b.decode_multi([tokens[i]] + guess)
            for _ in range(j):
                b.multi_accept()
            want = np.concatenate([a.forward([t]) for t in tokens[i:i + j + 1]])
            # scores up to and including the one the correcting token is chosen from
            assert np.array_equal(got[:j + 1], want), (K, j)
            if j < K - 1:
                b.multi_drop()
            assert _same_state(a, b), (K, j)
            i += j + 1
            # ... and plain decoding from here agrees
            assert np.array_equal(a.forward([tokens[i]]), b.forward([tokens[i]]))
            assert _same_state(a, b)
            i += 1
        # anything that moves the model voids what is pending
        b.decode_multi(tokens[i:i + K]); a.forward([tokens[i]])
        with pytest.raises(ValueError):
            b.multi_drop() or b.multi_accept()
        assert _same_state(a, b)
        b.decode_multi(tokens[i + 1:i + 1 + K]); a.forward([tokens[i + 1]])
        assert np.array_equal(a.forward([tokens[i + 2]]), b.forward([tokens[i + 2]]))
        assert b.multi_pending() == 0 and _same_state(a, b)
    finally:
        a.close(); b.close()


# -- the loop ---------------------------------------------------------------
class Scripted(draft.Drafter):
    """Guesses from a script: right(i) says whether its guess for the i-th
    generated token is the true one."""
    name = "scripted"

    def __init__(self, truth, right, lie=None):
        self.truth, self.right, self.at = truth, right, 0
        self.lie = lie or (lambda t: (t + 1) % V)

    def propose(self, token, n):
        # `token` is the at-th generated token; guess the ones after it
        out = []
        for i in range(self.at + 1, min(self.at + 1 + n, len(self.truth))):
            t = self.truth[i]
            if not self.right(i):
                out.append(self.lie(t))
                break                     # after a wrong guess the rest are worthless
            out.append(t)
        return out


def _generate(m, prompt, n, sampler_kw, spec=None, drafter=None):
    """The engine's loop: every token chosen from the model's scores."""
    from revo.native.sampling import Sampler
    m.reset()
    sampler = Sampler(**sampler_kw)
    logits = m.forward(prompt)
    out = []
    for _ in range(n):
        nxt = int(sampler(logits[-1], recent=out))
        if drafter is not None:
            drafter.at = len(out)
        out.append(nxt)
        logits = spec.step(nxt) if spec else m.forward([nxt])
    if spec:
        spec.finish()
    return out


SAMPLING = {"greedy": dict(temperature=0.0, repeat_penalty=1.0),
            "seeded": dict(temperature=1.3, top_p=0.95, top_k=40, repeat_penalty=1.1, seed=7)}


@pytest.mark.parametrize("how", ["greedy", "seeded"])
@pytest.mark.parametrize("ahead", [1, 2, 3])
def test_generating_with_a_drafter_gives_the_same_tokens(tmp_path, how, ahead):
    rng = np.random.default_rng(300)
    path, _ = T._build(tmp_path, rng)
    a, b = _pair(path)
    try:
        prompt = [int(x) for x in rng.integers(0, V, 5)]
        N = 40
        truth = _generate(a, prompt, N, SAMPLING[how])
        assert len(set(truth)) > 5
        K = ahead + 1
        cases = {
            "always right": (lambda i: True, None),
            "always wrong": (lambda i: False, None),
            "every seventh wrong": (lambda i: i % 7 != 0, None),
            "mostly wrong": (lambda i: i % 5 == 0, None),
        }
        for name, (right, _) in cases.items():
            d = Scripted(truth, right)
            spec = draft.Speculator(b, d, ahead)
            got = _generate(b, prompt, N, SAMPLING[how], spec, d)
            assert got == truth, (name, how, ahead)
            assert _same_state(a, b), name
            s = spec.stats()
            if name == "always right":
                # every pass but the last yields K tokens; the script has
                # nothing to offer for the very last token
                assert s["passes"] == -(-(N - 1) // K)
                assert s["plain"] == (1 if (N - 1) % K == 0 else 0)
                assert s["accepted"] == s["proposed"] == N - s["passes"] - s["plain"]
            if name == "always wrong":
                assert s["accepted"] == 0 and s["passes"] == N - 1 and s["proposed"] == N - 1
            if name == "every seventh wrong":
                assert 0 < s["accepted"] < s["proposed"]
        # choosing the number of guesses by itself changes nothing either
        d = Scripted(truth, lambda i: i % 4 != 0)
        spec = draft.Speculator(b, d, 0)
        assert _generate(b, prompt, N, SAMPLING[how], spec, d) == truth
        assert _same_state(a, b)
    finally:
        a.close(); b.close()


@pytest.mark.parametrize("how", ["greedy", "seeded"])
def test_generating_with_the_draft_head_gives_the_same_tokens(tmp_path, monkeypatch, how):
    """The real drafter, also with the experts (the model's and the draft
    block's) read from the drive."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(400)
    (tmp_path / "q").mkdir()
    path, W = T._build(tmp_path / "q", rng, quantised=True)
    _build_draft(tmp_path / "draft", rng, W, quantised=True)
    prompt = [int(x) for x in rng.integers(0, V, 6)]
    for where in ("memory", "drive"):
        monkeypatch.setenv("REVO_EXPERT_CACHE", "1" if where == "drive" else "0")
        kw = dict(n_ctx=96, n_threads=2, device="cpu", ram_cap_gb=1e-4 if where == "drive" else 0)
        a, b = FastModel(path, **kw), FastModel(path, **kw)
        try:
            truth = _generate(a, prompt, 36, SAMPLING[how])
            d = b.make_drafter(lookup=False)        # the head alone
            assert d is not None, b.draft_note
            assert d.on_drive == (where == "drive") and bool(d.xc_slots) == d.on_drive
            assert d.ram_bytes > 0
            for ahead in (1, 3, 0):
                spec = draft.Speculator(b, d, ahead)
                got = _generate(b, prompt, 36, SAMPLING[how], spec)
                s = spec.stats()
                assert got == truth, (how, where, ahead)
                assert _same_state(a, b)
                assert s["proposed"] > 0 and s["passes"] > 0
                assert 0 <= s["accepted"] <= s["proposed"]
        finally:
            a.close(); b.close()


def test_the_speculator_keeps_to_what_pays():
    """Left to choose, it stops guessing when guesses are wrong or a pass
    with guesses costs too much, and guesses far ahead when they are cheap
    and right -- judged by its own clock."""
    class Model:
        n_ctx, pos = 10 ** 9, 0
        def __init__(self, cost, speed):
            self.t, self._p = 0.0, 0
            self.cost = lambda n: cost(n) * speed(self.pos)
        def multi_max(self): return 8
        def multi_pending(self): return self._p
        def multi_drop(self): self._p = 0
        def multi_accept(self): self._p -= 1; self.pos += 1
        def forward(self, toks): self.t += self.cost(0); self.pos += 1; return np.zeros((1, 4), np.float32)
        def decode_multi(self, toks):
            self.t += self.cost(len(toks) - 1); self.pos += 1; self._p = len(toks) - 1
            return np.zeros((len(toks), 4), np.float32)

    class D(draft.Drafter):
        def __init__(self, p): self.rng, self.p = np.random.default_rng(1), p
        def propose(self, token, n): return [1 if self.rng.random() < self.p else 2 for _ in range(n)]

    def run(cost, p, steps=600, speed=lambda pos: 1.0):
        m = Model(cost, speed)
        s = draft.Speculator(m, D(p), 0, clock=lambda: m.t)
        used = []
        for _ in range(steps):
            before = s.passes + s.plain
            s.step(1)                    # the "model" always chooses token 1
            if s.passes + s.plain != before:
                used.append(len(s.pending))
        return np.bincount(used[-200:], minlength=4) / len(used[-200:])

    cheap = lambda n: 1.0 + 0.15 * n
    dear = lambda n: 1.0 + 0.6 * n
    assert run(cheap, 0.9)[3] > 0.8          # right and cheap: as far as allowed
    assert run(dear, 0.5)[0] > 0.8           # dear and often wrong: none
    assert run(cheap, 0.05)[0] > 0.8         # cheap but wrong: none
    assert run(dear, 0.97)[1:].sum() > 0.8   # dear but nearly always right: still worth it
    # the machine dropping to a fifth of its speed, and coming back, changes neither
    lurch = lambda pos: 5.0 if 150 < pos % 400 < 300 else 1.0
    assert run(cheap, 0.9, 900, lurch)[3] > 0.8
    assert run(dear, 0.5, 900, lurch)[0] > 0.8


# -- the engine ---------------------------------------------------------------
def test_the_engine_drafts_by_itself_and_can_be_told_not_to(tmp_path, monkeypatch):
    """CoreEngine picks the draft head up from beside the model, says so,
    counts how often it was right, and gives the same reply as without."""
    from revo.config import Config
    from revo.engine import core as core_mod
    from revo.engine.base import GenParams
    rng = np.random.default_rng(500)
    (tmp_path / "q").mkdir()
    path, W = T._build(tmp_path / "q", rng)
    _build_draft(tmp_path / "draft", rng, W)
    monkeypatch.setattr(core_mod, "state_dir", lambda: tmp_path)
    monkeypatch.setattr(core_mod.CoreEngine, "_warm_experts", lambda self: None)
    monkeypatch.setattr(core_mod.CoreEngine, "_save_hot_experts", lambda self: None)
    plan = types.SimpleNamespace(ctx=96, model=types.SimpleNamespace(alias="tiny", repo="x/tiny"),
                                 quant="f32")

    async def reply(env_draft, env_ahead, seed):
        monkeypatch.setenv("REVO_DRAFT", env_draft)
        monkeypatch.setenv("REVO_DRAFT_AHEAD", env_ahead)
        cfg = Config()
        cfg.temp_pause_c = 0.0
        cfg.battery_full_speed = False
        eng = core_mod.CoreEngine(plan, path, cfg, n_ctx=96, threads=2)
        log = []
        await eng.start(on_log=log.append)
        try:
            # every token must be writable as text for the tokenizer: say what to read
            eng.model.tok.encode = lambda text: [3, 1, 4, 1, 5, 9, 2, 6]
            eng.model.tok.stop_ids = lambda: set()
            params = GenParams(max_tokens=30, temperature=0.9 if seed else 0.0, seed=seed,
                               thinking=False)
            ids, done = [], None
            real = eng.model.tok.decode_bytes
            eng.model.tok.decode_bytes = lambda t: (ids.append(int(t)), real(t))[1]
            async for ch in eng.chat([{"role": "user", "content": "x"}], params):
                if ch.done:
                    done = ch
            return ids, done, log, dict(eng.draft_stats), eng.drafter is not None
        finally:
            await eng.stop()

    for seed in (0, 11):
        plain, done0, log0, st0, on0 = asyncio.run(reply("0", "", seed))
        assert not on0 and not any("draft" in ln for ln in log0)
        assert "draft_proposed" not in done0.timings and st0["proposed"] == 0
        for ahead in ("1", "3", ""):
            got, done, log, st, on = asyncio.run(reply("1", ahead, seed))
            assert on and sum("drafting with lookup" in ln and "then the model's draft head" in ln
                              for ln in log) == 1
            assert got == plain and len(got) == 30
            assert done.usage["completion_tokens"] == 30
            assert done.timings["draft_proposed"] == st["proposed"] > 0
            assert done.timings["draft_accepted"] == st["accepted"] <= st["proposed"]
            assert done.timings["predicted_n"] == 30 and done.timings["predicted_per_second"] > 0


def test_no_draft_head_no_drafting(tmp_path):
    from revo.native.fast import FastModel
    rng = np.random.default_rng(5)
    path, W = T._build(tmp_path, rng)
    m = FastModel(path, n_ctx=64, n_threads=2, device="cpu")
    try:
        assert m.make_drafter(lookup=False) is None and "no draft head" in m.draft_note
        # a draft head for another shape of model is refused, with the reason
        dpath, _ = _build_draft(tmp_path / "draft", rng, W)
        bad = Writer("nemochonk")
        bad.set(block_count=NL + 1, nextn_predict_layers=1, embedding_length=E * 2)
        bad.raw_mat(f"blk.{NL}.nextn.eh_proj.weight", np.zeros((E, 2 * E), np.float32))
        other = bad.write(tmp_path / "draft" / "mtp-other-Q8_0.gguf", V, pre="tekken-num3")
        assert m.make_drafter(other, lookup=False) is None and "embedding_length" in m.draft_note
        assert isinstance(m.make_drafter(dpath, lookup=False), draft.MtpDrafter)
        # by itself the model looks back in the conversation first, then asks the head
        m.attach_drafter(None)
        both = m.make_drafter(dpath)
        assert both.name == "lookup + draft head" and m.draft_note == ""
    finally:
        m.close()


# -- fetching it ----------------------------------------------------------------
def test_pull_fetches_the_draft_head_to_where_the_engine_looks(tmp_path, monkeypatch):
    """No network: the repo listing and the download are stand-ins."""
    import sys
    from revo import cli, hub
    from revo.config import Config
    monkeypatch.setenv("REVO_MODELS", str(tmp_path / "models"))
    monkeypatch.delenv("REVO_DRAFT", raising=False)
    repo = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"
    tree = [
        {"path": "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_M.gguf", "size": 30_000_000_000},
        {"path": "MTP/mtp-NemoChonk-Nano-95B-A7B-Preview-Q4_K_M.gguf", "size": 2_100_000_000},
        {"path": "MTP/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "size": 3_500_000_000},
        {"path": "MTP/dflash-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "size": 900_000_000},
    ]
    monkeypatch.setattr(hub, "fetch_tree", lambda *a, **k: tree)
    heads = hub.list_draft_heads(repo)
    assert len(heads) == 3 and len(hub.list_ggufs(repo)) == 1
    head = hub.best_draft_head(heads)
    assert head.path.endswith("mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf")
    # without a Q8_0 one, the most exact MTP head
    assert hub.best_draft_head([h for h in heads if h is not head]).quant == "q4_k_m"
    assert hub.best_draft_head([]) is None

    fetched = []

    def fake_download(repo_id, filename, local_dir, revision):
        from pathlib import Path
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"GGUF")
        fetched.append((repo_id, filename))
        return str(p)
    monkeypatch.setitem(sys.modules, "huggingface_hub",
                        types.SimpleNamespace(hf_hub_download=fake_download))
    said = []
    for fn in ("info", "ok", "warn", "error"):
        monkeypatch.setattr(cli.ui, fn, lambda msg, *a, **k: said.append(str(msg)))
    spec = types.SimpleNamespace(alias="nano", repo=repo, draft_repo="", arch="nemochonk")
    main = hub.list_ggufs(repo)[0]
    cfg = Config()
    args = lambda **kw: types.SimpleNamespace(**{"dry_run": False, "no_draft": False, **kw})

    # a dry run names it and fetches nothing
    assert cli.pull_draft_head(cfg, spec, main, args(dry_run=True), 100.0).path == head.path
    assert not fetched and any("would also download its draft head" in s for s in said)
    # told not to, in each of the three ways
    assert cli.pull_draft_head(cfg, spec, main, args(no_draft=True), 100.0) is None
    monkeypatch.setenv("REVO_DRAFT", "0")
    assert cli.pull_draft_head(cfg, spec, main, args(), 100.0) is None
    monkeypatch.delenv("REVO_DRAFT")
    off = Config()
    off.draft = False
    assert cli.pull_draft_head(off, spec, main, args(), 100.0) is None
    # an architecture the engine has no drafter for: left alone
    qwen = types.SimpleNamespace(alias="q", repo=repo, draft_repo="", arch="qwen35moe")
    assert cli.pull_draft_head(cfg, qwen, main, args(), 100.0) is None
    # no room on the disk: the model still runs
    assert cli.pull_draft_head(cfg, spec, main, args(), 1.0) is None
    assert not fetched and any("no room for the draft head" in s for s in said)

    # the real thing
    model_file = hub.local_path(repo, main.quant) / "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_M.gguf"
    model_file.parent.mkdir(parents=True)
    model_file.write_bytes(b"GGUF")
    got = cli.pull_draft_head(cfg, spec, main, args(), 100.0)
    assert fetched == [(repo, head.path)]
    assert got == hub.draft_dir(repo) / "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" and got.is_file()
    # the engine finds it from the model's path; the model is still found as the model
    assert draft.find_draft_file(model_file) == got
    assert hub.find_local(repo, main.quant) == model_file
    assert hub.find_local(repo, draft_head=True) == got
    assert [x[2] for x in hub.installed()] == [model_file]        # a head is not listed as a model
    # and it is not fetched twice
    assert cli.pull_draft_head(cfg, spec, main, args(), 100.0) == got and len(fetched) == 1
    # REVO_DRAFT_FILE names one outright
    monkeypatch.setenv("REVO_DRAFT_FILE", str(model_file))
    assert draft.find_draft_file(model_file) == model_file
