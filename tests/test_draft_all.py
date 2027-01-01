"""Drafting for every model, proved without any model's weights.

Three things are new beside tests/test_draft.py (which proves the loop and
NemoChonk's pass):

  * a pass over several tokens for the models the general token path runs
    (rc_decode_k). multi.check_multi shows, per architecture, that K tokens
    in one pass are K passes of one, bit for bit in scores and state, in
    memory and with the experts read from the drive, and that guesses are
    taken back exactly. The family tests (test_families, test_glm) call it
    through families.compare for DeepSeek / Kimi / GLM latent attention,
    GLM-4 MoE, Seed-OSS, Mistral 3 and 4, Gemma 3, Phi and Llama 4; here it
    is called for the Qwen3.5 layout, plain Qwen3 / Qwen2 / Llama in packed
    weights (the fast one-token path, rc_decode), Qwen3 MoE, Granite,
    gpt-oss, Muse Glimmer and the older delta-net layout. Qwen4 has no such
    pass and must say so.
  * LookupDrafter: guesses what followed the same tokens earlier.
  * ModelDrafter: a second, small model with the same tokenizer drafts.

and the whole loop gives the tokens plain decoding gives, greedy and sampled
with a seed, with each of them.

No small Qwen3.5 model is at hand, so ModelDrafter is only ever run here on
a made-up pair (a "big" and a "small" random model with one vocabulary):
that shows the bookkeeping is right, not how often a real small model
guesses what a real big one says.
"""
from __future__ import annotations

import asyncio
import types

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
from families import Writer  # noqa: E402
from multi import check_multi, same_state  # noqa: E402

import test_prompt_batch as P  # noqa: E402
from revo.native import corelib, draft  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")

Q4K = int(gguf.GGMLQuantizationType.Q4_K)
LOAD = dict(n_threads=2, device="cpu")


def _q4k(rng, *shape, scale=None):
    """Q4_K bytes written directly (see test_prompt_batch._build)."""
    nb = shape[-1] // 256
    raw = np.frombuffer(rng.bytes(int(np.prod(shape[:-1])) * nb * 144),
                        dtype=np.uint8).reshape(-1, 144).copy()
    d = (scale or 1.0 / np.sqrt(shape[-1])) / 150.0
    raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
    raw[:, 2:4] = np.frombuffer(np.float16(7.5 * d).tobytes(), dtype=np.uint8)
    return raw.reshape(*shape[:-1], nb * 144)


def _tiny(tmp_path, rng, arch, *, packed=False, moe=False, bias=False, norms=True,
          extra=None, name=None, V=61, NL=3, seed_out=None):
    """A small plain transformer in `arch`'s layout. packed: Q4_K weights
    (and sizes in whole blocks), else float32."""
    E, NH, NKV, HD, FF = (256, 4, 2, 64, 256) if packed else (96, 4, 2, 32, 160)
    NEXP, NUSED = 6, 2
    w = Writer(arch)
    w.set(block_count=NL, context_length=512, embedding_length=E, feed_forward_length=FF,
          attention__head_count=NH, attention__head_count_kv=NKV, attention__key_length=HD,
          attention__value_length=HD, attention__layer_norm_rms_epsilon=1e-6,
          rope__freq_base=10000.0, **(extra or {}))
    if moe:
        w.set(expert_count=NEXP, expert_used_count=NUSED, expert_feed_forward_length=FF)

    def mat(n, *shape, s=None):
        if packed:
            w.tensors.append((n, _q4k(rng, *shape, scale=s), Q4K))
        else:
            w.raw_mat(n, rng.standard_normal(shape) * (s or 1 / np.sqrt(shape[-1])))
    vec = lambda n, *k, around=1.0, s=0.1: w.vec(n, around + s * rng.standard_normal(k))
    mat("token_embd.weight", V, E, s=1.0)
    mat("output.weight", V, E)
    vec("output_norm.weight", E)
    for L in range(NL):
        p = f"blk.{L}."
        vec(p + "attn_norm.weight", E)
        vec(p + "ffn_norm.weight", E)
        mat(p + "attn_q.weight", NH * HD, E)
        mat(p + "attn_k.weight", NKV * HD, E)
        mat(p + "attn_v.weight", NKV * HD, E)
        mat(p + "attn_output.weight", E, NH * HD)
        if bias:
            for nm, k in (("attn_q", NH * HD), ("attn_k", NKV * HD), ("attn_v", NKV * HD)):
                vec(p + nm + ".bias", k, around=0.0, s=0.3)
            if bias == "all":
                vec(p + "attn_output.bias", E, around=0.0, s=0.3)
        if norms:
            vec(p + "attn_q_norm.weight", HD)
            vec(p + "attn_k_norm.weight", HD)
        if arch == "gpt-oss":
            vec(p + "attn_sinks.weight", NH, around=0.0, s=1.0)
        if moe:
            vec(p + "ffn_gate_inp.weight", NEXP, E, around=0.0, s=0.3)
            mat(p + "ffn_gate_exps.weight", NEXP, FF, E)
            mat(p + "ffn_up_exps.weight", NEXP, FF, E)
            mat(p + "ffn_down_exps.weight", NEXP, E, FF)
            if arch == "gpt-oss":
                vec(p + "ffn_gate_inp.bias", NEXP, around=0.0, s=0.3)
                vec(p + "ffn_gate_exps.bias", NEXP, FF, around=0.0, s=0.2)
                vec(p + "ffn_up_exps.bias", NEXP, FF, around=0.0, s=0.2)
                vec(p + "ffn_down_exps.bias", NEXP, E, around=0.0, s=0.2)
        else:
            mat(p + "ffn_gate.weight", FF, E)
            mat(p + "ffn_up.weight", FF, E)
            mat(p + "ffn_down.weight", E, FF)
    return w.write(tmp_path / (name or f"tiny-{arch}.gguf"), V), V


def _old_delta(tmp_path, rng):
    """The Qwen3.5 stand-in of test_prompt_batch, as a file."""
    return P._build(tmp_path, rng), P.VOCAB


# -- a pass over several tokens, per architecture -------------------------------
def test_qwen35_layout_k_tokens_in_one_pass(tmp_path):
    """Delta-net layers, gated attention, a mixture of experts with a shared
    expert: the owner's daily model. In memory and from the drive."""
    path, V = _old_delta(tmp_path, np.random.default_rng(11))
    assert check_multi(path, V, **LOAD)


@pytest.mark.parametrize("arch,kw,fast_path", [
    ("qwen3", dict(packed=True), True),
    ("qwen2", dict(packed=True, bias=True, norms=False), True),
    ("llama", dict(packed=True, norms=False), True),
    ("qwen3moe", dict(packed=True, moe=True), True),
    ("qwen3", dict(), False),
    ("qwen3moe", dict(moe=True), False),
    ("llama", dict(norms=False), False),
    ("granite", dict(norms=False, extra=dict(embedding_scale=12.0, logit_scale=8.0,
                                             residual_scale=0.22, attention__scale=0.0156)), False),
    ("gpt-oss", dict(moe=True, bias="all", norms=False,
                     extra=dict(attention__sliding_window=7)), False),
])
def test_plain_layouts_k_tokens_in_one_pass(tmp_path, arch, kw, fast_path):
    """Dense and mixture-of-experts transformers. With packed weights in
    whole blocks a token goes through rc_decode, the short form of the
    general path: the pass over several must give its bits too."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(21)
    path, V = _tiny(tmp_path, rng, arch, **kw)
    m = FastModel(path, n_ctx=64, **LOAD)
    try:
        assert (not m._any) == fast_path, "this model was meant for the other token path"
        assert m.multi_max() == 8
    finally:
        m.close()
    assert check_multi(path, V, **LOAD)


def test_muse_glimmer_k_tokens_in_one_pass(tmp_path):
    """A gate on attention's output, norms after each half, the embedding
    normed, the scores capped: all done per token around the core."""
    import test_glimmer as G
    path, _ = G._build(tmp_path, np.random.default_rng(31))
    assert check_multi(path, G.V, **LOAD)


def test_the_models_without_such_a_pass_say_so(tmp_path):
    """Qwen4 keeps several streams and a history of n-grams, which the pass
    over several tokens does not carry: it must decode plainly."""
    import test_qwen4 as Q
    from revo.native.fast import FastModel
    built = Q._build(tmp_path, np.random.default_rng(5))
    path = built[0] if isinstance(built, tuple) else built
    m = FastModel(path, n_ctx=64, **LOAD)
    try:
        assert m.hc and m.multi_max() == 1
        assert m.make_drafter() is None and "no pass" in m.draft_note
        assert not check_multi(path, m.cfg.n_vocab, **LOAD)
    finally:
        m.close()


def test_experts_from_the_drive_give_the_bits_of_experts_in_memory(tmp_path, monkeypatch):
    """Experts read from the drive sit in whatever slots were free; the sum
    over a token's experts must not depend on that (it did, in its last
    bit, which a reply with guesses and one without would not have shared)."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(41)
    path, V = _old_delta(tmp_path, rng)
    tok = [int(x) for x in rng.integers(0, V, 40)]
    monkeypatch.setenv("REVO_EXPERT_CACHE", "0")
    a = FastModel(path, n_ctx=64, **LOAD)
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    b = FastModel(path, n_ctx=64, ram_cap_gb=1e-4, **LOAD)
    try:
        assert b.xc_slots and not a.xc_slots
        for t in tok:
            assert np.array_equal(a.forward([t]), b.forward([t]))
        assert same_state(a, b)
    finally:
        a.close(); b.close()


# -- looking back ------------------------------------------------------------------
def _fed(tokens):
    d = draft.LookupDrafter()
    for i, t in enumerate(tokens):
        d.advance(t, i, None)
    return d


def test_lookup_proposes_what_followed_the_longest_match():
    #        0  1  2  3  4  5  6  7  8  9 10 11 12
    hist = [1, 2, 3, 4, 5, 9, 2, 3, 4, 7, 8, 1, 2]
    d = _fed(hist)
    # ... 1 2 | 3: "1 2 3" was at 0-2 (three tokens); "2 3" also at 6-7 (two)
    assert d.find(3, 3) == ([4, 5, 9], 3)
    # ... 2 | 9: no "2 9" anywhere
    assert d.find(9, 3) == ([], 0)
    # fewer tokens follow than were asked for
    d2 = _fed([5, 6, 7, 5])
    assert d2.find(6, 4) == ([7, 5], 2)
    # nothing to go on at the very start
    assert _fed([]).find(1, 2) == ([], 0) and _fed([1]).find(1, 2) == ([], 0)
    # a match is at most MAX_MATCH long, and never needs more history than there is
    run = list(range(20))
    d3 = _fed(run + run[:10])
    assert d3.find(10, 2) == ([11, 12], d3.MAX_MATCH)


def test_lookup_prefers_the_most_recent_of_equal_matches():
    # "7 8" is followed by 1, later by 2, later by 3
    d = _fed([7, 8, 1, 10, 7, 8, 2, 11, 7, 8, 3, 12, 7])
    assert d.find(8, 1) == ([3], 2)
    # a longer match further back beats a shorter recent one
    d = _fed([5, 6, 7, 8, 1, 0, 9, 7, 8, 2, 0, 5, 6, 7])
    assert d.find(8, 1) == ([1], 4)
    # a place with nothing after it yet (the text ends there) is passed over
    d = _fed([4, 4, 4])
    assert d.find(4, 2) == ([4], 2)


def test_lookup_follows_the_model_back_and_forgets():
    d = _fed([1, 2, 3, 1, 2, 4, 1])
    assert d.find(2, 1) == ([4], 2)
    d.truncate(4)                                 # 1 2 3 1
    assert d.hist.h == [1, 2, 3, 1] and d.find(2, 2) == ([3, 1], 2)
    d.advance(2, 4, None); d.advance(5, 5, None); d.advance(1, 6, None)
    assert d.find(2, 1) == ([5], 2)               # the newer "1 2" is followed by 5
    d.advance(9, 3, None)                         # the model went back by itself
    assert d.hist.h == [1, 2, 3, 9]
    assert d.find(1, 1) == ([], 0)
    d.reset()
    assert d.hist.h == [] and d.idx == {} and d.find(2, 1) == ([], 0)
    # tokens it was not told of: it says nothing until told the whole conversation
    d.advance(1, 0, None); d.advance(2, 5, None)
    assert d.hist.h is None and d.propose(1, 2) == []
    d.sync([1, 2, 3, 1])
    assert d.propose(2, 2) == [3, 1]
    d.unseen()
    assert d.propose(2, 2) == []
    # the index after going back holds nothing of what was cut
    d.sync([1, 2, 3, 1, 2, 3, 1, 2])
    d.truncate(3)
    fresh = _fed([1, 2, 3])
    assert {k: v for k, v in d.idx.items() if v} == fresh.idx


def test_lookup_stops_proposing_from_matches_that_keep_being_wrong():
    """A wrong guess costs a longer pass: a length of match that is right
    less than MIN_RIGHT of the time is left alone, bar a try now and then."""
    d = draft.LookupDrafter()
    rng = np.random.default_rng(3)
    said = 0
    pos = 0
    # pairs "1 2" followed by something else every time: two-token matches never help
    for r in range(200):
        for t in (1, 2, int(rng.integers(10, 10_000))):
            if t == 2:
                said += bool(d.propose(2, 1))
            d.advance(t, pos, None)
            pos += 1
    assert 6 <= said < 25, said
    assert d.skipped[2] > 150


# -- generating: the same tokens with any drafter -----------------------------------
class Scripted(draft.Drafter):
    name = "scripted"

    def __init__(self, truth, right, V):
        self.truth, self.right, self.at, self.V = truth, right, 0, V

    def propose(self, token, n):
        out = []
        for i in range(self.at + 1, min(self.at + 1 + n, len(self.truth))):
            t = self.truth[i]
            if not self.right(i):
                out.append((t + 1) % self.V)
                break
            out.append(t)
        return out


def _generate(m, prompt, n, sampler_kw, spec=None, drafter=None, picks=None):
    """The engine's loop: every token chosen from the model's scores.
    picks: maps a step to the token "chosen" there instead (to make the
    text repeat itself)."""
    from revo.native.sampling import Sampler
    m.reset()
    sampler = Sampler(**sampler_kw)
    logits = m.forward(prompt)
    if spec:
        spec.sync(prompt)
    out = []
    for i in range(n):
        nxt = int(sampler(logits[-1], recent=out))
        if drafter is not None:
            drafter.at = len(out)
        out.append(nxt)
        logits = spec.step(nxt) if spec else m.forward([nxt])
    if spec:
        spec.finish()
    return out


# (a random model left to itself says one token for ever: the penalty on
# tokens it has just said makes the text move)
SAMPLING = {"greedy": dict(temperature=0.0, repeat_penalty=4.0),
            "seeded": dict(temperature=1.3, top_p=0.95, top_k=40, repeat_penalty=1.1, seed=7)}


def _two(path, **kw):
    from revo.native.fast import FastModel
    kw = dict(dict(n_ctx=200, **LOAD), **kw)
    return FastModel(path, **kw), FastModel(path, **kw)


@pytest.mark.parametrize("how", ["greedy", "seeded"])
@pytest.mark.parametrize("where", ["memory", "drive"])
def test_qwen35_generating_with_guesses_gives_the_same_tokens(tmp_path, monkeypatch, how, where):
    """Always right, always wrong and mixed guesses, a fixed number ahead
    and left to choose; in memory and with the experts read from the drive
    (where a pass with guesses leaves different experts in the cache)."""
    rng = np.random.default_rng(50)
    path, V = _old_delta(tmp_path, rng)
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1" if where == "drive" else "0")
    a, b = _two(path, ram_cap_gb=1e-4 if where == "drive" else 0)
    try:
        assert bool(b.xc_slots) == (where == "drive")
        prompt = [int(x) for x in rng.integers(0, V, 6)]
        N = 36
        truth = _generate(a, prompt, N, SAMPLING[how])
        assert len(set(truth)) > 5
        for ahead in (1, 3):
            K = ahead + 1
            for name, right in (("always right", lambda i: True),
                                ("always wrong", lambda i: False),
                                ("every fifth wrong", lambda i: i % 5 != 0),
                                ("mostly wrong", lambda i: i % 4 == 0)):
                d = Scripted(truth, right, V)
                spec = draft.Speculator(b, d, ahead)
                got = _generate(b, prompt, N, SAMPLING[how], spec, d)
                assert got == truth, (name, how, ahead)
                assert same_state(a, b), name
                s = spec.stats()
                if name == "always right":
                    assert s["passes"] == -(-(N - 1) // K)
                    assert s["plain"] == (1 if (N - 1) % K == 0 else 0)
                    assert s["accepted"] == s["proposed"] == N - s["passes"] - s["plain"]
                if name == "always wrong":
                    assert s["accepted"] == 0 and s["passes"] == N - 1 == s["proposed"]
                if name == "every fifth wrong":
                    assert 0 < s["accepted"] < s["proposed"]
        d = Scripted(truth, lambda i: i % 4 != 0, V)
        spec = draft.Speculator(b, d, 0)              # left to choose how many
        assert _generate(b, prompt, N, SAMPLING[how], spec, d) == truth
        assert same_state(a, b)
    finally:
        a.close(); b.close()


@pytest.mark.parametrize("how", ["greedy", "seeded"])
def test_lookup_on_text_that_repeats(tmp_path, how):
    """A prompt that says the same thing several times, and a reply that
    comes to repeat: the lookup drafter is right where the text repeats,
    and the tokens are the ones plain decoding gives."""
    from revo.native.sampling import Sampler
    rng = np.random.default_rng(60)
    path, V = _old_delta(tmp_path, rng)
    a, b = _two(path)
    try:
        block = [int(x) for x in rng.integers(0, V, 9)]
        prompt = block * 3 + block[:4]

        def run(m, spec):
            # the "model" here copies the block (as a model giving a file
            # back does) except every 11th token, which is its own choice
            m.reset()
            sampler = Sampler(**SAMPLING[how])
            logits = m.forward(prompt)
            if spec:
                spec.sync(prompt)
            out = []
            for i in range(60):
                own = int(sampler(logits[-1], recent=out))
                nxt = own if i % 11 == 10 else block[(4 + i) % 9]
                out.append(nxt)
                logits = spec.step(nxt) if spec else m.forward([nxt])
            if spec:
                spec.finish()
            return out, np.array(logits)

        truth, last = run(a, None)
        for ahead in (1, 3, 0):
            d = draft.LookupDrafter(b)
            b.attach_drafter(d)
            spec = draft.Speculator(b, d, ahead)
            got, glast = run(b, spec)
            assert got == truth and np.array_equal(last, glast)
            assert same_state(a, b)
            s = spec.stats()
            assert s["proposed"] > 0
            if ahead:
                # the text repeats but for one token in eleven
                assert s["accepted"] >= 0.6 * s["proposed"], s
                assert s["passes"] + s["plain"] < 60 * 0.75, s
            b.attach_drafter(None)
    finally:
        a.close(); b.close()


def test_lookup_through_the_model_sees_every_token(tmp_path, monkeypatch):
    """A prompt read in batches, tokens taken back, a state loaded from a
    file: the drafter's record is the model's tokens or nothing."""
    from revo.native import fast
    rng = np.random.default_rng(61)
    path, V = _old_delta(tmp_path, rng)
    monkeypatch.setattr(fast, "BATCH", 16)
    a, b = _two(path)
    try:
        d = b.make_drafter()
        assert isinstance(d, draft.LookupDrafter) and b.draft_note == ""
        assert d.hist.h is None                       # attached: saw nothing yet
        b.reset()
        prompt = [int(x) for x in rng.integers(0, V, 50)]
        b.forward(prompt)                             # read in batches and one by one
        assert d.hist.h == prompt and b.pos == 50
        b.decode_multi([3, 4, 5]); b.multi_accept()
        assert d.hist.h == prompt + [3, 4]
        b.multi_drop()
        kept = b.truncate(40)                         # back to a copy of the state
        assert d.hist.h == prompt[:kept]
        b.forward([7])
        assert d.hist.h == prompt[:kept] + [7]
        f = tmp_path / "state.npz"
        b.save_state(f, prompt[:kept] + [7])
        b.reset()
        assert d.hist.h == []
        assert b.load_state(f) == prompt[:kept] + [7]
        assert d.hist.h is None and d.propose(1, 2) == []
        spec = draft.Speculator(b, d, 2)
        spec.sync(prompt[:kept] + [7])
        assert d.hist.h == prompt[:kept] + [7]
    finally:
        a.close(); b.close()


# -- a small model drafts ------------------------------------------------------------
def _pair_of_models(tmp_path, rng, same_vocab=True):
    (tmp_path / "big").mkdir(exist_ok=True)
    (tmp_path / "small").mkdir(exist_ok=True)
    big, V = _tiny(tmp_path / "big", rng, "qwen3", packed=True, NL=3)
    small, _ = _tiny(tmp_path / "small", rng, "qwen3", NL=1, V=V if same_vocab else V + 1)
    return big, small, V


@pytest.mark.parametrize("how", ["greedy", "seeded"])
def test_a_small_model_drafts_and_the_tokens_are_the_big_models(tmp_path, how):
    from revo.native.fast import FastModel
    rng = np.random.default_rng(70)
    big, small, V = _pair_of_models(tmp_path, rng)
    a, b = _two(big)
    try:
        prompt = [int(x) for x in rng.integers(0, V, 20)]
        N = 40
        truth = _generate(a, prompt, N, SAMPLING[how])
        d = b.make_drafter(draft_model=small, lookup=False, threads=1)
        assert isinstance(d, draft.ModelDrafter), b.draft_note
        assert d.ram_bytes > 0 and "small model" in d.describe()
        assert b.lib.rc_get_threads() == b.blas_threads == 2      # the pool is the model's again
        for ahead in (1, 3, 0):
            spec = draft.Speculator(b, d, ahead)
            got = _generate(b, prompt, N, SAMPLING[how], spec)
            assert got == truth, (how, ahead)
            assert same_state(a, b)
            s = spec.stats()
            assert s["proposed"] > 0 and 0 <= s["accepted"] <= s["proposed"]
            # the small model holds the conversation as far as it was last
            # asked, and after that its own guesses
            conv = prompt + truth
            n = next((i for i, (x, y) in enumerate(zip(d.own, conv)) if x != y),
                     min(len(d.own), len(conv)))
            assert d.s.pos == len(d.own) and len(prompt) <= n
            assert len(d.own) - n <= 3 and d.read >= len(prompt)
            assert b.lib.rc_get_threads() == 2
        # what it proposes is what the small model itself would say next
        ref = FastModel(small, n_ctx=200, **LOAD)
        try:
            b.reset(); ref.reset()
            b.forward(prompt)
            d.sync(prompt)
            lg = ref.forward(prompt + [5])
            want = []
            for _ in range(3):
                want.append(int(np.argmax(lg[-1])))
                lg = ref.forward([want[-1]])
            assert d.propose(5, 3) == want
            assert d.propose(5, 3) == want            # asked again: the same, read again
            # the conversation went another way than it guessed
            b.forward([5]); b.forward([(want[0] + 1) % V])
            ref.reset()
            lg = ref.forward(prompt + [5, (want[0] + 1) % V, 9])
            assert d.propose(9, 1) == [int(np.argmax(lg[-1]))]
            b.truncate(10)
            ref.reset()
            lg = ref.forward(prompt[:10] + [2])
            assert d.propose(2, 1) == [int(np.argmax(lg[-1]))]
        finally:
            ref.close()
    finally:
        a.close(); b.close()


def test_a_small_model_with_running_state_drafts_too(tmp_path):
    """A small model that cannot go back to any token (delta-net layers)
    goes back to a copy of its state: same tokens, still."""
    rng = np.random.default_rng(71)
    (tmp_path / "big").mkdir(); (tmp_path / "small").mkdir()
    big, V = _tiny(tmp_path / "big", rng, "qwen3", packed=True, V=P.VOCAB)
    small, _ = _old_delta(tmp_path / "small", rng)
    a, b = _two(big)
    try:
        prompt = [int(x) for x in rng.integers(0, V, 12)]
        truth = _generate(a, prompt, 30, SAMPLING["greedy"])
        d = b.make_drafter(draft_model=small, lookup=False)
        assert isinstance(d, draft.ModelDrafter) and d.s.rec, b.draft_note
        spec = draft.Speculator(b, d, 2)
        assert _generate(b, prompt, 30, SAMPLING["greedy"], spec) == truth
        assert same_state(a, b) and spec.stats()["proposed"] > 0
    finally:
        a.close(); b.close()


def test_a_draft_model_with_another_tokenizer_drafts_through_text(tmp_path):
    """Token numbers mean nothing between two tokenizers, so the guesses
    pass through text. Whatever the small model says, the tokens generated
    are the model's own."""
    rng = np.random.default_rng(72)
    big, small, V = _pair_of_models(tmp_path, rng, same_vocab=False)
    a, b = _two(big)
    try:
        prompt = [int(x) for x in rng.integers(0, V, 16)]
        truth = _generate(a, prompt, 24, SAMPLING["greedy"])
        d = b.make_drafter(draft_model=small, lookup=False)
        assert isinstance(d, draft.TextDrafter), b.draft_note
        assert "through text" in d.describe() and b.lib.rc_get_threads() == 2
        spec = draft.Speculator(b, d, 2)
        assert _generate(b, prompt, 24, SAMPLING["greedy"], spec) == truth
        assert same_state(a, b)
        # same size, one token spelt differently
        x = types.SimpleNamespace(tokens=["a", "b", "c"])
        assert draft.same_vocabulary(x, types.SimpleNamespace(tokens=["a", "b", "c"])) == ""
        assert "token 1" in draft.same_vocabulary(x, types.SimpleNamespace(tokens=["a", "x", "c"]))
    finally:
        a.close(); b.close()


class _Reciter:
    """Stands in for a small model: it knows one text by heart and, given
    the start of it in its own tokens (single characters), says what comes
    next; given anything else, a full stop."""

    def __init__(self, tok, text):
        self.tok, self.text, self.seq, self.pos, self.n_ctx = tok, text, [], 0, 1 << 20
        self.file = types.SimpleNamespace(paths=[])
        self.read = 0

    def forward(self, ids):
        self.seq += [int(i) for i in ids]
        self.pos = len(self.seq)
        self.read += len(ids)
        have = self.tok.decode(self.seq)
        nxt = self.text[len(have)] if self.text.startswith(have) and len(have) < len(self.text) else "."
        out = np.zeros((1, self.tok.n_vocab), np.float32)
        out[0, self.tok.encode(nxt, add_special=False)[0]] = 1.0
        return out

    def truncate(self, n):
        del self.seq[n:]
        self.pos = len(self.seq)
        return self.pos

    def snapshot(self): pass
    def close(self): pass


def test_guesses_pass_through_text_between_two_tokenizers():
    from revo.native.tokenizer import Tokenizer
    chars = list("abcdefghijklmnopqrstuvwxyz.") + ["\u0120", "\u010a"]     # space, line break
    small_tok = Tokenizer(chars, [1] * len(chars), [])
    words = ["th", "he", "the", "in", "\u0120the", "at", "en"]
    merges = ["t h", "h e", "th e", "i n", "\u0120 the", "a t", "e n"]
    big_tok = Tokenizer(chars + words, [1] * (len(chars) + len(words)), merges)
    line = "the cat in the hat then the hen in the inn\n"
    text = line * 40
    assert small_tok.decode(small_tok.encode(text, add_special=False)) == text
    conv = big_tok.encode(text, add_special=False)
    assert big_tok.decode(conv) == text and len(conv) < len(text)
    model = types.SimpleNamespace(tok=big_tok, pos=0, n_ctx=1 << 20, lib=None, blas_threads=0)
    d = draft.TextDrafter(model, "reciter.gguf", small=_Reciter(small_tok, text))
    right = asked = 0
    for at in (5, 17, 60, 200, 201, 202, 333, 120, 400):      # forwards, and back
        model.pos = at
        d.sync(conv[:at])
        # the small model holds the conversation, in its own tokens
        assert small_tok.decode(d.own) == big_tok.decode(conv[:at])
        got = d.propose(conv[at], 3)
        asked += 1
        assert 0 < len(got) <= 3
        right += got == conv[at + 1:at + 1 + len(got)]
    assert right >= asked - 1, (right, asked)
    # only the end of a long conversation was cut into tokens again
    assert d._cut_at > 0 and len(d._cut) > 0
    before = d.s.read
    model.pos = 401
    d.sync(conv[:401])
    assert d.s.read - before < 40
    # what the small model says that is not text ends the draft
    assert d._for_model([], 3) == []


def test_lookup_first_then_the_small_model(tmp_path):
    """Together: the one that costs nothing is asked first, the small model
    when it has nothing; both are told of every token."""
    rng = np.random.default_rng(73)
    big, small, V = _pair_of_models(tmp_path, rng)
    a, b = _two(big)
    try:
        block = [int(x) for x in rng.integers(0, V, 7)]
        prompt = block * 3
        truth = _generate(a, prompt, 40, SAMPLING["greedy"])
        d = b.make_drafter(draft_model=small)
        assert isinstance(d, draft.ChainDrafter) and d.name == "lookup + draft model"
        assert [type(x) for x in d.parts] == [draft.LookupDrafter, draft.ModelDrafter]
        assert d.ram_bytes == d.parts[1].ram_bytes > 0
        assert "lookup" in d.describe() and "then the small model" in d.describe()
        spec = draft.Speculator(b, d, 2)
        assert _generate(b, prompt, 40, SAMPLING["greedy"], spec) == truth
        assert same_state(a, b)
        assert d.parts[0].hist.h == prompt + truth == d.parts[1].hist.h
        assert sum(d.asked) == spec.stats()["passes"] and d.asked[1] > 0
        # the lookup has something when the last tokens were seen before
        b.reset(); b.forward(prompt); spec.sync(prompt)
        assert d.propose(block[0], 2) == block[1:3] and d.asked[0] > 0
    finally:
        a.close(); b.close()


def test_which_draft_model(tmp_path, monkeypatch):
    from revo.config import Config
    cfg = Config()
    monkeypatch.delenv("REVO_DRAFT_MODEL", raising=False)
    assert draft.find_draft_model(cfg) == (None, "")
    f = tmp_path / "small.gguf"
    f.write_bytes(b"x")
    cfg.draft_model = str(f)
    assert draft.find_draft_model(cfg) == (f, "")
    monkeypatch.setenv("REVO_DRAFT_MODEL", str(tmp_path / "missing.gguf"))
    got, why = draft.find_draft_model(cfg)
    assert got is None and "not a file" in why
    # a name is looked up among what is downloaded; nothing is fetched
    from revo import hub
    monkeypatch.setattr(hub, "find_local_spec", lambda spec, quant="": None)
    monkeypatch.setenv("REVO_DRAFT_MODEL", "qwen3-0.6b")
    got, why = draft.find_draft_model(cfg)
    assert got is None and "not downloaded" in why and "revo pull" in why
    monkeypatch.setattr(hub, "find_local_spec", lambda spec, quant="": f)
    assert draft.find_draft_model(cfg) == (f, "")
    monkeypatch.setenv("REVO_DRAFT_THREADS", "3")
    assert draft.draft_threads(cfg) == 3
    monkeypatch.delenv("REVO_DRAFT_THREADS")
    cfg.draft_threads = 2
    assert draft.draft_threads(cfg) == 2
    monkeypatch.setenv("REVO_DRAFT_LOOKUP", "0")
    assert not draft.lookup_enabled()


# -- the engine ----------------------------------------------------------------------
def test_the_engine_drafts_for_a_model_with_no_draft_head(tmp_path, monkeypatch):
    """CoreEngine uses the lookup drafter by itself, says which drafters are
    in use, takes a draft model from the settings, and the reply is the one
    it gives with drafting off."""
    from revo.config import Config
    from revo.engine import core as core_mod
    from revo.engine.base import GenParams
    rng = np.random.default_rng(80)
    (tmp_path / "q").mkdir()
    path, V = _old_delta(tmp_path / "q", rng)
    (tmp_path / "s").mkdir()
    small, _ = _tiny(tmp_path / "s", rng, "qwen3", NL=1, V=V)
    monkeypatch.setattr(core_mod, "state_dir", lambda: tmp_path)
    monkeypatch.setattr(core_mod.CoreEngine, "_warm_experts", lambda self: None)
    monkeypatch.setattr(core_mod.CoreEngine, "_save_hot_experts", lambda self: None)
    plan = types.SimpleNamespace(ctx=160, model=types.SimpleNamespace(alias="tiny", repo="x/tiny"),
                                 quant="q4_k")
    block = [3, 1, 4, 1, 5, 9, 2, 6]

    async def reply(env_draft, seed, draft_model=""):
        monkeypatch.setenv("REVO_DRAFT", env_draft)
        monkeypatch.setenv("REVO_DRAFT_MODEL", draft_model)
        cfg = Config()
        cfg.temp_pause_c = 0.0
        cfg.battery_full_speed = False
        eng = core_mod.CoreEngine(plan, path, cfg, n_ctx=160, threads=2)
        log = []
        await eng.start(on_log=log.append)
        try:
            eng.model.tok.encode = lambda text: block * 4
            eng.model.tok.stop_ids = lambda: set()
            params = GenParams(max_tokens=30, temperature=0.9 if seed else 0.0, seed=seed,
                               thinking=False)
            ids, done = [], None
            real = eng.model.tok.decode_bytes
            eng.model.tok.decode_bytes = lambda t: (ids.append(int(t)), real(t))[1]
            async for ch in eng.chat([{"role": "user", "content": "x"}], params):
                if ch.done:
                    done = ch
            return ids, done, log, dict(eng.draft_stats), eng.drafter
        finally:
            await eng.stop()

    for seed in (0, 11):
        plain, done0, log0, st0, d0 = asyncio.run(reply("0", seed))
        assert d0 is None and not any("draft" in ln for ln in log0)
        assert "draft_proposed" not in done0.timings
        got, done, log, st, d = asyncio.run(reply("1", seed))
        assert isinstance(d, draft.LookupDrafter)
        assert sum("drafting with lookup" in ln for ln in log) == 1
        assert got == plain and len(got) == 30
        assert done.timings.get("draft_proposed", 0) == st["proposed"]
        got, done, log, st, d = asyncio.run(reply("1", seed, str(small)))
        assert isinstance(d, draft.ChainDrafter)
        assert sum("then the small model tiny-qwen3.gguf" in ln for ln in log) == 1
        assert got == plain
        assert done.timings["draft_proposed"] == st["proposed"] > 0
        # a draft model that is not there is said, and the lookup still drafts
        got, done, log, st, d = asyncio.run(reply("1", seed, str(tmp_path / "none.gguf")))
        assert isinstance(d, draft.LookupDrafter) and got == plain
        assert sum("is not a file" in ln for ln in log) == 1


# -- one row against several inputs ------------------------------------------------
@pytest.mark.parametrize("type_,bsz,dpos", [(12, 144, (0, 2)), (13, 176, (0, 2)), (14, 210, (208,)),
                                            (-1, 0, ())])
def test_a_matrix_on_k_inputs_gives_the_bits_of_k_products(type_, bsz, dpos):
    """Q4_K, Q5_K and Q6_K rows are unpacked once for all the inputs of a
    pass over several tokens. Each product must be, to the bit, the one the
    one-token path computes, with that route on and off, with and without a
    bias, and for a matrix stored as plain floats."""
    import ctypes
    lib = corelib.load()
    rng = np.random.default_rng(900 + type_)
    rows, cols = 37, 768
    if type_ < 0:
        w = rng.standard_normal((rows, cols)).astype(np.float32)
    else:
        nb = cols // 256
        w = np.frombuffer(rng.bytes(rows * nb * bsz), dtype=np.uint8).reshape(-1, bsz).copy()
        for at in dpos:                       # the block's scale(s): small, positive
            w[:, at:at + 2] = np.frombuffer(np.float16(0.003).tobytes(), dtype=np.uint8)
        w = np.ascontiguousarray(w.reshape(rows, nb * bsz))
    bias = rng.standard_normal(rows).astype(np.float32)
    for K in (1, 2, 3, 4, 8):
        x = (rng.standard_normal((K, cols)) * rng.uniform(0.1, 30, (K, 1))).astype(np.float32)
        x[0, 256:512] = 0.0                   # a block of zeros in one input
        for b in (None, bias):
            bp = b.ctypes.data if b is not None else None
            want = np.empty((K, rows), np.float32)
            for j in range(K):
                assert lib.rc_gemv_any(type_, w.ctypes.data, rows, cols, x[j].ctypes.data, bp,
                                       want[j].ctypes.data) == 0
            assert np.abs(want).max() > 0
            for share in (1, 0):
                lib.rc_kshare(share)
                try:
                    got = np.empty((K, rows), np.float32)
                    assert lib.rc_gemv_k(type_, w.ctypes.data, rows, cols, K, x.ctypes.data, bp,
                                         got.ctypes.data) == 0
                finally:
                    lib.rc_kshare(1)
                assert np.array_equal(got, want), (type_, K, share, b is not None)


# -- the default small model: the family's 4B --------------------------------
def test_a_big_model_gets_its_familys_4b_as_drafter():
    from revo import models as M
    assert M.default_drafter(M.resolve("qwen3.5-35b-a3b")).alias == "qwen3.5-4b"
    assert M.default_drafter(M.resolve("qwen3-30b-a3b")).alias == "qwen3-4b"
    assert M.default_drafter(M.resolve("qwen3.5-4b")) is None      # too small to need one
    assert M.default_drafter(M.resolve("gpt-oss-20b")) is None     # no 4B in its family


def test_the_default_draft_model_is_used_only_when_present_and_it_fits(tmp_path, monkeypatch):
    from revo import hub, models as M
    from revo.config import Config
    monkeypatch.delenv("REVO_DRAFT_MODEL", raising=False)
    big = M.resolve("qwen3.5-35b-a3b")
    cfg = Config()
    monkeypatch.setattr(hub, "find_local_spec", lambda s, quant="": None)
    monkeypatch.setattr(draft, "_free_gb", lambda: 8.0)    # not this machine's, today
    p, why = draft.find_draft_model(cfg, spec=big)
    assert p is None and "revo pull qwen3.5-4b" in why
    f = tmp_path / "small.gguf"
    f.write_bytes(b"x" * 1024)
    monkeypatch.setattr(hub, "find_local_spec", lambda s, quant="": f)
    monkeypatch.setattr(draft, "_free_gb", lambda: 8.0)
    assert draft.find_draft_model(cfg, spec=big) == (f, "")
    monkeypatch.setattr(draft, "_free_gb", lambda: 0.2)
    p, why = draft.find_draft_model(cfg, spec=big)
    assert p is None and "GB is free" in why
    cfg.draft_model = "none"
    assert draft.find_draft_model(cfg, spec=big) == (None, "")


def test_one_slow_pass_does_not_switch_drafting_off():
    class M_:                      # only what the Speculator's timing touches
        pass
    s = draft.Speculator(M_(), draft.Drafter(), clock=lambda: 0.0)
    s.unit, s.rel[0], s.tries[1] = 1.0, 1.0, 1
    for sec in (1.3, 1.3, 9.0, 1.3, 1.3):
        s._timed(1, sec)
    assert s.rel[1] == pytest.approx(1.3)


def test_a_prompt_is_not_read_again_for_its_last_tokens(tmp_path, monkeypatch):
    """A prompt ends by opening the reply, and the next prompt writes that
    opening differently, so the two part a token or two before the end. A
    model with running state can only go back to a copy of it: one is kept
    just short of the end, or the whole prompt would be read again."""
    from revo.native import fast
    rng = np.random.default_rng(67)
    path, V = _old_delta(tmp_path, rng)
    monkeypatch.setattr(fast, "BATCH", 16)
    a, b = _two(path)
    try:
        prompt = [int(x) for x in rng.integers(0, V, 50)]
        b.reset()
        b.forward(prompt)
        kept = b.truncate(48)
        assert kept == 50 - fast.BATCH_TAIL
        got = b.forward(prompt[kept:48] + [9])
        a.reset()
        want = a.forward(prompt[:48] + [9])
        assert np.allclose(got[-1], want[-1], atol=2e-3)
    finally:
        a.close(); b.close()
