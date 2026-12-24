"""Step 3.5 / 3.7 Flash (StepFun), checked without its weights.

A small model in its layout is written out as a GGUF and run through revo's
engine; the scores are compared with a float64 reading of the same file
written here from StepFun's published code: every fourth layer sees
everything with fewer query heads and rotates half of each head, the others
see a window and rotate all of it by a base of their own; one sigmoid gate
per head; experts scored one by one, with a bias that counts only for the
choosing; a shared expert; and limits on both halves of the last layers'
feed-forwards. It proves the engine computes that layout. Only a run of the
real file proves the real file."""
import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
from families import Writer  # noqa: E402
from multi import check_multi  # noqa: E402
from revo.native import corelib  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")

E, NKV, HD, FF, FX, NL, V, WIN = 256, 2, 32, 512, 256, 6, 67, 5
NEXP, NUSED, WSCALE, EPS = 9, 3, 3.0, 1e-5
HEADS = [4, 8, 8, 8, 4, 8]                       # full layers have fewer
PATTERN = [False, True, True, True, False, True]
BASE, BASE_SWA = 5e6, 1e4
LIM, LIM_SH = [0, 0, 0, 0, .02, .05], [0, 0, 0, 0, 0, .04]
FREQS = np.linspace(1.0, 2.0, HD // 2)           # for a whole head; half is used
Q4K = 12


def _build(tmp_path, rng, packed=False, freqs=False, **over):
    w = Writer("step35")
    kv = dict(block_count=NL, context_length=512, embedding_length=E,
              feed_forward_length=FF, attention__head_count=HEADS,
              attention__head_count_kv=[NKV] * NL, attention__key_length=HD,
              attention__value_length=HD, attention__layer_norm_rms_epsilon=EPS,
              rope__freq_base=BASE, rope__freq_base_swa=BASE_SWA,
              attention__sliding_window=WIN, attention__sliding_window_pattern=PATTERN,
              expert_count=NEXP, expert_used_count=NUSED, expert_gating_func=2,
              expert_feed_forward_length=FX, expert_shared_feed_forward_length=FX,
              expert_weights_scale=WSCALE, expert_weights_norm=True,
              swiglu_clamp_exp=[float(x) for x in LIM],
              swiglu_clamp_shexp=[float(x) for x in LIM_SH])
    kv.update(over)
    w.set(**kv)
    W = {}

    def mat(n, *shape, s=None):
        s = s or 1.5 / np.sqrt(shape[-1])
        if packed and "gate_inp" not in n:       # Q4_K, as in test_prompt_batch
            from revo.native.quants import dequantize
            nb = shape[-1] // 256
            raw = np.frombuffer(rng.bytes(int(np.prod(shape[:-1])) * nb * 144),
                                dtype=np.uint8).reshape(-1, 144).copy()
            d = s / 150.0
            raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
            raw[:, 2:4] = np.frombuffer(np.float16(7.5 * d).tobytes(), dtype=np.uint8)
            W[n] = np.asarray(dequantize(raw.reshape(-1), Q4K, shape)).reshape(shape)
            w.tensors.append((n, raw.reshape(*shape[:-1], nb * 144), Q4K))
        else:
            W[n] = (rng.standard_normal(shape) * s).astype(np.float32)
            w.raw_mat(n, W[n])

    def vec(n, k, around=1.0, spread=0.2):
        W[n] = (around + spread * rng.standard_normal(k)).astype(np.float32)
        w.vec(n, W[n])
    mat("token_embd.weight", V, E, s=1.0)
    mat("output.weight", V, E, s=0.2)
    vec("output_norm.weight", E)
    if freqs:
        W["rope_freqs.weight"] = FREQS.astype(np.float32)
        w.vec("rope_freqs.weight", W["rope_freqs.weight"])
    for L in range(NL):
        p, nh = f"blk.{L}.", HEADS[L]
        for n, k in (("attn_norm", E), ("ffn_norm", E), ("attn_q_norm", HD), ("attn_k_norm", HD)):
            vec(p + n + ".weight", k)
        mat(p + "attn_q.weight", nh * HD, E)
        mat(p + "attn_k.weight", NKV * HD, E)
        mat(p + "attn_v.weight", NKV * HD, E)
        mat(p + "attn_gate.weight", nh, E)
        # 4 heads of 32 are 128 wide: no packed block fits, so it stays float
        was, packed_ = packed, packed and nh * HD % 256 == 0
        if was and not packed_:
            W[p + "attn_output.weight"] = (rng.standard_normal((E, nh * HD)) / 8).astype(np.float32)
            w.raw_mat(p + "attn_output.weight", W[p + "attn_output.weight"])
        else:
            mat(p + "attn_output.weight", E, nh * HD)
        if L < 2:                                # the first layers are plain
            mat(p + "ffn_gate.weight", FF, E)
            mat(p + "ffn_up.weight", FF, E)
            mat(p + "ffn_down.weight", E, FF)
            continue
        mat(p + "ffn_gate_inp.weight", NEXP, E)
        vec(p + "exp_probs_b.bias", NEXP, 0.0, 0.3)
        for tail, lead in (("_exps", (NEXP,)), ("_shexp", ())):
            mat(p + f"ffn_gate{tail}.weight", *lead, FX, E)
            mat(p + f"ffn_up{tail}.weight", *lead, FX, E)
            mat(p + f"ffn_down{tail}.weight", *lead, E, FX)
    path = w.write(tmp_path / "tiny-step.gguf", V, pre="deepseek-v3")
    return path, {k: v.astype(np.float64) for k, v in W.items()}


def _reference(W, tokens, limits=True):
    def norm(x, w):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w

    def rope(x, pos, L):                         # first half against second
        d = HD if PATTERN[L] else HD // 2
        inv = (BASE_SWA if PATTERN[L] else BASE) ** (-np.arange(0, d, 2) / d)
        if not PATTERN[L] and "rope_freqs.weight" in W:
            inv = inv / W["rope_freqs.weight"][:d // 2]
        c, s = np.cos(pos * inv), np.sin(pos * inv)
        y = x.copy()
        a, b = x[..., :d // 2], x[..., d // 2:d]
        y[..., :d // 2], y[..., d // 2:d] = a * c - b * s, b * c + a * s
        return y
    sig = lambda g: 1.0 / (1.0 + np.exp(-g))

    def glu(G, U, D, x, lim):
        g, u = G @ x, U @ x
        g = g * sig(g)
        if lim and limits:
            g, u = np.minimum(g, lim), np.clip(u, -lim, lim)
        return D @ (g * u)
    K, Vv, out = [[] for _ in range(NL)], [[] for _ in range(NL)], []
    for pos, t in enumerate(tokens):
        h = W["token_embd.weight"][t]
        for L in range(NL):
            p, nh = f"blk.{L}.", HEADS[L]
            M = lambda n: W[p + n + ".weight"]
            x = norm(h, M("attn_norm"))
            q = rope(norm((M("attn_q") @ x).reshape(nh, HD), M("attn_q_norm")), pos, L)
            K[L].append(rope(norm((M("attn_k") @ x).reshape(NKV, HD), M("attn_k_norm")), pos, L))
            Vv[L].append((M("attn_v") @ x).reshape(NKV, HD))
            lo = max(0, pos + 1 - WIN) if PATTERN[L] else 0
            Ks, Vs = np.stack(K[L][lo:]), np.stack(Vv[L][lo:])
            att = np.empty((nh, HD))
            for i in range(nh):
                g = i // (nh // NKV)
                s = Ks[:, g] @ q[i] / np.sqrt(HD)
                pr = np.exp(s - s.max())
                att[i] = (pr / pr.sum()) @ Vs[:, g]
            att *= sig(M("attn_gate") @ x)[:, None]
            h = h + M("attn_output") @ att.reshape(-1)
            x = norm(h, M("ffn_norm"))
            if L < 2:
                h = h + glu(M("ffn_gate"), M("ffn_up"), M("ffn_down"), x, 0)
                continue
            pr = sig(M("ffn_gate_inp") @ x)
            top = np.argsort(-(pr + W[p + "exp_probs_b.bias"]))[:NUSED]
            wt = pr[top] / pr[top].sum() * WSCALE
            f = glu(M("ffn_gate_shexp"), M("ffn_up_shexp"), M("ffn_down_shexp"), x, LIM_SH[L])
            for e, k in zip(top, wt):
                f = f + k * glu(M("ffn_gate_exps")[e], M("ffn_up_exps")[e],
                                M("ffn_down_exps")[e], x, LIM[L])
            h = h + f
        out.append(W["output.weight"] @ norm(h, W["output_norm.weight"]))
    return np.stack(out)


def _off(got, want):
    return np.abs(got - want).max() / np.abs(want).max()


def _typical(got, want):
    """The middle one of the tokens' errors. Packed matrices take their input
    rounded to 8 bits; now and then that tips a near tie between two experts
    and one token's scores move a lot (the float64 reading does the same when
    its inputs are rounded: 0.024 to 0.032 typical, single tokens to 0.6)."""
    return np.median([_off(a, b) for a, b in zip(got, want)])


@pytest.mark.parametrize("freqs", [False, True])
def test_step_layout_matches_float64(tmp_path, freqs):
    from revo.native.fast import FastModel, can_run
    rng = np.random.default_rng(5)
    path, W = _build(tmp_path, rng, freqs=freqs)
    ok, why = can_run(path)
    assert ok, why
    tokens = [int(x) for x in rng.integers(0, V, 24)]        # longer than the window
    want = _reference(W, tokens)
    assert _off(_reference(W, tokens, limits=False), want) > 0.01, "the limits must matter"
    m = FastModel(path, n_ctx=64, n_threads=2, device="cpu")
    try:
        for i, t in enumerate(tokens):
            got = m.forward([t])[0].astype(np.float64)
            assert _off(got, want[i]) < 1e-3, (i, _off(got, want[i]))
    finally:
        m.close()


@pytest.mark.parametrize("on_drive", [False, True])
def test_step_packed_weights_in_every_way_of_running(tmp_path, monkeypatch, on_drive):
    """Packed matrices, with the experts in memory and read from the drive
    into a cache too small for them: a token at a time against float64, and
    a prompt read a layer at a time against a token at a time."""
    from revo.native import fast
    rng = np.random.default_rng(6)
    path, W = _build(tmp_path, rng, packed=True)
    tokens = [int(x) for x in rng.integers(0, V, 60)]
    want = _reference(W, tokens)
    monkeypatch.setattr(fast, "BATCH", 24)
    if on_drive:
        monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    m = fast.FastModel(path, n_ctx=128, n_threads=2, device="cpu",
                       ram_cap_gb=1e-4 if on_drive else 0)
    try:
        assert m.xc_on == on_drive
        one = np.stack([m.forward([t])[0] for t in tokens]).astype(np.float64)
        assert _typical(one, want) < 0.05, _typical(one, want)
        assert _typical(one, _reference(W, tokens, limits=False)) > 0.2
        # The two ways add up in a different order, which is 1e-7 of a number;
        # where an input sits on the edge between two 8-bit steps that tips it
        # over and moves what follows by 1e-3 or more (nudging the embeddings
        # by 1e-7 does the same to plain decoding). So: what most tokens wrote
        # into the cache must agree closely, layer by layer.
        n = len(tokens)
        ks, vs = m.ks[:, :n].copy(), m.vs[:, :n].copy()
        m.reset()
        got = m.forward(tokens)[0]
        assert m._batch_ok is True, "this model should be read in batches"
        for a, b in ((m.ks, ks), (m.vs, vs)):
            off = np.abs(a[:, :n] - b).max(axis=2) / np.abs(b).max(axis=(1, 2))[:, None]
            mid = np.median(off, axis=1)
            assert (mid[:4] < 1e-5).all() and (mid < 5e-3).all(), mid
        assert _off(got, one[-1]) < 0.05
    finally:
        m.close()


def test_step_guesses_give_the_same_tokens(tmp_path):
    path, _ = _build(tmp_path, np.random.default_rng(7), packed=True)
    assert check_multi(path, V, n_threads=2, device="cpu")


def test_step_files_that_do_not_fit_the_layout_are_refused(tmp_path):
    from revo.native.fast import can_run
    rng = np.random.default_rng(8)
    path, _ = _build(tmp_path, rng, attention__head_count=[8] * NL)
    ok, why = can_run(path)
    assert not ok and "attn_q" in why
    path, _ = _build(tmp_path, rng, swiglu_clamp_exp=[1.0] * NL)
    ok, why = can_run(path)
    assert not ok and "plain feed-forward" in why


def test_templates_write_json_the_way_their_authors_do():
    """Step's template says tojson(ensure_ascii=False); jinja's own filter
    refuses that, and the prompt fell back to another model's format."""
    from types import SimpleNamespace as NS
    from revo.engine.core import CoreEngine
    raw = "{{ tools[0] | tojson(ensure_ascii=False) }}|{{ tools[0] | tojson }}"
    e = NS(model=NS(file=NS(meta={"tokenizer.chat_template": raw})))
    got = CoreEngine._build_template(e).render(tools=[{"b": "it's <x> & \u4f60", "a": 1}])
    one = '{"b": "it\'s <x> & \u4f60", "a": 1}'
    assert got == one + "|" + one


def test_a_prompt_gets_one_start_token(tmp_path):
    from types import SimpleNamespace as NS
    from revo.engine.core import CoreEngine
    enc = CoreEngine._encode_prompt
    tok = lambda *ids, add=True: NS(encode=lambda _: list(ids), bos_id=0, add_bos=add)
    assert enc(tok(0, 0, 5), "") == [0, 5]           # the template wrote one too
    assert enc(tok(0, 5), "") == [0, 5]
    assert enc(tok(0, 0, 5, add=False), "") == [0, 0, 5]
