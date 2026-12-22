"""Muse Glimmer (Meta's 30B coding model), checked without its weights.

A small model in its layout is written out as a GGUF and run through revo's
engine; the scores are compared with a float64 reading of the same file
written here from the published description of the architecture: the
embedding normed, attention on normed and (in windowed layers only) rotated
queries and keys, a sigmoid gate on what attention puts out, a norm after
each half with its own small epsilon, SiLU feed-forward, scores scaled and
capped. It proves the engine computes that layout. Only a run of the real
file proves the real file."""
import numpy as np
import pytest

pytest.importorskip("gguf")
from families import Writer  # noqa: E402

E, NH, NKV, HD, FF, NL, V, WIN = 96, 4, 2, 32, 160, 6, 67, 5
EPS, CAP, LSCALE, BASE = 1e-5, 20.0, 0.31, 500000.0
PATTERN = [True, True, True, False, True, False]


def _build(tmp_path, rng):
    w = Writer("muse-glimmer")
    w.set(block_count=NL, context_length=512, embedding_length=E, feed_forward_length=FF,
          attention__head_count=NH, attention__head_count_kv=NKV, attention__key_length=HD,
          attention__value_length=HD, attention__layer_norm_rms_epsilon=EPS,
          rope__freq_base=BASE, final_logit_softcapping=CAP, logit_scale=LSCALE,
          attention__sliding_window=WIN, attention__sliding_window_pattern=PATTERN)
    W = {}

    def mat(n, r, c, s=None):
        W[n] = (rng.standard_normal((r, c)) * (s or 1.5 / np.sqrt(c))).astype(np.float32)
        w.raw_mat(n, W[n])

    def vec(n, k):
        W[n] = (1.0 + 0.2 * rng.standard_normal(k)).astype(np.float32)
        w.vec(n, W[n])
    mat("token_embd.weight", V, E, 1.0)
    mat("output.weight", V, E, 2.0)
    vec("output_norm.weight", E)
    for L in range(NL):
        p = f"blk.{L}."
        for n, k in (("attn_norm", E), ("ffn_norm", E), ("post_attention_norm", E),
                     ("post_ffw_norm", E), ("attn_q_norm", HD), ("attn_k_norm", HD)):
            vec(p + n + ".weight", k)
        mat(p + "attn_q.weight", NH * HD, E)
        mat(p + "attn_k.weight", NKV * HD, E)
        mat(p + "attn_v.weight", NKV * HD, E)
        mat(p + "attn_gate.weight", NH * HD, E)
        mat(p + "attn_output.weight", E, NH * HD)
        mat(p + "ffn_gate.weight", FF, E)
        mat(p + "ffn_up.weight", FF, E)
        mat(p + "ffn_down.weight", E, FF)
    return w.write(tmp_path / "tiny-glimmer.gguf", V, pre="inkling2"), {k: v.astype(np.float64) for k, v in W.items()}


def _reference(W, tokens):
    def norm(x, w, eps):
        return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w

    def rope(x, pos):                         # neighbours turn together
        ang = pos * BASE ** (-np.arange(0, HD, 2) / HD)
        c, s = np.cos(ang), np.sin(ang)
        y = np.empty_like(x)
        y[..., 0::2] = x[..., 0::2] * c - x[..., 1::2] * s
        y[..., 1::2] = x[..., 1::2] * c + x[..., 0::2] * s
        return y
    silu = lambda g: g / (1.0 + np.exp(-g))
    K = [[] for _ in range(NL)]
    Vv = [[] for _ in range(NL)]
    out = []
    for pos, t in enumerate(tokens):
        h = norm(W["token_embd.weight"][t], 1.0, EPS)
        for L in range(NL):
            p = f"blk.{L}."
            x = norm(h, W[p + "attn_norm.weight"], EPS)
            q = norm((W[p + "attn_q.weight"] @ x).reshape(NH, HD), W[p + "attn_q_norm.weight"], EPS)
            k = norm((W[p + "attn_k.weight"] @ x).reshape(NKV, HD), W[p + "attn_k_norm.weight"], EPS)
            v = (W[p + "attn_v.weight"] @ x).reshape(NKV, HD)
            if PATTERN[L]:
                q, k = rope(q, pos), rope(k, pos)
            K[L].append(k)
            Vv[L].append(v)
            lo = max(0, pos + 1 - WIN) if PATTERN[L] else 0
            Ks, Vs = np.stack(K[L][lo:]), np.stack(Vv[L][lo:])
            att = np.empty((NH, HD))
            for i in range(NH):
                g = i // (NH // NKV)
                s = Ks[:, g] @ q[i] / np.sqrt(HD)
                pr = np.exp(s - s.max())
                att[i] = (pr / pr.sum()) @ Vs[:, g]
            gate = 1.0 / (1.0 + np.exp(-(W[p + "attn_gate.weight"] @ x)))
            ao = W[p + "attn_output.weight"] @ (att.reshape(-1) * gate)
            h = h + norm(ao, W[p + "post_attention_norm.weight"], 1e-8)
            x = norm(h, W[p + "ffn_norm.weight"], EPS)
            f = W[p + "ffn_down.weight"] @ (silu(W[p + "ffn_gate.weight"] @ x) * (W[p + "ffn_up.weight"] @ x))
            h = h + norm(f, W[p + "post_ffw_norm.weight"], 1e-8)
        z = W["output.weight"] @ norm(h, W["output_norm.weight"], EPS) * LSCALE
        out.append(np.tanh(z / CAP) * CAP)
    return np.stack(out)


def test_muse_glimmer_layout_matches_float64(tmp_path):
    from revo.native.fast import FastModel, can_run
    rng = np.random.default_rng(11)
    path, W = _build(tmp_path, rng)
    ok, why = can_run(path)
    assert ok, why
    tokens = [int(x) for x in rng.integers(0, V, 20)]        # longer than the window
    want = _reference(W, tokens)
    m = FastModel(path, n_ctx=64, n_threads=2, device="cpu")
    try:
        assert m.glimmer
        for i, t in enumerate(tokens):
            got = m.forward([t])[0].astype(np.float64)
            err = np.abs(got - want[i]).max() / np.abs(want[i]).max()
            assert err < 1e-3, (i, err)
            assert int(got.argmax()) == int(want[i].argmax()), i
        m.reset()
        again = m.forward(tokens)[0].astype(np.float64)       # a prompt read in one call
        assert np.abs(again - want[-1]).max() / np.abs(want[-1]).max() < 1e-3
    finally:
        m.close()
