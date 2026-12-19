"""Qwen4's architecture ("qwen4exp") on a model small enough to build in a test.

The real model is a 10-30 GB file plus an 11.5 GB table, far too big to
download for a test, so this writes a tiny one with random weights -- same
tensor names and layer types, the n-gram table in a second file as published
-- and checks revo's engine against a plain numpy version of the reference
maths (llama.cpp's src/models/qwen4exp.cpp, read on 2026-12-15).

It proves the engine does what that reading of the reference says. It cannot
prove the real weights behave: that needs a run on a machine that holds them.
"""
from __future__ import annotations

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from revo.native import corelib  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")

E, HC, RANK = 64, 3, 32                  # three streams, so a wrong layout shows
NH, NKV, HD, NROT = 4, 2, 32, 16
NK, NV, DS, KC = 2, 4, 16, 4             # delta-net: key heads, value heads, state, taps
KEY, VAL = NK * DS, NV * DS
CD = 2 * KEY + VAL
NEXP, NUSED, FF, FS = 8, 2, 32, 32
VOCAB, NLAYER = 96, 8                    # layers 3 and 7 are attention, the rest delta-net
NGRAM, PER, PHD, PK = 3, 2, 32, 4        # n-gram embeddings: 4 heads of 32, 4 taps
HEADS = (NGRAM - 1) * PER
PD = HEADS * PHD
PVOC = [11, 13, 17, 19]
POFF = [0, 11, 24, 41]
PROWS = 64
PMULT = [23703573157769, 20109073645365, 8052911324071]
PEOS = 5
EPS, BASE = 1e-6, 1e7
Q8 = gguf.GGMLQuantizationType.Q8_0
U64 = gguf.GGUFValueType.UINT64


def _build(tmp_path, rng, quantise=True):
    """Write the model as two files. Returns (first path, float weights)."""
    w: dict[str, np.ndarray] = {}
    tensors: list[tuple[str, np.ndarray, bool]] = []

    def mat(name, *shape, scale=None):
        a = (rng.standard_normal(shape) * (scale or 1.0 / np.sqrt(shape[-1]))).astype(np.float32)
        if quantise:
            q = gguf.quants.quantize(a, Q8)
            w[name] = gguf.quants.dequantize(q, Q8).astype(np.float64).reshape(shape)
            tensors.append((name, q, True))
        else:
            w[name] = a.astype(np.float64)
            tensors.append((name, a, False))

    def vec(name, *shape, around=1.0, spread=0.1):
        a = (around + spread * rng.standard_normal(shape)).astype(np.float32)
        w[name] = a.astype(np.float64)
        tensors.append((name, a, False))

    def block(p, recurrent):
        for part in ("attn", "ffn"):
            vec(p + f"hc_{part}_norm.weight", HC * E)
            mat(p + f"hc_{part}_down_inject.weight", RANK + HC, HC * E, scale=0.5)
            mat(p + f"hc_{part}_up.weight", HC * E, RANK, scale=0.5)
        if recurrent:
            mat(p + "attn_qkv_gate.weight", CD + VAL, E)
            vec(p + "ssm_conv1d.weight", CD, KC, around=0.0, spread=0.5)
            vec(p + "ssm_dt.bias", NV, around=0.0, spread=0.5)
            vec(p + "ssm_a", NV, around=-0.5)
            mat(p + "ssm_beta_alpha.weight", 2 * NV, E)
            vec(p + "ssm_norm.weight", DS)
            mat(p + "ssm_out.weight", E, VAL)
        else:
            mat(p + "attn_q.weight", NH * 2 * HD, E)
            mat(p + "attn_k.weight", NKV * HD, E)
            mat(p + "attn_v.weight", NKV * HD, E)
            mat(p + "attn_output.weight", E, NH * HD)
            vec(p + "attn_q_norm.weight", HD)
            vec(p + "attn_k_norm.weight", HD)
            mat(p + "indexer.q_proj.weight", 64, E)        # not used within 2,048 tokens
            mat(p + "indexer.k_proj.weight", 32, E)
            vec(p + "indexer.q_norm.weight", 32)
            vec(p + "indexer.k_norm.weight", 32)
        vec(p + "ffn_gate_inp.weight", NEXP, E, around=0.0, spread=0.3)
        mat(p + "ffn_gate_exps.weight", NEXP, FF, E)
        mat(p + "ffn_up_exps.weight", NEXP, FF, E)
        mat(p + "ffn_down_exps.weight", NEXP, E, FF)
        vec(p + "ffn_gate_inp_shexp.weight", E, around=0.0, spread=0.3)
        mat(p + "ffn_gate_shexp.weight", FS, E)
        mat(p + "ffn_up_shexp.weight", FS, E)
        mat(p + "ffn_down_shexp.weight", E, FS)

    mat("token_embd.weight", VOCAB, E, scale=1.0)
    mat("output.weight", VOCAB, E)
    vec("output_hc_norm.weight", HC * E)
    mat("output_hc_down.weight", RANK, HC * E, scale=0.5)
    mat("output_hc_up.weight", HC * E, RANK, scale=0.5)
    for L in range(NLAYER):
        p = f"blk.{L}."
        block(p, (L + 1) % 4 != 0)
        if L == 1:
            mat(p + "ple_key.weight", HC * E, PD)
            mat(p + "ple_value.weight", E, PD)
            for nm in ("key", "query", "conv"):
                vec(p + f"ple_norm_{nm}.weight", HC * E)
            vec(p + "ple_conv1d.weight", HC * E, PK, around=0.0, spread=0.5)
    block(f"blk.{NLAYER}.", False)                         # the draft head: never run
    vec(f"blk.{NLAYER}.nextn.enorm.weight", E)
    table: list[tuple[str, np.ndarray, bool]] = []
    tensors, keep = table, tensors
    mat("per_layer_token_embd.weight", PROWS, PHD, scale=1.0)
    tensors = keep

    first = tmp_path / "tiny-qwen4-00001-of-00002.gguf"
    for i, (path, part) in enumerate(((first, tensors),
                                      (tmp_path / "tiny-qwen4-00002-of-00002.gguf", table))):
        wr = gguf.GGUFWriter(str(path), "qwen4exp")
        wr.add_uint16("split.no", i)
        wr.add_uint16("split.count", 2)
        if i == 0:
            a = "qwen4exp."
            for k, v in (("block_count", NLAYER + 1), ("nextn_predict_layers", 1),
                         ("context_length", 4096), ("embedding_length", E),
                         ("attention.head_count", NH), ("attention.head_count_kv", NKV),
                         ("attention.key_length", HD), ("attention.value_length", HD),
                         ("rope.dimension_count", NROT),
                         ("expert_count", NEXP), ("expert_used_count", NUSED),
                         ("expert_feed_forward_length", FF),
                         ("expert_shared_feed_forward_length", FS),
                         ("ssm.conv_kernel", KC), ("ssm.state_size", DS),
                         ("ssm.group_count", NK), ("ssm.time_step_rank", NV),
                         ("ssm.inner_size", VAL), ("full_attention_interval", 4),
                         ("hyper_connection.count", HC), ("hyper_connection.low_rank", RANK),
                         ("attention.indexer.head_count", 2),
                         ("attention.indexer.key_length", 32),
                         ("attention.indexer.top_k", 2048),
                         ("ple.ngram_size", NGRAM), ("ple.heads_per_ngram", PER),
                         ("ple.conv_kernel", PK), ("ple.eos_token_id", PEOS),
                         ("embedding_length_per_layer_input", PHD)):
                wr.add_uint32(a + k, v)
            wr.add_float32(a + "rope.freq_base", BASE)
            wr.add_float32(a + "attention.layer_norm_rms_epsilon", EPS)
            wr.add_array(a + "ple.layers", [1])
            wr.add_array(a + "rope.dimension_sections", [6, 5, 5, 0])
            for k, v in (("ple.layer_multipliers", PMULT), ("ple.head_offsets", POFF),
                         ("ple.head_vocab_sizes", PVOC)):
                wr.add_key_value(a + k, v, gguf.GGUFValueType.ARRAY, sub_type=U64)
            wr.add_string("tokenizer.ggml.model", "gpt2")
            wr.add_string("tokenizer.ggml.pre", "qwen4")
            wr.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(VOCAB)])
            wr.add_array("tokenizer.ggml.token_type", [1] * VOCAB)
            wr.add_array("tokenizer.ggml.merges", ["t 0"])
        for name, data, quantised in part:
            if quantised:
                wr.add_tensor(name, data, raw_dtype=Q8)
            else:
                wr.add_tensor(name, data)
        wr.write_header_to_file()
        wr.write_kv_data_to_file()
        wr.write_tensors_to_file()
        wr.close()
    return first, w


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _silu(x):
    return x * _sig(x)


def _rms(x, wt):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * wt


def _rope(x, pos):
    """The first NROT numbers of a head turn, in pairs (j, j + NROT/2)."""
    x = x.copy()
    half = NROT // 2
    th = pos * BASE ** (-np.arange(half) / half)
    a, b = x[..., :half].copy(), x[..., half:NROT].copy()
    x[..., :half] = a * np.cos(th) - b * np.sin(th)
    x[..., half:NROT] = a * np.sin(th) + b * np.cos(th)
    return x


def _mix(w, R, norm, down, up, rows):
    xn = np.stack([_rms(R[s], w[norm][s * E:(s + 1) * E]) for s in range(HC)])
    li = (w[down][:rows] @ xn.reshape(-1)) / HC
    gate = (w[up] @ _silu(li[:RANK])).reshape(HC, E)
    return (xn * _sig(gate)).mean(0), li[RANK:]


def _ple_rows(tok, prev):
    ctx, cut = [tok], False
    for s in range(1, NGRAM):
        t = prev[s - 1] if s - 1 < len(prev) else None
        cut = cut or t is None or t == PEOS
        ctx.append(PEOS if cut else t)
    rows = []
    for n in range(2, NGRAM + 1):
        mixed = (ctx[0] * PMULT[0]) % 2**64
        for j in range(1, n):
            mixed ^= (ctx[j] * PMULT[j]) % 2**64
        for g in range(PER):
            h = (n - 2) * PER + g
            rows.append(mixed % PVOC[h] + POFF[h])
    return rows


def _reference(w, tokens):
    """Next-token scores at every position, one token at a time."""
    rec = [L for L in range(NLAYER) if (L + 1) % 4]
    conv = {L: np.zeros((KC - 1, CD)) for L in rec}
    S = {L: np.zeros((NV, DS, DS)) for L in rec}
    Kc = {L: [] for L in range(NLAYER) if L not in rec}
    Vc = {L: [] for L in range(NLAYER) if L not in rec}
    hist = [np.zeros(HC * E) for _ in range((PK - 1) * NGRAM)]
    prev: list[int] = []
    out = []
    for pos, tok in enumerate(tokens):
        emb = np.concatenate([w["per_layer_token_embd.weight"][r] for r in _ple_rows(tok, prev)])
        prev = ([tok] + prev)[:NGRAM - 1]
        R = np.tile(w["token_embd.weight"][tok], (HC, 1))
        for L in range(NLAYER):
            p = f"blk.{L}."
            if L == 1:
                key = (w[p + "ple_key.weight"] @ emb).reshape(HC, E)
                value = w[p + "ple_value.weight"] @ emb
                gated, nz = np.zeros((HC, E)), np.zeros((HC, E))
                for s in range(HC):
                    kn = _rms(key[s], w[p + "ple_norm_key.weight"][s * E:(s + 1) * E])
                    qn = _rms(R[s], w[p + "ple_norm_query.weight"][s * E:(s + 1) * E])
                    d = kn @ qn / np.sqrt(E)
                    gated[s] = value * _sig(np.sign(d) * np.sqrt(max(abs(d), 1e-6)))
                    nz[s] = _rms(gated[s], w[p + "ple_norm_conv.weight"][s * E:(s + 1) * E])
                nzf = nz.reshape(-1)
                cw = w[p + "ple_conv1d.weight"]
                c = cw[:, PK - 1] * nzf
                for k in range(PK - 1):
                    c += cw[:, k] * hist[len(hist) - (PK - 1 - k) * NGRAM]
                hist = hist[1:] + [nzf]
                R = R + gated + _silu(c).reshape(HC, E)
            x, inj = _mix(w, R, p + "hc_attn_norm.weight", p + "hc_attn_down_inject.weight",
                          p + "hc_attn_up.weight", RANK + HC)
            if L in rec:
                qkvz = w[p + "attn_qkv_gate.weight"] @ x
                qkv, z = qkvz[:CD], qkvz[CD:]
                ba = w[p + "ssm_beta_alpha.weight"] @ x
                beta = _sig(ba[:NV])
                al = ba[NV:] + w[p + "ssm_dt.bias"]
                g = np.where(al > 20, al, np.log1p(np.exp(al))) * w[p + "ssm_a"]
                win = np.vstack([conv[L], qkv])
                c = _silu((win * w[p + "ssm_conv1d.weight"].T).sum(0))
                conv[L] = win[1:]
                q = c[:KEY].reshape(NK, DS)
                k = c[KEY:2 * KEY].reshape(NK, DS)
                v = c[2 * KEY:].reshape(NV, DS)
                q = q / np.sqrt((q * q).sum(-1, keepdims=True) + EPS)
                k = k / np.sqrt((k * k).sum(-1, keepdims=True) + EPS)
                o = np.zeros((NV, DS))
                for h in range(NV):
                    kh, qh = k[h % NK], q[h % NK]
                    S[L][h] *= np.exp(g[h])
                    S[L][h] += np.outer((v[h] - S[L][h] @ kh) * beta[h], kh)
                    o[h] = S[L][h] @ qh / np.sqrt(DS)
                    o[h] = _rms(o[h], w[p + "ssm_norm.weight"]) * _sig(z[h * DS:(h + 1) * DS])
                a = w[p + "ssm_out.weight"] @ o.reshape(-1)
            else:
                qf = (w[p + "attn_q.weight"] @ x).reshape(NH, 2 * HD)
                qh = _rope(_rms(qf[:, :HD], w[p + "attn_q_norm.weight"]), pos)
                gate = qf[:, HD:]
                kc = _rope(_rms((w[p + "attn_k.weight"] @ x).reshape(NKV, HD),
                                w[p + "attn_k_norm.weight"]), pos)
                Kc[L].append(kc)
                Vc[L].append((w[p + "attn_v.weight"] @ x).reshape(NKV, HD))
                Ks, Vs = np.stack(Kc[L]), np.stack(Vc[L])          # [T, NKV, HD]
                o = np.zeros((NH, HD))
                for h in range(NH):
                    gk = h // (NH // NKV)
                    sc = Ks[:, gk] @ qh[h] / np.sqrt(HD)
                    pr = np.exp(sc - sc.max())
                    o[h] = (pr / pr.sum()) @ Vs[:, gk]
                a = w[p + "attn_output.weight"] @ (o * _sig(gate)).reshape(-1)
            R = R + a[None, :] * (2 * _sig(inj))[:, None]
            x, inj = _mix(w, R, p + "hc_ffn_norm.weight", p + "hc_ffn_down_inject.weight",
                          p + "hc_ffn_up.weight", RANK + HC)
            lg = w[p + "ffn_gate_inp.weight"] @ x
            pr = np.exp(lg - lg.max())
            pr /= pr.sum()
            sel = np.argsort(-pr)[:NUSED]
            wt = pr[sel] / pr[sel].sum()
            f = np.zeros(E)
            for e, we in zip(sel, wt):
                y = _silu(w[p + "ffn_gate_exps.weight"][e] @ x) * (w[p + "ffn_up_exps.weight"][e] @ x)
                f += we * (w[p + "ffn_down_exps.weight"][e] @ y)
            sh = w[p + "ffn_down_shexp.weight"] @ (
                _silu(w[p + "ffn_gate_shexp.weight"] @ x) * (w[p + "ffn_up_shexp.weight"] @ x))
            f += sh * _sig(w[p + "ffn_gate_inp_shexp.weight"] @ x)
            R = R + f[None, :] * (2 * _sig(inj))[:, None]
        h, _ = _mix(w, R, "output_hc_norm.weight", "output_hc_down.weight",
                    "output_hc_up.weight", RANK)
        out.append(w["output.weight"] @ h)
    return np.stack(out)


def _tokens(rng, n):
    t = [int(x) for x in rng.integers(0, VOCAB, n)]
    t[7] = t[20] = PEOS                    # an end-of-text token cuts the n-gram short
    return t


def _run(first, tokens):
    from revo.native.fast import FastModel
    m = FastModel(first, n_ctx=256, n_threads=2)
    try:
        assert m.hc == HC and m.cfg.n_layer == NLAYER and m.max_window() == 2048
        return np.stack([m._decode_one(t)[0] for t in tokens]).astype(np.float64)
    finally:
        m.close()


def test_qwen4_matches_the_reference_maths(tmp_path):
    """Unrounded weights on both sides: every position's scores agree."""
    from revo.native.fast import can_run
    rng = np.random.default_rng(4)
    first, w = _build(tmp_path, rng, quantise=False)
    ok, why = can_run(first)
    assert ok, why
    tokens = _tokens(rng, 40)
    ref, got = _reference(w, tokens), _run(first, tokens)
    err = np.abs(got - ref).max() / np.abs(ref).max()
    assert err < 1e-4, f"relative error {err:.3g}"
    assert (got.argmax(-1) == ref.argmax(-1)).all()


def test_qwen4_in_a_rounded_format_stays_close(tmp_path):
    """Stored in 8 bits, as published files are, the engine works on rounded
    inputs to each matrix. A model this small with random weights magnifies
    that (measured: 1-10% of the largest score); it must stay in that range
    and mostly pick the same token."""
    rng = np.random.default_rng(4)
    first, w = _build(tmp_path, rng)
    tokens = _tokens(rng, 40)
    ref, got = _reference(w, tokens), _run(first, tokens)
    err = np.abs(got - ref).max() / np.abs(ref).max()
    assert err < 0.2, f"relative error {err:.3g}"
    assert (got.argmax(-1) == ref.argmax(-1)).mean() >= 0.8


def test_qwen4_read_from_the_drive_says_the_same(tmp_path, monkeypatch):
    """With a RAM limit the experts and the n-gram table are read from the
    drive and the file is not mapped; the scores must not change, and going
    back to an earlier point must bring the n-gram history back with it."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(8)
    first, w = _build(tmp_path, rng)
    tokens = _tokens(rng, 30)
    plain = FastModel(first, n_ctx=256, n_threads=2)
    a = np.stack([plain._decode_one(t)[0] for t in tokens])
    plain.close()
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    m = FastModel(first, n_ctx=256, n_threads=2, ram_cap_gb=1e-4)
    try:
        assert m.xc_on and m.xc_unmapped and m.xc_slots >= NUSED
        assert m.file.on_drive("per_layer_token_embd.weight")
        assert m.file.on_drive(f"blk.{NLAYER}.attn_q.weight")      # the draft head stays out
        b = np.stack([m._decode_one(t)[0] for t in tokens[:12]])
        m.snapshot()
        b2 = np.stack([m._decode_one(t)[0] for t in tokens[12:]])
        assert np.allclose(np.concatenate([b, b2]), a, rtol=0, atol=1e-5 * np.abs(a).max())
        assert m.truncate(12) == 12
        b3 = np.stack([m._decode_one(t)[0] for t in tokens[12:]])
        assert np.allclose(b3, b2, rtol=0, atol=1e-5 * np.abs(a).max())
    finally:
        m.close()


def test_qwen4_needs_its_table_file(tmp_path):
    from revo.native.fast import can_run
    first, _ = _build(tmp_path, np.random.default_rng(2))
    (tmp_path / "tiny-qwen4-00002-of-00002.gguf").unlink()
    ok, why = can_run(first)
    assert not ok and "00002" in why


def test_the_hub_offers_qwen4_and_does_not_charge_ram_for_its_table():
    from types import SimpleNamespace
    from revo import cli, hub, models as M
    spec = M.REGISTRY["qwen4-35b-a3b"]
    assert spec.arch in M.RUNNABLE_ARCH and spec.family not in M.UNRUNNABLE_FAMILY
    assert cli.engine_for(spec, "ud-iq2_m") == "revo"
    assert cli.engine_for(M.REGISTRY["qwen3.8-flash-next"], "ud-iq2_m") == "unsupported"
    gb = 10 ** 9
    files = [hub.GGUFFile(spec.repo, f"x-{q}.gguf", int(s * gb), q)
             for q, s in (("ud-iq1_s", 21.3), ("ud-iq2_m", 26.6), ("ud-q4_k_m", 38.0))]
    hw = SimpleNamespace(budget_mb=lambda: 16.5 * 1024)
    # 26.6 GB on disk is 15.1 GB of model and 11.5 GB of table: it fits 16.5
    assert cli._recommended(files, hw, spec).quant == "ud-iq2_m"
