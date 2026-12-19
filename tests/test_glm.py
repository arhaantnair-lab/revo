"""GLM-5's architecture ("glm-dsa") on a model small enough to build in a test.

The real model is 744 billion parameters and far too big to download for a
test, so this writes a tiny one with random weights -- same tensor names,
same layer types, split over two files as the published ones are -- and
checks revo's engine against a plain numpy version of the reference maths.

It proves the engine does what the reference graph says. It cannot prove the
real weights behave: that needs a run on a machine that holds them.
"""
from __future__ import annotations

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from revo.native import corelib  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")

E, NH, QR, KR, HK, HV, NROT = 64, 4, 32, 32, 48, 32, 16
NOPE = HK - NROT
FF_DENSE, FF_EXP, NEXP, NUSED = 96, 32, 8, 2
VOCAB, NLAYER, LEAD = 96, 3, 1          # 1 plain layer, then 2 with experts
SCALE, EPS, BASE = 2.5, 1e-5, 10000.0
Q8 = gguf.GGMLQuantizationType.Q8_0


def _build(tmp_path, rng):
    """Write the model as two files. Returns (first path, float weights)."""
    w: dict[str, np.ndarray] = {}
    tensors: list[tuple[str, np.ndarray, bool]] = []

    def mat(name, *shape, scale=None):
        a = (rng.standard_normal(shape) * (scale or 1.0 / np.sqrt(shape[-1]))).astype(np.float32)
        q = gguf.quants.quantize(a, Q8)
        w[name] = gguf.quants.dequantize(q, Q8).astype(np.float64).reshape(shape)
        tensors.append((name, q, True))

    def vec(name, n, around=1.0):
        a = (around + 0.1 * rng.standard_normal(n)).astype(np.float32)
        w[name] = a.astype(np.float64)
        tensors.append((name, a, False))

    mat("token_embd.weight", VOCAB, E, scale=1.0)
    mat("output.weight", VOCAB, E)
    vec("output_norm.weight", E)
    for L in range(NLAYER + 1):            # the last block is the draft head
        p = f"blk.{L}."
        vec(p + "attn_norm.weight", E)
        vec(p + "attn_q_a_norm.weight", QR)
        vec(p + "attn_kv_a_norm.weight", KR)
        mat(p + "attn_q_a.weight", QR, E)
        mat(p + "attn_q_b.weight", NH * HK, QR)
        mat(p + "attn_kv_a_mqa.weight", KR + NROT, E)
        mat(p + "attn_k_b.weight", NH, KR, NOPE)
        mat(p + "attn_v_b.weight", NH, HV, KR)
        mat(p + "attn_output.weight", E, NH * HV)
        vec(p + "ffn_norm.weight", E)
        # parts the engine must skip without complaint
        vec(p + "indexer.k_norm.weight", 32)
        mat(p + "indexer.proj.weight", 32, E)
        if L >= NLAYER:
            mat(p + "nextn.eh_proj.weight", E, 2 * E)
            vec(p + "nextn.enorm.weight", E)
        if L < LEAD:
            mat(p + "ffn_gate.weight", FF_DENSE, E)
            mat(p + "ffn_up.weight", FF_DENSE, E)
            mat(p + "ffn_down.weight", E, FF_DENSE)
        else:
            a = rng.standard_normal((NEXP, E)).astype(np.float32) * 0.3
            w[p + "ffn_gate_inp.weight"] = a.astype(np.float64)
            tensors.append((p + "ffn_gate_inp.weight", a, False))
            vec(p + "exp_probs_b.bias", NEXP, around=0.0)
            mat(p + "ffn_gate_exps.weight", NEXP, FF_EXP, E)
            mat(p + "ffn_up_exps.weight", NEXP, FF_EXP, E)
            mat(p + "ffn_down_exps.weight", NEXP, E, FF_EXP)
            mat(p + "ffn_gate_shexp.weight", FF_EXP, E)
            mat(p + "ffn_up_shexp.weight", FF_EXP, E)
            mat(p + "ffn_down_shexp.weight", E, FF_EXP)

    half = len(tensors) // 2
    first = tmp_path / "tiny-glm-00001-of-00002.gguf"
    for i, (path, part) in enumerate(((first, tensors[:half]),
                                      (tmp_path / "tiny-glm-00002-of-00002.gguf",
                                       tensors[half:]))):
        wr = gguf.GGUFWriter(str(path), "glm-dsa")
        wr.add_uint16("split.no", i)
        wr.add_uint16("split.count", 2)
        if i == 0:
            a = "glm-dsa."
            for k, v in (("block_count", NLAYER + 1), ("context_length", 4096),
                         ("embedding_length", E), ("feed_forward_length", FF_DENSE),
                         ("attention.head_count", NH), ("attention.head_count_kv", 1),
                         ("expert_count", NEXP), ("expert_used_count", NUSED),
                         ("expert_gating_func", 2), ("attention.key_length", KR + NROT),
                         ("attention.value_length", KR), ("leading_dense_block_count", LEAD),
                         ("vocab_size", VOCAB), ("attention.q_lora_rank", QR),
                         ("attention.kv_lora_rank", KR), ("attention.key_length_mla", HK),
                         ("attention.value_length_mla", HV),
                         ("expert_feed_forward_length", FF_EXP), ("expert_shared_count", 1),
                         ("rope.dimension_count", NROT), ("nextn_predict_layers", 1),
                         ("attention.indexer.top_k", 64)):
                wr.add_uint32(a + k, v)
            wr.add_float32(a + "rope.freq_base", BASE)
            wr.add_float32(a + "attention.layer_norm_rms_epsilon", EPS)
            wr.add_float32(a + "expert_weights_scale", SCALE)
            wr.add_bool(a + "expert_weights_norm", True)
            wr.add_string("tokenizer.ggml.model", "gpt2")
            wr.add_string("tokenizer.ggml.pre", "glm4")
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


def _rms(x, wt):
    return x / np.sqrt(np.mean(x * x) + EPS) * wt


def _rope(x, pos):
    """Adjacent pairs, the layout the reference uses for this model."""
    out = x.copy()
    for i in range(len(x) // 2):
        th = pos * BASE ** (-2.0 * i / len(x))
        a, b = x[2 * i], x[2 * i + 1]
        out[2 * i] = a * np.cos(th) - b * np.sin(th)
        out[2 * i + 1] = a * np.sin(th) + b * np.cos(th)
    return out


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _reference(w, tokens):
    """The reference graph, one token at a time, in float64. Returns the
    logits after each token."""
    keys = [[] for _ in range(NLAYER)]           # per layer: [c | rotated k_pos]
    result = []
    for pos, tok in enumerate(tokens):
        h = w["token_embd.weight"][tok].copy()
        for L in range(NLAYER):
            p = f"blk.{L}."
            x = _rms(h, w[p + "attn_norm.weight"])
            qr = _rms(w[p + "attn_q_a.weight"] @ x, w[p + "attn_q_a_norm.weight"])
            q = (w[p + "attn_q_b.weight"] @ qr).reshape(NH, HK)
            kv = w[p + "attn_kv_a_mqa.weight"] @ x
            c = _rms(kv[:KR], w[p + "attn_kv_a_norm.weight"])
            keys[L].append(np.concatenate([c, _rope(kv[KR:], pos)]))
            K = np.stack(keys[L])                 # [T, KR + NROT]
            heads = []
            for i in range(NH):
                Q = np.concatenate([w[p + "attn_k_b.weight"][i] @ q[i, :NOPE],
                                    _rope(q[i, NOPE:], pos)])
                s = K @ Q / np.sqrt(HK)
                a = np.exp(s - s.max())
                a /= a.sum()
                heads.append(w[p + "attn_v_b.weight"][i] @ (a @ K[:, :KR]))
            h = h + w[p + "attn_output.weight"] @ np.concatenate(heads)

            x = _rms(h, w[p + "ffn_norm.weight"])
            if L < LEAD:
                f = w[p + "ffn_down.weight"] @ (
                    _silu(w[p + "ffn_gate.weight"] @ x) * (w[p + "ffn_up.weight"] @ x))
            else:
                probs = 1.0 / (1.0 + np.exp(-(w[p + "ffn_gate_inp.weight"] @ x)))
                pick = np.argsort(-(probs + w[p + "exp_probs_b.bias"]))[:NUSED]
                wt = probs[pick] / probs[pick].sum() * SCALE
                f = np.zeros(E)
                for e, we in zip(pick, wt):
                    f += we * (w[p + "ffn_down_exps.weight"][e] @ (
                        _silu(w[p + "ffn_gate_exps.weight"][e] @ x)
                        * (w[p + "ffn_up_exps.weight"][e] @ x)))
                f += w[p + "ffn_down_shexp.weight"] @ (
                    _silu(w[p + "ffn_gate_shexp.weight"] @ x)
                    * (w[p + "ffn_up_shexp.weight"] @ x))
            h = h + f
        result.append(w["output.weight"] @ _rms(h, w["output_norm.weight"]))
    return result


def test_glm_architecture_matches_the_reference_maths(tmp_path):
    from revo.native.fast import FastModel, can_run
    rng = np.random.default_rng(7)
    first, w = _build(tmp_path, rng)
    ok, why = can_run(first)
    assert ok, why
    m = FastModel(first, n_ctx=512, n_threads=2)
    assert m.cfg.n_layer == NLAYER                 # the draft-head block is not a layer
    assert m.n_ctx == 64                           # capped at the indexer's top-k
    tokens = [int(t) for t in rng.integers(0, VOCAB, 12)]
    want = _reference(w, tokens)
    for pos, tok in enumerate(tokens):
        got = m._decode_one(tok)[0].astype(np.float64)
        ref = want[pos]
        cos = float(got @ ref / (np.linalg.norm(got) * np.linalg.norm(ref)))
        assert cos > 0.995, f"token {pos}: cosine {cos:.4f}"
    # the cache survives a save and a load
    state = tmp_path / "state.npz"
    m.save_state(state, tokens)
    again = FastModel(first, n_ctx=512, n_threads=2)
    assert again.load_state(state) == tokens
    nxt = int(rng.integers(0, VOCAB))
    a, b = m._decode_one(nxt)[0], again._decode_one(nxt)[0]
    assert np.allclose(a, b, atol=1e-4)


def test_split_model_needs_every_file(tmp_path):
    from revo.native.gguf_file import GGUFFile
    first, _ = _build(tmp_path, np.random.default_rng(1))
    g = GGUFFile(first)
    assert len(g.paths) == 2 and g.has("output.weight") and g.has("blk.3.attn_norm.weight")
    assert {t.shard for t in g.tensors.values()} == {0, 1}
    g.close()
    (tmp_path / "tiny-glm-00002-of-00002.gguf").unlink()
    with pytest.raises(FileNotFoundError):
        GGUFFile(first)


def test_expert_cache_gives_the_same_answers_in_fixed_memory(tmp_path, monkeypatch):
    """With a RAM limit below the file size the experts live in a fixed
    number of slots and are read from disk on demand. The answers must not
    change, and the cache must really be evicting."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(3)
    first, _ = _build(tmp_path, rng)
    tokens = [int(t) for t in rng.integers(0, VOCAB, 40)]
    plain = FastModel(first, n_ctx=512, n_threads=2)
    assert plain.xc_slots == 0
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    capped = FastModel(first, n_ctx=512, n_threads=2, ram_cap_gb=1e-4)
    assert capped.xc_slots == 4 and capped.xc_note      # the least it can run on
    for tok in tokens:
        a, b = plain._decode_one(tok)[0], capped._decode_one(tok)[0]
        assert np.array_equal(a, b)
    hits, misses = capped.expert_cache_stats()
    assert hits + misses == len(tokens) * NUSED * (NLAYER - LEAD)
    assert misses > 4 * (NLAYER - LEAD)                 # more than a first fill: it evicted
    assert hits > 0


def test_ram_budget_for_the_very_large_class():
    from revo.native.ramcap import ram_budget_gb
    assert ram_budget_gb(744, 16) == 12.0               # never more than RAM - 4
    assert ram_budget_gb(744, 32) == 20.0
    assert ram_budget_gb(744, 64) == 38.4               # a 64 GB Mac keeps 25 GB free
    assert ram_budget_gb(744, 128) == 76.8


def test_reading_experts_ahead_changes_no_answer(tmp_path, monkeypatch):
    """Experts a later layer is expected to pick are read in the background
    while earlier layers run. Right or wrong, the guesses must never change
    what comes out, with direct reads and with ordinary ones."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(11)
    first, _ = _build(tmp_path, rng)
    tokens = [int(t) for t in rng.integers(0, VOCAB, 60)]
    plain = FastModel(first, n_ctx=64, n_threads=2)
    want = [plain._decode_one(t)[0].copy() for t in tokens]
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    seen = {}
    for look, io in (("0", "direct"), ("1,4", "direct"), ("1,8", "buffered")):
        monkeypatch.setenv("REVO_LOOK", look)
        monkeypatch.setenv("REVO_IO", io)
        m = FastModel(first, n_ctx=64, n_threads=2, ram_cap_gb=1e-4)
        for t, w in zip(tokens, want):
            assert np.array_equal(m._decode_one(t)[0], w)
        seen[look] = m.expert_io_stats()
        m.close()
    assert seen["0"]["read_ahead"] == 0
    assert seen["1,4"]["read_ahead"] > 0 and seen["1,4"]["read_ahead_used"] > 0
    # (with four slots a layer a wrong guess pushes out something useful, so
    # this tiny model is no place to judge whether reading ahead pays; on the
    # real 30B it halved the reads a token waits for)


def test_reading_ahead_is_on_by_default_and_memory_is_given_back(tmp_path, monkeypatch):
    """No setting needed for reading ahead; the experts held never exceed the
    slots; a guess that was not used is the first thing thrown out; and
    closing the model gives the memory back."""
    import gc
    import psutil
    from revo.native.fast import FastModel
    rng = np.random.default_rng(13)
    first, _ = _build(tmp_path, rng)
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    monkeypatch.delenv("REVO_LOOK", raising=False)
    monkeypatch.delenv("REVO_IO", raising=False)
    proc = psutil.Process()
    m = FastModel(first, n_ctx=64, n_threads=2, ram_cap_gb=1e-4)
    for t in rng.integers(0, VOCAB, 60):
        m._decode_one(int(t))
    st = m.expert_io_stats()
    # on without being asked: one layer ahead, a quarter more names than a
    # token uses (and at least two more)
    assert m.look == (1, m.n_used + max(2, m.n_used // 4))
    assert st["read_ahead"] > 0
    # and the file is not mapped while its experts are read from the drive
    assert m.xc_unmapped and m.file._mm is None
    held = m.xc_slots * (NLAYER - LEAD)
    assert st["misses"] + st["read_ahead"] > held * 3   # far more read than is held:
    assert m.xc_slots == 4                              # ... the rest was thrown out
    m.close()
    assert m._xc == []
    # opening and closing again and again must not grow the process
    gc.collect()
    before = proc.memory_info().rss
    for _ in range(30):
        m = FastModel(first, n_ctx=64, n_threads=2, ram_cap_gb=1e-4)
        for t in range(8):
            m._decode_one(t)
        m.close()
    gc.collect()
    assert proc.memory_info().rss - before < 30 * 2**20


def test_a_model_read_from_the_drive_is_not_mapped(tmp_path, monkeypatch):
    """Windows serves direct reads one at a time while the same file is
    mapped, so with the experts on the drive nothing may stay mapped: the
    rest is in ordinary memory, each file is opened for several readers, and
    asking for an expert's bytes as an array is an error, not a slow read."""
    import sys
    import pytest
    from revo.native.fast import FastModel
    rng = np.random.default_rng(5)
    first, _ = _build(tmp_path, rng)
    plain = FastModel(first, n_ctx=64, n_threads=2)
    assert not plain.xc_on and plain.file._mm is not None       # fits: mapped as before
    monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    m = FastModel(first, n_ctx=64, n_threads=2, ram_cap_gb=1e-4)
    assert m.xc_on and m.xc_unmapped
    assert m.file._mm is None and all(mm is None for _, mm, _ in m.file._parts)
    expert = next(n for n in m.file.tensors if n.endswith("ffn_gate_exps.weight"))
    other = next(n for n in m.file.tensors if n.endswith("attn_norm.weight"))
    assert m.file.on_drive(expert) and not m.file.on_drive(other)
    with pytest.raises(ValueError):
        m.file.raw(expert)
    assert np.array_equal(m.file.raw(other), plain.file.raw(other))
    for fid in m._xc_ids.values():
        assert m.lib.rc_xc_handles(fid) >= (2 if sys.platform == "win32" else 1)
    plain.close()
    m.close()


def test_the_routing_switch_for_drive_benchmarks_is_off_unless_asked(tmp_path, monkeypatch):
    """rc_route_test scrambles which experts are picked so a file of random
    weights exercises the drive. It must change nothing until it is turned
    on, change the picks when it is, and go back to nothing when turned off."""
    from revo.native.fast import FastModel
    rng = np.random.default_rng(6)
    first, _ = _build(tmp_path, rng)
    tokens = [int(t) for t in rng.integers(0, VOCAB, 12)]

    def run(noise):
        m = FastModel(first, n_ctx=64, n_threads=2)
        m._any = True
        m.lib.rc_route_test(noise, 0.0, 1, 0, 0.0)
        try:
            return np.stack([m._decode_one(t)[0] for t in tokens])
        finally:
            m.lib.rc_route_test(0.0, 0.0, 1, 0, 0.0)
            m.close()
    a, b, c = run(0.0), run(50.0), run(0.0)
    assert np.array_equal(a, c)
    assert not np.array_equal(a, b)
