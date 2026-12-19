"""Tests for revo's own inference engine.

The expensive checks -- bit-exactness against the reference dequantiser in
the `gguf` package, and the ones that read a real model -- need the model
files and that package, so they skip when those are absent. What remains runs
anywhere and still covers the formats, the sampler and the tag splitting.
"""
from __future__ import annotations

import numpy as np
import pytest

from revo.native import quants
from revo.native.gguf_file import (BLOCK, BF16, F16, F32, Q4_0, Q4_1, Q4_K,
                                   Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, QK_K,
                                   TYPE_NAMES, block_bytes)
from revo.native.sampling import Sampler
from revo.native.tokenizer import Tokenizer, _byte_maps

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


# ---------------------------------------------------------------------------
# block geometry
# ---------------------------------------------------------------------------
def test_block_sizes_match_the_c_structs():
    """These come from ggml-common.h; a wrong one silently misreads a file."""
    assert BLOCK[Q4_0] == (32, 18)       # half d + 16 packed nibbles
    assert BLOCK[Q4_1] == (32, 20)       # + half m
    assert BLOCK[Q5_0] == (32, 22)       # + 4 bytes of fifth bits
    assert BLOCK[Q5_1] == (32, 24)
    assert BLOCK[Q8_0] == (32, 34)       # half d + 32 int8
    assert BLOCK[Q4_K] == (QK_K, 144)    # 2 + 2 + 12 + 128
    assert BLOCK[Q5_K] == (QK_K, 176)    # + 32 bytes of fifth bits
    assert BLOCK[Q6_K] == (QK_K, 210)    # 128 + 64 + 16 + 2


def test_stored_size_is_computed_per_block_not_per_element():
    assert block_bytes(F32, 10) == 40
    assert block_bytes(Q8_0, 32) == 34
    assert block_bytes(Q6_K, 256) == 210
    assert block_bytes(Q6_K, 512) == 420
    with pytest.raises(ValueError):
        block_bytes(Q6_K, 255)           # not a whole super-block


def test_an_unreadable_format_says_so_clearly():
    raw = np.zeros(64, dtype=np.uint8)
    with pytest.raises(NotImplementedError) as e:
        quants.dequantize(raw, 17, (64,))        # IQ2_XS
    assert "IQ2_XS" in str(e.value).upper(), "the error must name the format"


# ---------------------------------------------------------------------------
# dequantisation
# ---------------------------------------------------------------------------
def test_f32_and_f16_round_trip():
    src = np.array([1.0, -2.5, 0.0, 1e-3], dtype=np.float32)
    got = quants.dequantize(np.frombuffer(src.tobytes(), np.uint8), F32, (4,))
    assert np.array_equal(got, src)

    h = src.astype(np.float16)
    got = quants.dequantize(np.frombuffer(h.tobytes(), np.uint8), F16, (4,))
    assert np.allclose(got, h.astype(np.float32))


def test_bf16_is_the_top_half_of_a_float32():
    src = np.array([1.0, -2.0, 0.5], dtype=np.float32)
    bf = (src.view(np.uint32) >> 16).astype(np.uint16)
    got = quants.dequantize(np.frombuffer(bf.tobytes(), np.uint8), BF16, (3,))
    assert np.allclose(got, src)         # these three are exact in bf16


def test_q8_0_decodes_a_hand_built_block():
    d = np.float16(0.5)
    qs = np.arange(-16, 16, dtype=np.int8)
    raw = np.frombuffer(d.tobytes() + qs.tobytes(), dtype=np.uint8)
    got = quants.dequantize(raw, Q8_0, (32,))
    assert np.allclose(got, qs.astype(np.float32) * 0.5)


def test_q4_0_centres_on_eight():
    """Nibbles are stored unsigned and biased by 8; low nibbles come first."""
    d = np.float16(1.0)
    qs = np.full(16, 0x80, dtype=np.uint8)       # low nibble 0, high nibble 8
    raw = np.frombuffer(d.tobytes() + qs.tobytes(), dtype=np.uint8)
    got = quants.dequantize(raw, Q4_0, (32,))
    assert np.allclose(got[:16], -8.0)           # 0 - 8
    assert np.allclose(got[16:], 0.0)            # 8 - 8


def test_the_shape_is_checked_against_what_was_decoded():
    d = np.float16(1.0)
    raw = np.frombuffer(d.tobytes() + bytes(32), dtype=np.uint8)
    with pytest.raises(ValueError):
        quants.dequantize(raw, Q8_0, (16,))      # decodes 32, asked for 16


# ---------------------------------------------------------------------------
# sampling
# ---------------------------------------------------------------------------
_LOGITS = np.array([[1.0, 5.0, 3.0, 0.5, -2.0]], dtype=np.float32)


def test_zero_temperature_is_greedy_and_deterministic():
    s = Sampler(temperature=0.0)
    assert {s(_LOGITS) for _ in range(20)} == {1}


def test_top_k_restricts_the_candidates():
    s = Sampler(temperature=1.0, top_k=2, top_p=1.0, seed=3)
    assert {s(_LOGITS) for _ in range(300)} <= {1, 2}


def test_top_p_keeps_the_smallest_sufficient_prefix():
    s = Sampler(temperature=1.0, top_k=0, top_p=0.5, seed=3)
    # token 1 alone already carries ~86% of the mass
    assert {s(_LOGITS) for _ in range(100)} == {1}


def test_sampling_follows_the_softmax():
    s = Sampler(temperature=1.0, top_k=0, top_p=1.0, seed=11)
    counts = np.zeros(5)
    for _ in range(4000):
        counts[s(_LOGITS)] += 1
    want = np.exp(_LOGITS[0] - _LOGITS.max())
    want /= want.sum()
    assert np.allclose(counts / counts.sum(), want, atol=0.02)


def test_a_repetition_penalty_always_pushes_a_token_down():
    """The reference sampler divides positive logits and multiplies negative ones, so the
    sign of the logit must not decide the direction of the penalty."""
    s = Sampler(temperature=0.0, repeat_penalty=2.0)
    assert s(_LOGITS, recent=[1]) == 2           # 5.0 -> 2.5, so 3.0 wins
    # A negative logit is multiplied, so it also moves down: -1.0 becomes
    # -2.0 and loses to an untouched -1.8.
    neg = np.array([[-1.0, -1.8]], dtype=np.float32)
    assert s(neg, recent=[0]) == 1
    assert s(neg) == 0                           # unpenalised, -1.0 still wins


def test_a_seeded_sampler_repeats_itself():
    a = [Sampler(temperature=1.0, seed=5)(_LOGITS) for _ in range(30)]
    b = [Sampler(temperature=1.0, seed=5)(_LOGITS) for _ in range(30)]
    assert a == b


# ---------------------------------------------------------------------------
# tokenizer internals that need no model file
# ---------------------------------------------------------------------------
def test_the_byte_map_is_a_bijection_over_all_256_bytes():
    enc, dec = _byte_maps()
    assert len(enc) == 256 and len(dec) == 256
    assert all(dec[enc[b]] == b for b in range(256))


def test_a_tiny_hand_built_tokenizer_merges_by_rank():
    # vocabulary of single characters plus two merges
    toks = ["a", "b", "c", "ab", "abc"]
    tk = Tokenizer(toks, [1] * len(toks), ["a b", "ab c"], pre="gpt-2")
    assert tk.encode("abc") == [4]               # a+b -> ab, ab+c -> abc
    assert tk.encode("ab") == [3]
    assert tk.encode("cb") == [2, 1]             # no merge for this pair


def test_an_unknown_kind_of_tokenizer_is_refused_rather_than_guessed():
    with pytest.raises(NotImplementedError):
        Tokenizer(["a"], [1], [], model="wpm")


def test_control_tokens_are_never_split():
    toks = ["a", "b", "<|im_end|>"]
    tk = Tokenizer(toks, [1, 1, 3], [], pre="gpt-2")
    assert tk.encode("a<|im_end|>b") == [0, 2, 1]
    # and are dropped on decode unless asked for
    assert tk.decode([0, 2, 1]) == "ab"
    assert "<|im_end|>" in tk.decode([2], skip_special=False)


# ---------------------------------------------------------------------------
# checks that need the real model files
# ---------------------------------------------------------------------------
def _local(repo: str):
    from revo import hub
    try:
        return hub.find_local(repo)
    except Exception:
        return None


SMALL = "unsloth/Qwen3-0.6B-GGUF"
needs_model = pytest.mark.skipif(_local(SMALL) is None,
                                 reason=f"{SMALL} is not downloaded")
try:
    from gguf.quants import dequantize as _ref_dequantize   # noqa: F401
    HAVE_REF = True
except Exception:
    HAVE_REF = False
needs_ref = pytest.mark.skipif(not HAVE_REF,
                               reason="the reference gguf package is absent")


@needs_model
def test_the_gguf_reader_finds_the_qwen3_geometry():
    from revo.native.gguf_file import GGUFFile
    from revo.native.model import ModelConfig
    g = GGUFFile(_local(SMALL))
    try:
        assert g.arch == "qwen3"
        c = ModelConfig(g)
        assert (c.n_layer, c.n_head, c.n_head_kv) == (28, 16, 8)
        # head_dim is stated, not derived: 16 heads x 128 is 2048, which is
        # NOT the 1024 hidden size, so hidden//n_head would be wrong.
        assert c.head_dim == 128
        assert c.hidden == 1024
        assert g.info("blk.0.attn_q.weight").shape == (2048, 1024)
        # tied embeddings: no separate output projection
        assert not g.has("output.weight")
    finally:
        g.close()


@needs_model
def test_dimensions_are_reversed_from_the_file_order():
    """GGUF stores dimensions fastest-varying first; numpy wants (out, in)."""
    from revo.native.gguf_file import GGUFFile
    g = GGUFFile(_local(SMALL))
    try:
        # 1024 hidden -> 3072 ffn, so the matrix must be (3072, 1024)
        assert g.info("blk.0.ffn_gate.weight").shape == (3072, 1024)
        assert g.info("blk.0.ffn_down.weight").shape == (1024, 3072)
    finally:
        g.close()


@needs_model
@needs_ref
def test_dequantisation_is_bit_exact_against_the_reference():
    from gguf.constants import GGMLQuantizationType as T
    from gguf.quants import dequantize as ref
    from revo.native.gguf_file import GGUFFile
    names = {"f32": T.F32, "q6_k": T.Q6_K}
    g = GGUFFile(_local(SMALL))
    try:
        seen = set()
        for t in g.tensors.values():
            if t.type_name not in names or t.type_name in seen:
                continue
            seen.add(t.type_name)
            raw = g.raw(t.name)
            shape = t.shape
            if len(shape) > 1:
                # Compare a slice: every quantised tensor here is far too big
                # to decode whole in a unit test, but rows are independent so
                # a prefix is a valid comparison.
                rows = min(shape[0], 64)
                row_bytes = raw.size // shape[0]
                raw = raw[:rows * row_bytes]
                shape = (rows, *shape[1:])
            mine = quants.dequantize(raw, t.ggml_type, shape)
            flat = raw.reshape(shape[0], -1) if len(shape) > 1 else raw
            want = ref(flat, names[t.type_name]).astype(np.float32).reshape(shape)
            assert np.array_equal(want, mine), f"{t.name} ({t.type_name})"
        assert seen == set(names), f"only compared {seen}"
    finally:
        g.close()


@needs_model
def test_the_tokenizer_comes_from_the_file_and_round_trips():
    from revo.native.gguf_file import GGUFFile
    g = GGUFFile(_local(SMALL))
    try:
        tk = Tokenizer.from_gguf(g)
        assert tk.n_vocab == 151936
        # verified equal to the reference tokenizer's output for this model
        assert tk.encode("The capital of France is Paris.") == \
            [785, 6722, 315, 9625, 374, 12095, 13]
        for s in ("Hello world", "def f(x):\n    return x*2",
                  "中文测试", "emoji \U0001f642 ok", "   "):
            assert tk.decode(tk.encode(s), skip_special=False) == s
        assert 151645 in tk.stop_ids()           # <|im_end|>
    finally:
        g.close()


@needs_model
def test_a_forward_pass_puts_paris_after_the_capital_of_france():
    """The cheapest end-to-end check that RoPE, the QK norms and GQA are all
    right: get any of them wrong and the top token is noise."""
    from revo.native.model import Qwen3
    m = Qwen3(_local(SMALL), n_ctx=64, n_threads=4)
    try:
        ids = m.tok.encode("The capital of France is")
        logits = m.forward(ids)
        assert logits.shape == (1, m.cfg.n_vocab)
        top = int(np.argmax(logits[0]))
        assert m.tok.decode_one(top).strip() == "Paris"
        # and the KV cache advanced by exactly the prompt length
        assert m.pos == len(ids)
    finally:
        m.close()


@needs_model
def test_decoding_one_token_at_a_time_matches_one_batched_pass():
    """The KV cache must make incremental decode identical to a full pass."""
    from revo.native.model import Qwen3
    m = Qwen3(_local(SMALL), n_ctx=64, n_threads=4)
    try:
        ids = m.tok.encode("The capital of France is Paris and")
        m.reset()
        batched = m.forward(ids)

        m.reset()
        for t in ids[:-1]:
            m.forward([t])
        stepwise = m.forward([ids[-1]])
        # same arithmetic, different grouping, so allow float reassociation
        assert np.allclose(batched, stepwise, atol=2e-3)
        assert int(np.argmax(batched[0])) == int(np.argmax(stepwise[0]))
    finally:
        m.close()


@needs_model
def test_running_past_the_context_is_refused_not_corrupted():
    from revo.native.model import Qwen3
    m = Qwen3(_local(SMALL), n_ctx=32, n_threads=4)
    try:
        with pytest.raises(ValueError, match="context"):
            m.forward(list(range(40)))
    finally:
        m.close()


# ---------------------------------------------------------------------------
# the engine adapter's resource limits
# ---------------------------------------------------------------------------
def test_context_is_capped_to_a_kv_budget_the_machine_can_honour():
    """The planner sizes context for a quantised KV cache. This engine's is
    float32, so taking plan.ctx literally asked for a 9.4 GB allocation on a
    0.6B -- the run looked like a hang."""
    from revo import models as M, profiles
    from revo.engine.native import NATIVE_KV_BUDGET_GB, _capped_ctx

    for alias in ("qwen3-0.6b", "qwen3-1.7b", "qwen3-8b", "qwen3.5-4b"):
        plan = M.plan(profiles.get("laptop-igpu-16"), model=alias)
        ctx = _capped_ctx(plan.ctx, plan)
        m = plan.model
        layers = m.attn_layers or m.layers
        kv_gb = ctx * layers * m.n_head_kv * m.head_dim * 4 * 2 / 1e9
        assert kv_gb <= NATIVE_KV_BUDGET_GB + 1e-6, f"{alias}: {kv_gb:.2f} GB"
        assert ctx <= plan.ctx
        assert ctx >= 1024, f"{alias} must still get a usable window"


def test_hybrid_attention_earns_a_longer_native_context():
    """Only one layer in four holds a KV cache in the new generation, so the
    same budget buys far more context -- with no special case for it."""
    from revo import models as M, profiles
    from revo.engine.native import _capped_ctx
    hw = profiles.get("laptop-igpu-16")
    old = M.plan(hw, model="qwen3-8b")
    new = M.plan(hw, model="qwen3.5-4b")
    assert _capped_ctx(new.ctx, new) > 2 * _capped_ctx(old.ctx, old)


def test_a_short_context_request_is_honoured_not_inflated():
    from revo import models as M, profiles
    from revo.engine.native import _capped_ctx
    plan = M.plan(profiles.get("laptop-igpu-16"), model="qwen3-0.6b")
    assert _capped_ctx(2048, plan) == 2048


def test_the_engine_declines_architectures_it_cannot_run():
    from revo.native.model import SUPPORTED_ARCH
    assert "qwen3" in SUPPORTED_ARCH
    # granite (TwIL) is registered in revo but not implemented here, and the
    # engine must say which backend to use rather than fail obscurely.
    from revo import models as M
    assert M.REGISTRY["twil-8b"].arch not in SUPPORTED_ARCH


# ------------------------------------------------- the K formats' fast rows
_K_SCALE_AT = {10: (80, 82), 11: (108,), 12: (0, 2), 14: (208,)}      # where a block's fp16 scales sit


def _k_matrix(lib, rng, typ, rows, cols):
    """Random blocks of a K format. Any bits are a valid block except the
    fp16 scales, which are set to an ordinary number."""
    a = rng.integers(0, 256, (rows * cols // 256, lib.rc_block_bytes(typ)),
                     dtype=np.uint8)
    d = np.float16(0.004).tobytes()
    for p in _K_SCALE_AT[typ]:
        a[:, p], a[:, p + 1] = d[0], d[1]
    return np.ascontiguousarray(a.reshape(-1))


@pytest.mark.parametrize("typ", [10, 11, 12, 14], ids=["Q2_K", "Q3_K", "Q4_K", "Q6_K"])
def test_the_fast_rows_of_a_k_format_agree_with_the_unpacker(typ):
    import ctypes
    from revo.native import corelib
    lib = corelib.load()
    lib.rc_gemv_any.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
                                ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
                                ctypes.c_void_p]
    rng = np.random.default_rng(typ)

    def run(w, rows, cols, x):
        y = np.zeros(rows, np.float32)
        assert lib.rc_gemv_any(typ, w.ctypes.data, rows, cols, x.ctypes.data,
                               None, y.ctypes.data) == 0
        return y

    try:
        for cols in (256, 1024, 3072):
            rows = 67                       # not a multiple of any chunk
            w = _k_matrix(lib, rng, typ, rows, cols)
            for scale in (1e-3, 1.0, 40.0):
                x = (rng.standard_normal(cols) * scale).astype(np.float32)
                x[rng.integers(0, cols, 5)] = 0.0
                lib.rc_fused(0)
                slow = run(w, rows, cols, x)
                lib.rc_fused(1)
                fast = run(w, rows, cols, x)
                assert np.abs(slow).max() > 0
                # the same integers summed in another order
                assert np.abs(fast - slow).max() <= 2e-5 * np.abs(slow).max()
            # and against the weights written out as floats
            deq = np.zeros(rows * cols, np.float32)
            assert lib.rc_dequant(typ, w.ctypes.data, rows * cols // 256,
                                  deq.ctypes.data) == 0
            exact = deq.reshape(rows, cols).astype(np.float64) @ x.astype(np.float64)
            assert np.abs(fast - exact).max() <= 0.02 * np.abs(exact).max()
    finally:
        lib.rc_fused(1)


def test_top_k_in_c_finds_what_a_sort_finds():
    import ctypes
    from revo.native import corelib
    lib = corelib.load()
    lib.rc_topk.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
                            ctypes.c_void_p]
    rng = np.random.default_rng(5)
    for n, k in ((1, 1), (7, 3), (8, 8), (9, 20), (1000, 1), (1000, 40),
                 (151936, 20), (151936, 84), (4097, 1024)):
        for kind in ("random", "rising", "falling", "flat"):
            x = {"random": rng.standard_normal(n), "rising": np.arange(n),
                 "falling": -np.arange(n), "flat": np.zeros(n)}[kind].astype(np.float32)
            out = np.full(max(k, 1), -1, np.int32)
            got = lib.rc_topk(x.ctypes.data, n, k, out.ctypes.data)
            assert got == min(k, n)
            idx = out[:got]
            assert len(set(idx.tolist())) == got and idx.min() >= 0 and idx.max() < n
            want = np.sort(x)[-got:]
            assert np.array_equal(np.sort(x[idx]), want), (n, k, kind)


def _reference_pick(s: Sampler, logits, recent):
    """The sampler as first written: a copy of everything, then the filters."""
    z = logits.astype(np.float32, copy=True).ravel()
    if recent and (s.repeat_penalty != 1.0 or s.presence_penalty):
        idx = np.unique(np.asarray(list(recent)[-s.repeat_last_n:], dtype=np.int64))
        idx = idx[(idx >= 0) & (idx < z.size)]
        if s.repeat_penalty != 1.0:
            pos = z[idx] > 0
            z[idx[pos]] /= s.repeat_penalty
            z[idx[~pos]] *= s.repeat_penalty
        if s.presence_penalty:
            z[idx] -= s.presence_penalty
    if s.temperature <= 1e-6:
        return int(np.argmax(z))
    z /= s.temperature
    k = min(s.top_k if s.top_k > 0 else z.size, z.size)
    keep = np.argpartition(-z, k - 1)[:k] if k < z.size else np.arange(z.size)
    zk = z[keep]
    zk -= zk.max()
    p = np.exp(zk)
    p /= p.sum()
    order = np.argsort(-p)
    keep, p = keep[order], p[order]
    if 0.0 < s.top_p < 1.0:
        n = int(np.searchsorted(np.cumsum(p), s.top_p) + 1)
        keep, p = keep[:n], p[:n]
    if s.min_p > 0.0:
        mask = p >= s.min_p * p[0]
        if mask.any():
            keep, p = keep[mask], p[mask]
    return int(s.rng.choice(keep, p=p / p.sum()))


def test_the_sampler_picks_what_it_always_picked_and_leaves_the_logits_alone():
    rng = np.random.default_rng(11)
    for trial in range(120):
        n = int(rng.choice([50, 3000, 60000]))
        lg = (rng.standard_normal(n) * rng.uniform(0.5, 6)).astype(np.float32)
        recent = (list(rng.integers(0, n, int(rng.integers(0, 150))))
                  + list(np.argsort(lg)[-4:]))          # the favourites get penalised
        kw = dict(temperature=float(rng.choice([0, 0.3, 0.7, 1.2])),
                  top_p=float(rng.choice([0.8, 0.95, 1.0])),
                  top_k=int(rng.choice([1, 20, 40, 200, 0])),
                  min_p=float(rng.choice([0, 0.05])),
                  repeat_penalty=float(rng.choice([1.0, 1.05, 1.3])),
                  presence_penalty=float(rng.choice([0, 0.5])), seed=trial)
        before = lg.copy()
        got = Sampler(**kw)(lg, recent=recent)
        assert np.array_equal(lg, before)
        assert got == _reference_pick(Sampler(**kw), lg, recent), kw
    # a read-only or float64 input is handled, not written to
    ro = np.linspace(-3, 3, 500)
    ro.setflags(write=False)
    assert 0 <= Sampler(seed=1)(ro, recent=[1, 2, 499]) < 500


def test_a_reply_decoded_a_token_at_a_time_reads_the_same():
    toks = ["a", "b", "é", "Ã", "€", "<s>", " c", "ðŁĻĤ"]
    tk = Tokenizer(toks, [1, 1, 1, 1, 1, 3, 1, 1], [], pre="gpt-2")
    ids = [0, 2, 5, 6, 4, 7, 1, 3, 99, -1, 0]
    raw = bytearray()
    for i in ids:
        raw += tk.decode_bytes(i)
    assert raw.decode("utf-8", "replace") == tk.decode(ids, skip_special=False)
