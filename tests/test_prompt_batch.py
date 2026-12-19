"""Reading a prompt a layer at a time must leave the model exactly where
reading it token by token does.

Models with delta-net layers or an expert cache used to read a prompt one
token at a time, at the speed of generating. rc_prompt_any takes a whole
batch through one layer before the next: each matrix is unpacked once for
all the tokens and each expert is fetched once. This builds a small model
laid out like Qwen3.5 (three delta-net layers to one attention layer, a
mixture of experts with a shared expert) and checks both ways agree, with
the experts in memory and with them read from the drive.
"""
from __future__ import annotations

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from revo.native import corelib  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")

E, NH, NKV, HD, NROT = 256, 4, 2, 64, 16
NK, NV, DS, KC = 2, 4, 64, 4
KEY, VAL = NK * DS, NV * DS
CD = 2 * KEY + VAL
NEXP, NUSED, FF = 8, 2, 256
VOCAB, NLAYER = 64, 4
Q4K = gguf.GGMLQuantizationType.Q4_K


def _build(tmp_path, rng):
    tensors = []

    def mat(name, *shape, scale=None):
        # Q4_K written directly (the gguf package cannot): per 256 weights a
        # scale, an offset scale, 12 bytes of 6-bit sub-scales and 128 bytes
        # of 4-bit values. Random bytes are valid; the two scales are set so
        # the weights come out near zero mean and the usual size.
        nb = shape[-1] // 256
        raw = np.frombuffer(rng.bytes(int(np.prod(shape[:-1])) * nb * 144),
                            dtype=np.uint8).reshape(-1, 144).copy()
        d = (scale or 1.0 / np.sqrt(shape[-1])) / 150.0
        raw[:, 0:2] = np.frombuffer(np.float16(d).tobytes(), dtype=np.uint8)
        raw[:, 2:4] = np.frombuffer(np.float16(7.5 * d).tobytes(), dtype=np.uint8)
        tensors.append((name, raw.reshape(*shape[:-1], nb * 144), True))

    def vec(name, *shape, around=1.0, spread=0.1):
        tensors.append((name, (around + spread * rng.standard_normal(shape)).astype(np.float32),
                        False))

    mat("token_embd.weight", VOCAB, E, scale=1.0)
    mat("output.weight", VOCAB, E)
    vec("output_norm.weight", E)
    for L in range(NLAYER):
        p = f"blk.{L}."
        vec(p + "attn_norm.weight", E)
        vec(p + "post_attention_norm.weight", E)
        if (L + 1) % 4:
            mat(p + "attn_qkv.weight", CD, E)
            mat(p + "attn_gate.weight", VAL, E)
            vec(p + "ssm_conv1d.weight", CD, KC, around=0.0, spread=0.5)
            vec(p + "ssm_dt.bias", NV, around=0.0, spread=0.5)
            vec(p + "ssm_a", NV, around=-0.5)
            vec(p + "ssm_beta.weight", NV, E, around=0.0, spread=0.06)
            vec(p + "ssm_alpha.weight", NV, E, around=0.0, spread=0.06)
            vec(p + "ssm_norm.weight", DS)
            mat(p + "ssm_out.weight", E, VAL)
        else:
            mat(p + "attn_q.weight", NH * 2 * HD, E)
            mat(p + "attn_k.weight", NKV * HD, E)
            mat(p + "attn_v.weight", NKV * HD, E)
            mat(p + "attn_output.weight", E, NH * HD)
            vec(p + "attn_q_norm.weight", HD)
            vec(p + "attn_k_norm.weight", HD)
        vec(p + "ffn_gate_inp.weight", NEXP, E, around=0.0, spread=0.3)
        mat(p + "ffn_gate_exps.weight", NEXP, FF, E)
        mat(p + "ffn_up_exps.weight", NEXP, FF, E)
        mat(p + "ffn_down_exps.weight", NEXP, E, FF)
        vec(p + "ffn_gate_inp_shexp.weight", E, around=0.0, spread=0.3)
        mat(p + "ffn_gate_shexp.weight", FF, E)
        mat(p + "ffn_up_shexp.weight", FF, E)
        mat(p + "ffn_down_shexp.weight", E, FF)
    path = tmp_path / "tiny-qwen35.gguf"
    wr = gguf.GGUFWriter(str(path), "qwen35moe")
    a = "qwen35moe."
    for k, v in (("block_count", NLAYER), ("context_length", 4096), ("embedding_length", E),
                 ("attention.head_count", NH), ("attention.head_count_kv", NKV),
                 ("attention.key_length", HD), ("attention.value_length", HD),
                 ("rope.dimension_count", NROT), ("expert_count", NEXP),
                 ("expert_used_count", NUSED), ("expert_feed_forward_length", FF),
                 ("expert_shared_feed_forward_length", FF), ("ssm.conv_kernel", KC),
                 ("ssm.state_size", DS), ("ssm.group_count", NK), ("ssm.time_step_rank", NV),
                 ("ssm.inner_size", VAL), ("full_attention_interval", 4)):
        wr.add_uint32(a + k, v)
    wr.add_float32(a + "rope.freq_base", 1e7)
    wr.add_float32(a + "attention.layer_norm_rms_epsilon", 1e-6)
    wr.add_string("tokenizer.ggml.model", "gpt2")
    wr.add_string("tokenizer.ggml.pre", "qwen2")
    wr.add_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(VOCAB)])
    wr.add_array("tokenizer.ggml.token_type", [1] * VOCAB)
    wr.add_array("tokenizer.ggml.merges", ["t 0"])
    for name, data, quantised in tensors:
        if quantised:
            wr.add_tensor(name, data, raw_dtype=Q4K)
        else:
            wr.add_tensor(name, data)
    wr.write_header_to_file()
    wr.write_kv_data_to_file()
    wr.write_tensors_to_file()
    wr.close()
    return path


def _both_ways(m, tokens, more):
    """Scores after the prompt and after each of a few more tokens, with the
    prompt read in batches and then token by token."""
    out = []
    for batch in (True, False):
        m.reset()
        m._batch_ok = None if batch else False
        got = [m.forward(tokens)]
        assert m.pos == len(tokens)
        got += [m.forward([t]) for t in more]
        out.append(np.concatenate(got).astype(np.float64))
        if batch:
            assert m._batch_ok is True, "this model should be read in batches"
    return out


@pytest.mark.parametrize("on_drive", [False, True])
def test_a_prompt_read_in_batches_matches_token_by_token(tmp_path, monkeypatch, on_drive):
    from revo.native import fast
    from revo.native.fast import FastModel, can_run
    rng = np.random.default_rng(11)
    path = _build(tmp_path, rng)
    ok, why = can_run(path)
    assert ok, why
    monkeypatch.setattr(fast, "BATCH", 24)          # several batches, and a ragged last one
    if on_drive:
        monkeypatch.setenv("REVO_EXPERT_CACHE", "1")
    tokens = [int(x) for x in rng.integers(0, VOCAB, 70)]
    more = [int(x) for x in rng.integers(0, VOCAB, 6)]
    m = FastModel(path, n_ctx=256, n_threads=2, ram_cap_gb=1e-4 if on_drive else 0)
    try:
        assert m._any and m.xc_on == on_drive
        a, b = _both_ways(m, tokens, more)
    finally:
        m.close()
    err = np.abs(a - b).max() / np.abs(b).max()
    assert err < 2e-3, f"relative difference {err:.3g}"
    assert (a.argmax(-1) == b.argmax(-1)).all()


def test_short_prompts_and_unsupported_models_go_token_by_token(tmp_path):
    from revo.native.fast import FastModel, BATCH_MIN
    path = _build(tmp_path, np.random.default_rng(3))
    m = FastModel(path, n_ctx=64, n_threads=2)
    try:
        m.forward(list(range(BATCH_MIN - 1)))
        assert m._batch_ok is None and m.pos == BATCH_MIN - 1     # never asked
    finally:
        m.close()
