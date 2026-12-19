"""Model families checked against their reference implementation: see
tests/families.py for what that does and does not prove."""
from __future__ import annotations

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from revo.native import corelib  # noqa: E402
from families import Writer, compare, reseed  # noqa: E402

pytestmark = pytest.mark.skipif(corelib.load() is None,
                                reason="the compiled core is not built here")


# --------------------------------------------------- DeepSeek V3 / Kimi K2
def _deepseek(tmp_path, *, groups, yarn, lead, bias=True):
    """arch "deepseek2": DeepSeek V3, V3.1, V3.2, R1, Kimi K2 and K2.5,
    GLM-4.7-Flash."""
    V, E, NH, QR, KR, NOPE, NROT, HV = 96, 64, 4, 32, 32, 32, 16, 32
    rope = {"rope_type": "default", "rope_theta": 10000.0}
    if yarn:
        rope = {"rope_type": "yarn", "rope_theta": 10000.0, "factor": 8.0,
                "beta_fast": 32, "beta_slow": 1, "mscale": 1.0,
                "mscale_all_dim": 1.0, "original_max_position_embeddings": 16}
    cfg = transformers.DeepseekV3Config(
        vocab_size=V, hidden_size=E, intermediate_size=96, moe_intermediate_size=32,
        num_hidden_layers=4, num_attention_heads=NH, num_key_value_heads=NH,
        n_shared_experts=1, n_routed_experts=8, routed_scaling_factor=2.5,
        kv_lora_rank=KR, q_lora_rank=QR, qk_rope_head_dim=NROT, v_head_dim=HV,
        qk_nope_head_dim=NOPE, n_group=groups[0], topk_group=groups[1],
        num_experts_per_tok=3, first_k_dense_replace=lead, norm_topk_prob=True,
        max_position_embeddings=512, rms_norm_eps=1e-6, rope_parameters=rope)
    model = reseed(transformers.DeepseekV3ForCausalLM(cfg))
    w = Writer("deepseek2")
    w.set(block_count=4, context_length=512, embedding_length=E, feed_forward_length=96,
          attention__head_count=NH, attention__head_count_kv=1,
          rope__freq_base=10000.0, attention__layer_norm_rms_epsilon=1e-6,
          expert_used_count=3, expert_group_count=groups[0],
          expert_group_used_count=groups[1], expert_gating_func=2,
          leading_dense_block_count=lead, vocab_size=V,
          attention__q_lora_rank=QR, attention__kv_lora_rank=KR,
          attention__key_length=KR + NROT, attention__value_length=KR,
          attention__key_length_mla=NOPE + NROT, attention__value_length_mla=HV,
          expert_feed_forward_length=32, expert_count=8, expert_shared_count=1,
          expert_weights_scale=2.5, expert_weights_norm=True,
          rope__dimension_count=NROT)
    if yarn:
        w.set(rope__scaling__type="yarn", rope__scaling__factor=8.0,
              rope__scaling__original_context_length=16,
              rope__scaling__yarn_beta_fast=32.0, rope__scaling__yarn_beta_slow=1.0,
              rope__scaling__yarn_log_multiplier=0.1)
    w.mat("token_embd.weight", model.model.embed_tokens.weight)
    w.mat("output.weight", model.lm_head.weight)
    w.vec("output_norm.weight", model.model.norm.weight)
    for L, ly in enumerate(model.model.layers):
        p, a = f"blk.{L}.", ly.self_attn
        w.vec(p + "attn_norm.weight", ly.input_layernorm.weight)
        w.vec(p + "ffn_norm.weight", ly.post_attention_layernorm.weight)
        w.vec(p + "attn_q_a_norm.weight", a.q_a_layernorm.weight)
        w.vec(p + "attn_kv_a_norm.weight", a.kv_a_layernorm.weight)
        w.mat(p + "attn_q_a.weight", a.q_a_proj.weight)
        w.mat(p + "attn_q_b.weight", a.q_b_proj.weight)
        w.mat(p + "attn_kv_a_mqa.weight", a.kv_a_proj_with_mqa.weight)
        w.mat(p + "attn_output.weight", a.o_proj.weight)
        # the joined key/value matrix is stored as two: per head, the key
        # part turned on its side and the value part as it is
        kvb = a.kv_b_proj.weight.detach().numpy().reshape(NH, NOPE + HV, KR)
        kb = np.ascontiguousarray(kvb[:, :NOPE].transpose(0, 2, 1))     # [nh, KR, nope]
        vb = np.ascontiguousarray(kvb[:, NOPE:])                        # [nh, hv, KR]
        Q8 = gguf.GGMLQuantizationType.Q8_0
        kb = gguf.quants.dequantize(gguf.quants.quantize(kb, Q8), Q8).reshape(kb.shape)
        vb = gguf.quants.dequantize(gguf.quants.quantize(vb, Q8), Q8).reshape(vb.shape)
        with torch.no_grad():
            a.kv_b_proj.weight.copy_(torch.from_numpy(np.concatenate(
                [kb.transpose(0, 2, 1), vb], axis=1).reshape(NH * (NOPE + HV), KR)))
        w.raw_mat(p + "attn_k_b.weight", kb)
        w.raw_mat(p + "attn_v_b.weight", vb)
        if L < lead:
            w.mat(p + "ffn_gate.weight", ly.mlp.gate_proj.weight)
            w.mat(p + "ffn_up.weight", ly.mlp.up_proj.weight)
            w.mat(p + "ffn_down.weight", ly.mlp.down_proj.weight)
            continue
        w.vec(p + "ffn_gate_inp.weight", ly.mlp.gate.weight)
        if bias:
            w.vec(p + "exp_probs_b.bias", ly.mlp.gate.e_score_correction_bias)
        else:
            with torch.no_grad():
                ly.mlp.gate.e_score_correction_bias.zero_()
        gu = ly.mlp.experts.gate_up_proj                # [n, 2 ff, E]: gate | up
        with torch.no_grad():
            arr = gu.detach().numpy()
            arr = gguf.quants.dequantize(gguf.quants.quantize(arr, Q8), Q8).reshape(arr.shape)
            gu.copy_(torch.from_numpy(arr))
        w.raw_mat(p + "ffn_gate_exps.weight", arr[:, :32])
        w.raw_mat(p + "ffn_up_exps.weight", arr[:, 32:])
        w.mat(p + "ffn_down_exps.weight", ly.mlp.experts.down_proj)
        sh = ly.mlp.shared_experts
        w.mat(p + "ffn_gate_shexp.weight", sh.gate_proj.weight)
        w.mat(p + "ffn_up_shexp.weight", sh.up_proj.weight)
        w.mat(p + "ffn_down_shexp.weight", sh.down_proj.weight)
    path = w.write(tmp_path / "tiny-deepseek.gguf", V, pre="deepseek-v3")
    return model, path, V


def test_deepseek_v3_stretched_positions_and_grouped_experts(tmp_path):
    model, path, V = _deepseek(tmp_path, groups=(4, 2), yarn=True, lead=1)
    compare(model, path, V)


def test_kimi_k2_layout_one_group(tmp_path):
    model, path, V = _deepseek(tmp_path, groups=(1, 1), yarn=True, lead=1)
    compare(model, path, V)


def test_glm_4_7_flash_layout_plain_positions(tmp_path):
    model, path, V = _deepseek(tmp_path, groups=(1, 1), yarn=False, lead=2)
    compare(model, path, V)


# ------------------------------------------------- shared by plain layouts
def _attn(w, p, a, *, bias=("q", "k", "v"), norms=False):
    """Ordinary attention under the names GGUF files use."""
    for part, proj in (("q", a.q_proj), ("k", a.k_proj), ("v", a.v_proj), ("output", a.o_proj)):
        nm = f"{p}attn_{part}"
        w.mat(nm + ".weight", proj.weight)
        if proj.bias is not None:
            w.vec(nm + ".bias", proj.bias)
    if norms:
        w.vec(p + "attn_q_norm.weight", a.q_norm.weight)
        w.vec(p + "attn_k_norm.weight", a.k_norm.weight)


def _mlp(w, p, mlp, suffix=""):
    w.mat(f"{p}ffn_gate{suffix}.weight", mlp.gate_proj.weight)
    w.mat(f"{p}ffn_up{suffix}.weight", mlp.up_proj.weight)
    w.mat(f"{p}ffn_down{suffix}.weight", mlp.down_proj.weight)


# --------------------------------------------------------- GLM-4.5 / 4.6 / 4.7
def test_glm4_moe(tmp_path):
    """arch "glm4moe": half of every head rotated, normed queries and keys,
    biases, one plain layer then experts with a shared one, and a draft
    head after the last layer that is left out."""
    V, E, NH, NKV, HD, FF, FE = 96, 64, 4, 2, 32, 96, 32
    cfg = transformers.Glm4MoeConfig(
        vocab_size=V, hidden_size=E, intermediate_size=FF, num_hidden_layers=4,
        num_attention_heads=NH, num_key_value_heads=NKV, head_dim=HD,
        max_position_embeddings=512, rms_norm_eps=1e-5, attention_bias=True,
        moe_intermediate_size=FE, num_experts_per_tok=3, n_shared_experts=1,
        n_routed_experts=8, routed_scaling_factor=2.5, n_group=1, topk_group=1,
        first_k_dense_replace=1, norm_topk_prob=True, use_qk_norm=True,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0,
                         "partial_rotary_factor": 0.5})
    model = reseed(transformers.Glm4MoeForCausalLM(cfg))
    w = Writer("glm4moe")
    w.set(block_count=5, context_length=512, embedding_length=E, feed_forward_length=FF,
          attention__head_count=NH, attention__head_count_kv=NKV,
          rope__freq_base=1000000.0, attention__layer_norm_rms_epsilon=1e-5,
          expert_used_count=3, expert_group_count=1, expert_group_used_count=1,
          attention__key_length=HD, attention__value_length=HD,
          rope__dimension_count=HD // 2, expert_count=8,
          expert_feed_forward_length=FE, expert_shared_count=1,
          leading_dense_block_count=1, expert_gating_func=2,
          expert_weights_scale=2.5, expert_weights_norm=True, nextn_predict_layers=1)
    w.mat("token_embd.weight", model.model.embed_tokens.weight)
    w.mat("output.weight", model.lm_head.weight)
    w.vec("output_norm.weight", model.model.norm.weight)
    for L, ly in enumerate(model.model.layers):
        p = f"blk.{L}."
        w.vec(p + "attn_norm.weight", ly.input_layernorm.weight)
        w.vec(p + "post_attention_norm.weight", ly.post_attention_layernorm.weight)
        _attn(w, p, ly.self_attn, norms=True)
        if L < 1:
            _mlp(w, p, ly.mlp)
            continue
        w.vec(p + "ffn_gate_inp.weight", ly.mlp.gate.weight)
        w.vec(p + "exp_probs_b.bias", ly.mlp.gate.e_score_correction_bias)
        gu = ly.mlp.experts.gate_up_proj.detach().numpy()
        w.raw_mat(p + "ffn_gate_exps.weight", gu[:, :FE])
        w.raw_mat(p + "ffn_up_exps.weight", gu[:, FE:])
        w.mat(p + "ffn_down_exps.weight", ly.mlp.experts.down_proj)
        _mlp(w, p, ly.mlp.shared_experts, "_shexp")
    # the draft head, as the published files carry it
    rng = np.random.default_rng(0)
    for nm, shape in (("nextn.eh_proj.weight", (E, 2 * E)), ("nextn.enorm.weight", (E,)),
                      ("nextn.hnorm.weight", (E,)), ("nextn.shared_head_norm.weight", (E,))):
        w.raw_mat("blk.4." + nm, rng.standard_normal(shape))
    w.vec("blk.4.attn_norm.weight", np.ones(E))
    compare(model, w.write(tmp_path / "tiny-glm4.gguf", V, pre="glm4"), V)


# -------------------------------------------------------------------- Seed-OSS
def test_seed_oss(tmp_path):
    """arch "seed_oss": Llama's shape with biases on queries, keys and values."""
    V, E, NH, NKV, HD, FF = 96, 64, 4, 2, 32, 96
    cfg = transformers.SeedOssConfig(
        vocab_size=V, hidden_size=E, intermediate_size=FF, num_hidden_layers=3,
        num_attention_heads=NH, num_key_value_heads=NKV, head_dim=HD,
        max_position_embeddings=512, rms_norm_eps=1e-6, attention_bias=True,
        attention_dropout=0.0, residual_dropout=0.0,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000.0})
    model = reseed(transformers.SeedOssForCausalLM(cfg))
    w = Writer("seed_oss")
    w.set(block_count=3, context_length=512, embedding_length=E, feed_forward_length=FF,
          attention__head_count=NH, attention__head_count_kv=NKV,
          rope__freq_base=10000000.0, attention__layer_norm_rms_epsilon=1e-6,
          attention__key_length=HD, attention__value_length=HD)
    w.mat("token_embd.weight", model.model.embed_tokens.weight)
    w.mat("output.weight", model.lm_head.weight)
    w.vec("output_norm.weight", model.model.norm.weight)
    for L, ly in enumerate(model.model.layers):
        p = f"blk.{L}."
        w.vec(p + "attn_norm.weight", ly.input_layernorm.weight)
        w.vec(p + "post_attention_norm.weight", ly.post_attention_layernorm.weight)
        _attn(w, p, ly.self_attn)
        _mlp(w, p, ly.mlp)
    compare(model, w.write(tmp_path / "tiny-seed.gguf", V, pre="seed-coder"), V)


def _pairs(a, n_head):
    """Queries and keys as GGUF files of Llama's family hold them: the two
    halves of every head interleaved, so neighbours turn together."""
    hd = a.shape[0] // n_head
    return a.reshape(n_head, 2, hd // 2, *a.shape[1:]).swapaxes(1, 2).reshape(a.shape)


# ------------------------------------------------ Ministral 3 / Devstral 2
def test_mistral3(tmp_path):
    """arch "mistral3": Llama's layout, positions stretched at unit length,
    and attention sharpened past multiples of the trained length."""
    V, E, NH, NKV, HD, FF = 96, 64, 4, 2, 32, 96
    cfg = transformers.Ministral3Config(
        vocab_size=V, hidden_size=E, intermediate_size=FF, num_hidden_layers=3,
        num_attention_heads=NH, num_key_value_heads=NKV, head_dim=HD,
        max_position_embeddings=512, rms_norm_eps=1e-5, tie_word_embeddings=True,
        rope_parameters={"rope_type": "yarn", "rope_theta": 1000000.0, "factor": 16.0,
                         "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0,
                         "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1,
                         "original_max_position_embeddings": 16})
    model = reseed(transformers.Ministral3ForCausalLM(cfg))
    model.tie_weights()
    w = Writer("mistral3")
    w.set(block_count=3, context_length=512, embedding_length=E, feed_forward_length=FF,
          attention__head_count=NH, attention__head_count_kv=NKV,
          attention__layer_norm_rms_epsilon=1e-5, attention__key_length=HD,
          attention__value_length=HD, vocab_size=V, rope__dimension_count=HD,
          rope__scaling__type="yarn", rope__scaling__factor=16.0,
          rope__scaling__yarn_beta_fast=32.0, rope__scaling__yarn_beta_slow=1.0,
          rope__scaling__yarn_log_multiplier=1.0,
          rope__scaling__original_context_length=16, rope__freq_base=1000000.0,
          attention__temperature_scale=0.1)
    w.mat("token_embd.weight", model.model.embed_tokens.weight)
    w.vec("output_norm.weight", model.model.norm.weight)
    for L, ly in enumerate(model.model.layers):
        p, a = f"blk.{L}.", ly.self_attn
        w.vec(p + "attn_norm.weight", ly.input_layernorm.weight)
        w.vec(p + "ffn_norm.weight", ly.post_attention_layernorm.weight)
        w.mat(p + "attn_q.weight", a.q_proj.weight, lambda x: _pairs(x, NH))
        w.mat(p + "attn_k.weight", a.k_proj.weight, lambda x: _pairs(x, NKV))
        w.mat(p + "attn_v.weight", a.v_proj.weight)
        w.mat(p + "attn_output.weight", a.o_proj.weight)
        _mlp(w, p, ly.mlp)
    compare(model, w.write(tmp_path / "tiny-mistral3.gguf", V, pre="tekken"), V)


# --------------------------------------------------------------------- Gemma 3
@pytest.mark.parametrize("linear", [False, True])
def test_gemma3(tmp_path, linear):
    """arch "gemma3": scaled embeddings, a norm before and after both halves
    of a layer, five windowed layers with their own positions then one that
    sees everything, and (4B and up) positions counted an eighth as far."""
    V, E, NH, NKV, HD, FF, NL, WIN = 96, 64, 4, 2, 32, 96, 7, 8
    types = ["full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(NL)]
    full = {"rope_type": "default", "rope_theta": 1000000.0}
    if linear:
        full = {"rope_type": "linear", "rope_theta": 1000000.0, "factor": 8.0}
    cfg = transformers.Gemma3TextConfig(
        vocab_size=V, hidden_size=E, intermediate_size=FF, num_hidden_layers=NL,
        num_attention_heads=NH, num_key_value_heads=NKV, head_dim=HD,
        max_position_embeddings=512, rms_norm_eps=1e-6, query_pre_attn_scalar=HD,
        sliding_window=WIN, layer_types=types,
        rope_parameters={"full_attention": full,
                         "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0}})
    model = reseed(transformers.Gemma3ForCausalLM(cfg))
    model.tie_weights()
    w = Writer("gemma3")
    w.set(context_length=512, embedding_length=E, block_count=NL, feed_forward_length=FF,
          attention__head_count=NH, attention__layer_norm_rms_epsilon=1e-6,
          attention__key_length=HD, attention__value_length=HD,
          rope__freq_base=1000000.0, attention__sliding_window=WIN,
          attention__head_count_kv=NKV)
    if linear:
        w.set(rope__scaling__type="linear", rope__scaling__factor=8.0)
    one = lambda x: x + 1.0                # the files hold each norm's weight plus one
    w.mat("token_embd.weight", model.model.embed_tokens.weight)
    w.vec("output_norm.weight", one(model.model.norm.weight.detach().numpy()))
    for L, ly in enumerate(model.model.layers):
        p = f"blk.{L}."
        for name, norm in (("attn_norm", ly.input_layernorm),
                           ("post_attention_norm", ly.post_attention_layernorm),
                           ("ffn_norm", ly.pre_feedforward_layernorm),
                           ("post_ffw_norm", ly.post_feedforward_layernorm),
                           ("attn_q_norm", ly.self_attn.q_norm),
                           ("attn_k_norm", ly.self_attn.k_norm)):
            w.vec(f"{p}{name}.weight", one(norm.weight.detach().numpy()))
        _attn(w, p, ly.self_attn)
        _mlp(w, p, ly.mlp)
    # seven layers that each re-norm what they add make the cache's 16-bit
    # rounding show more than elsewhere; the error grows smoothly with
    # position and never changes a choice
    compare(model, w.write(tmp_path / "tiny-gemma3.gguf", V, tok_model="gpt2"), V, tol=1e-3)


# ------------------------------------------------------------------ Phi-4-mini
def test_phi3(tmp_path):
    """arch "phi3": queries, keys and values in one matrix, gate and up in
    another, three quarters of each head rotated, with a list of divisors
    for the rotation speeds and a fixed stretch."""
    import math
    V, E, NH, NKV, HD, FF, ROT = 96, 64, 2, 1, 32, 96, 24
    rng = np.random.default_rng(3)
    short = (1.0 + 0.2 * rng.random(ROT // 2)).tolist()
    long = (1.0 + 4.0 * rng.random(ROT // 2)).tolist()
    cfg = transformers.Phi3Config(
        vocab_size=V, hidden_size=E, intermediate_size=FF, num_hidden_layers=3,
        num_attention_heads=NH, num_key_value_heads=NKV, max_position_embeddings=512,
        original_max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=True,
        bos_token_id=1, eos_token_id=2, pad_token_id=2,
        rope_parameters={"rope_type": "longrope", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.75, "short_factor": short,
                         "long_factor": long, "original_max_position_embeddings": 256})
    model = reseed(transformers.Phi3ForCausalLM(cfg))
    model.tie_weights()
    w = Writer("phi3")
    w.set(rope__scaling__attn_factor=math.sqrt(1 + math.log(2) / math.log(256)),
          context_length=512, rope__scaling__original_context_length=256,
          embedding_length=E, feed_forward_length=FF, block_count=3,
          attention__head_count=NH, attention__head_count_kv=NKV,
          attention__layer_norm_rms_epsilon=1e-5, rope__dimension_count=ROT,
          rope__freq_base=10000.0, attention__sliding_window=512)
    w.mat("token_embd.weight", model.model.embed_tokens.weight)
    w.vec("output_norm.weight", model.model.norm.weight)
    w.vec("rope_factors_long.weight", np.asarray(long))
    w.vec("rope_factors_short.weight", np.asarray(short))
    for L, ly in enumerate(model.model.layers):
        p = f"blk.{L}."
        w.vec(p + "attn_norm.weight", ly.input_layernorm.weight)
        w.vec(p + "ffn_norm.weight", ly.post_attention_layernorm.weight)
        w.mat(p + "attn_qkv.weight", ly.self_attn.qkv_proj.weight)
        w.mat(p + "attn_output.weight", ly.self_attn.o_proj.weight)
        w.mat(p + "ffn_up.weight", ly.mlp.gate_up_proj.weight)
        w.mat(p + "ffn_down.weight", ly.mlp.down_proj.weight)
    compare(model, w.write(tmp_path / "tiny-phi.gguf", V, pre="gpt-4o"), V)


# --------------------------------------------------------------------- Llama 4
@pytest.mark.parametrize("n_exp,step", [(4, 1), (128, 2)])
def test_llama4(tmp_path, n_exp, step):
    """arch "llama4": one expert per token whose weight multiplies its input,
    a shared expert beside it, every fourth layer without positions and
    sharpened with distance instead. The 128-expert model has experts on
    every other layer and does not norm its queries and keys."""
    V, E, NH, NKV, HD, FE, FF = 96, 64, 4, 2, 32, 32, 96
    cfg = transformers.Llama4TextConfig(
        vocab_size=V, hidden_size=E, intermediate_size=FE, intermediate_size_mlp=FF,
        num_hidden_layers=4, num_attention_heads=NH, num_key_value_heads=NKV,
        head_dim=HD, num_experts_per_tok=1, num_local_experts=n_exp,
        interleave_moe_layer_step=step, use_qk_norm=n_exp != 128,
        max_position_embeddings=512, rms_norm_eps=1e-5, attention_chunk_size=4096,
        floor_scale=16, attn_scale=0.1, pad_token_id=0,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0})
    model = reseed(transformers.Llama4ForCausalLM(cfg))
    w = Writer("llama4")
    w.set(block_count=4, context_length=512, embedding_length=E, feed_forward_length=FF,
          attention__head_count=NH, attention__head_count_kv=NKV,
          rope__freq_base=500000.0, attention__layer_norm_rms_epsilon=1e-5,
          expert_count=n_exp, expert_used_count=1, attention__key_length=HD,
          attention__value_length=HD, vocab_size=V, rope__dimension_count=HD,
          interleave_moe_layer_step=step, expert_feed_forward_length=FE,
          attention__temperature_length=16)       # the real files leave this at 8192
    w.mat("token_embd.weight", model.model.embed_tokens.weight)
    w.mat("output.weight", model.lm_head.weight)
    w.vec("output_norm.weight", model.model.norm.weight)
    for L, ly in enumerate(model.model.layers):
        p = f"blk.{L}."
        w.vec(p + "attn_norm.weight", ly.input_layernorm.weight)
        w.vec(p + "ffn_norm.weight", ly.post_attention_layernorm.weight)
        _attn(w, p, ly.self_attn)
        ff = ly.feed_forward
        if not hasattr(ff, "experts"):
            _mlp(w, p, ff)
            continue
        w.vec(p + "ffn_gate_inp.weight", ff.router.weight)
        gu = ff.experts.gate_up_proj.detach().numpy()          # [n, E, 2 ff]
        w.raw_mat(p + "ffn_gate_exps.weight", gu[:, :, :FE].transpose(0, 2, 1))
        w.raw_mat(p + "ffn_up_exps.weight", gu[:, :, FE:].transpose(0, 2, 1))
        w.raw_mat(p + "ffn_down_exps.weight",
                  ff.experts.down_proj.detach().numpy().transpose(0, 2, 1))
        _mlp(w, p, ff.shared_expert, "_shexp")
    compare(model, w.write(tmp_path / "tiny-llama4.gguf", V, pre="llama4"), V)


# ------------------------------------------------------------- Mistral Small 4
def test_mistral4(tmp_path):
    """arch "mistral4": DeepSeek's latent attention, experts chosen by
    softmax, each expert's gate and up rows stored as one matrix."""
    V, E, NH, QR, KR, NOPE, NROT, HV, FE = 96, 64, 4, 32, 32, 32, 16, 32, 32
    cfg = transformers.Mistral4Config(
        vocab_size=V, hidden_size=E, intermediate_size=96, moe_intermediate_size=FE,
        num_hidden_layers=3, num_attention_heads=NH, num_key_value_heads=NH,
        n_shared_experts=1, n_routed_experts=8, routed_scaling_factor=1.0,
        kv_lora_rank=KR, q_lora_rank=QR, qk_rope_head_dim=NROT, v_head_dim=HV,
        qk_nope_head_dim=NOPE, n_group=1, topk_group=1, num_experts_per_tok=3,
        first_k_dense_replace=0, norm_topk_prob=True, max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "yarn", "rope_theta": 10000.0, "factor": 8.0,
                         "beta_fast": 32, "beta_slow": 1, "mscale": 1.0,
                         "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.0,
                         "original_max_position_embeddings": 16})
    model = reseed(transformers.Mistral4ForCausalLM(cfg))
    w = Writer("mistral4")
    w.set(block_count=3, context_length=512, embedding_length=E, feed_forward_length=96,
          attention__head_count=NH, attention__head_count_kv=1,
          rope__scaling__type="yarn", rope__scaling__factor=8.0,
          rope__scaling__original_context_length=16,
          rope__scaling__yarn_beta_fast=32.0, rope__scaling__yarn_beta_slow=1.0,
          rope__freq_base=10000.0, attention__layer_norm_rms_epsilon=1e-6,
          expert_used_count=3, expert_group_count=1, expert_group_used_count=1,
          attention__key_length=KR + NROT, attention__value_length=KR,
          leading_dense_block_count=0, vocab_size=V,
          attention__q_lora_rank=QR, attention__kv_lora_rank=KR,
          attention__key_length_mla=NOPE + NROT, attention__value_length_mla=HV,
          expert_feed_forward_length=FE, expert_count=8, expert_shared_count=1,
          expert_weights_scale=1.0, expert_weights_norm=True,
          rope__dimension_count=NROT, rope__scaling__yarn_log_multiplier=0.1)
    w.mat("token_embd.weight", model.model.embed_tokens.weight)
    w.mat("output.weight", model.lm_head.weight)
    w.vec("output_norm.weight", model.model.norm.weight)
    for L, ly in enumerate(model.model.layers):
        p, a = f"blk.{L}.", ly.self_attn
        w.vec(p + "attn_norm.weight", ly.input_layernorm.weight)
        w.vec(p + "ffn_norm.weight", ly.post_attention_layernorm.weight)
        w.vec(p + "attn_q_a_norm.weight", a.q_a_layernorm.weight)
        w.vec(p + "attn_kv_a_norm.weight", a.kv_a_layernorm.weight)
        w.mat(p + "attn_q_a.weight", a.q_a_proj.weight)
        w.mat(p + "attn_q_b.weight", a.q_b_proj.weight)
        w.mat(p + "attn_kv_a_mqa.weight", a.kv_a_proj_with_mqa.weight)
        w.mat(p + "attn_output.weight", a.o_proj.weight)
        kvb = a.kv_b_proj.weight.detach().numpy().reshape(NH, NOPE + HV, KR)
        w.raw_mat(p + "attn_k_b.weight", kvb[:, :NOPE].transpose(0, 2, 1))
        w.raw_mat(p + "attn_v_b.weight", kvb[:, NOPE:])
        w.vec(p + "ffn_gate_inp.weight", ly.mlp.gate.weight)
        w.mat(p + "ffn_gate_up_exps.weight", ly.mlp.experts.gate_up_proj)
        w.mat(p + "ffn_down_exps.weight", ly.mlp.experts.down_proj)
        _mlp(w, p, ly.mlp.shared_experts, "_shexp")
    compare(model, w.write(tmp_path / "tiny-mistral4.gguf", V, pre="tekken"), V)
