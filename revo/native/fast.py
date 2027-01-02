"""revo's own engine, compiled: runs a GGUF with its weights still packed.

`model.py` expands every tensor to float32, which is simple and is why it
cannot open anything large: a 30B model would need 120 GB. This module never
expands a matrix. The file is memory-mapped and each product is computed by
`revocore` (C, AVX2) straight from the quantised blocks, so a 10.8 GB file
needs 10.8 GB of address space and only the pages a token touches.

What runs here in Python is the outline of a transformer -- norms, rotary
embedding, the expert router -- a few dozen small array operations per layer.
Everything that touches a weight matrix or the KV cache is one call into C.

Supported: Qwen3 / Qwen2 dense and Qwen3 mixture-of-experts, with matrices in
Q4_K, Q5_K, Q6_K, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S or IQ4_XS (float and Q8_0
matrices are accepted too and multiplied by numpy).
"""
from __future__ import annotations

import ctypes
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import corelib
from .gguf_file import GGUFFile
from .model import ModelConfig, _rms_norm, _softmax
from .quants import dequantize
from .tokenizer import Tokenizer

SUPPORTED_ARCH = ("qwen3", "qwen2", "qwen3moe", "gpt-oss", "llama", "qwen3next",
                  "qwen35", "qwen35moe", "granite", "glm-dsa", "deepseek2",
                  "glm4moe", "seed_oss", "mistral3", "gemma3", "phi3", "muse-glimmer",
                  "llama4", "mistral4", "qwen4exp", "nemochonk", "step35",
                  "deepseek41")
# latent attention can stretch its position encoding one way only
_MLA_ROPE = (None, "", "none", "yarn")
FLOAT_TYPES = (0, 1, 30)             # F32, F16, BF16: multiplied unrounded
HALF_TYPES = {30: -2, 1: -3}         # BF16, F16: what the core is told
# families whose "post_attention_norm" really comes after attention; in the
# others that name is the norm before the feed-forward
_POST_NORM = ("gemma3", "muse-glimmer")
CHUNK = 64            # tokens per forward step when reading a prompt
BATCH = 512           # the same, for models read a layer at a time (_prompt_batch)
BATCH_NEMO = 1024     # NemoChonk: more, as an expert is read from the drive once a batch
NEMO_FIRST = 96       # its first and smallest batch, which tells how fast this machine is
BATCH_MIN = 16        # shorter prompts go token by token
BATCH_TAIL = 4        # the last tokens always do: they warm the expert cache
SNAPS_KEPT = 8        # copies of a running state kept to go back to
_BLOCK_PARTS = (
    "attn_norm.weight", "ffn_norm.weight", "attn_q_norm.weight",
    "attn_k_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "attn_output.weight", "attn_q.bias", "attn_k.bias", "attn_v.bias",
    "attn_output.bias", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    "ffn_gate_inp.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
    "ffn_down_exps.weight",
    # gpt-oss
    "post_attention_norm.weight", "attn_sinks.weight", "ffn_gate_inp.bias",
    "ffn_gate_exps.bias", "ffn_up_exps.bias", "ffn_down_exps.bias",
    # Qwen3-Next
    "attn_qkv.weight", "attn_gate.weight", "ssm_ba.weight", "ssm_conv1d.weight",
    "ssm_dt.bias", "ssm_a", "ssm_norm.weight", "ssm_out.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "ffn_gate_inp_shexp.weight",
    # Qwen3.5
    "ssm_beta.weight", "ssm_alpha.weight",
    # latent attention (GLM-5)
    "attn_q_a.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight",
    "attn_k_b.weight", "attn_v_b.weight", "attn_q_a_norm.weight",
    "attn_kv_a_norm.weight", "exp_probs_b.bias",
    # Gemma
    "post_ffw_norm.weight",
    # Mistral 4: an expert's gate and up rows in one matrix
    "ffn_gate_up_exps.weight",
    # Qwen4: several residual streams, joined delta-net matrices, and the
    # layer that adds an embedding of the last few tokens together
    "hc_attn_norm.weight", "hc_ffn_norm.weight", "hc_attn_up.weight",
    "hc_ffn_up.weight", "hc_attn_down_inject.weight", "hc_ffn_down_inject.weight",
    "attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ple_key.weight",
    "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight",
    "ple_norm_conv.weight", "ple_conv1d.weight",
    # NemoChonk (Mistral 5 Nano): streams mixed by small matrices, experts
    # that work on a narrow copy of the state
    "hc_attn_mix.weight", "hc_attn_read.weight", "hc_attn_write.weight",
    "hc_ffn_mix.weight", "hc_ffn_read.weight", "hc_ffn_write.weight",
    "hc_moe_read.weight", "ssm_a.weight", "ffn_latent_down.weight",
    "ffn_latent_up.weight", "ffn_pre_exp_norm.weight", "ffn_routed_norm.weight")
_MLA_MATS = ("attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_k_b", "attn_v_b",
             "attn_output")
_REC_MATS = ("attn_qkv", "attn_gate", "ssm_ba", "ssm_out")
_REC_MATS35 = ("attn_qkv", "attn_gate", "ssm_beta", "ssm_out", "ssm_alpha")
_SHEXP_MATS = ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp")
KNOWN_TENSORS = frozenset(_BLOCK_PARTS + (
    "token_embd.weight", "output.weight", "output_norm.weight",
    "rope_freqs.weight", "rope_factors_long.weight", "rope_factors_short.weight",
    "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight",
    "per_layer_token_embd.weight", "hc_head_read.weight"))
_HC_MATS = ("hc_attn_down_inject", "hc_attn_up", "hc_ffn_down_inject", "hc_ffn_up")
_PLE_TABLE = "per_layer_token_embd.weight"
# NemoChonk: what the reference fixes rather than reads from the file -- a
# delta-net head is written three times a token, and its squared-ReLU
# activation is softly capped at 16
_NEMO_REP = 3
_NEMO_CLAMP = 16.0
_NEMO_VECS = ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a.weight", "ssm_norm.weight",
              "hc_attn_mix.weight", "hc_attn_read.weight", "hc_attn_write.weight",
              "hc_ffn_mix.weight", "hc_ffn_read.weight", "hc_ffn_write.weight",
              "hc_moe_read.weight", "ffn_pre_exp_norm.weight", "ffn_routed_norm.weight")
STATE_MAGIC = "revo-kv-2"            # 2: the cache became 16-bit


# the stacks of experts, and what rules out reading them from the drive
_EXPERT_TENSOR = re.compile(r"\.ffn_(gate|up|down)_exps\.weight$")
_EXPERT_EXTRA = re.compile(r"\.ffn_(gate|up|down)_exps\.bias$|\.ffn_gate_up_exps\.weight$")


class Unsupported(NotImplementedError):
    """This file needs something the compiled engine does not implement."""


def why_not(g) -> str:
    """Why this engine cannot run a file with this header ("" when it can).
    Needs only the settings and the list of tensors, not the weights."""
    if g.arch not in SUPPORTED_ARCH:
        return (f"architecture {g.arch!r} is not implemented by "
                       f"revo's engine yet (it runs "
                       f"{', '.join(SUPPORTED_ARCH)})")
    if g.arch == "deepseek41":
        from . import ds41
        return ds41.why_not(g)
    n_layer = int(g.kv("block_count", 0) or 0) - \
        int(g.kv("nextn_predict_layers", 0) or 0)
    if g.kv("attention.key_length_mla") and \
            g.kv("rope.scaling.type") not in _MLA_ROPE:
        return "this file stretches its position encoding in a way " \
                      "latent attention here does not implement"
    if g.arch == "deepseek2" and not g.kv("attention.key_length_mla"):
        return ("this file was converted in an older layout "
                       "(one joined key/value matrix per layer); a newer "
                       "conversion of the same model runs")
    for name, t in g.tensors.items():
        if name.startswith("blk."):
            # Two parts are deliberately not loaded. The draft head
            # (blocks after the model's own, and "nextn" tensors) only
            # speeds decoding up. GLM-5's "indexer" picks which 2,048
            # earlier tokens a token may look at; with a context no
            # longer than that it picks all of them, so the context is
            # capped there instead.
            if int(name.split(".")[1]) >= n_layer or ".nextn." in name or \
                    (g.arch in ("glm-dsa", "qwen4exp", "nemochonk") and ".indexer." in name):
                continue
        if name.endswith("_exps.weight") and t.ggml_type not in corelib.ALL_TYPES \
                and t.ggml_type not in FLOAT_TYPES:
            return f"{name} is stored in a format with no kernel yet"
        if g.arch == "gpt-oss" and name.endswith(".weight") and \
                len(t.shape) >= 2 and "gate_inp" not in name and (
                t.ggml_type not in corelib.ALL_TYPES or int(t.shape[-1]) %
                (32 if t.ggml_type in corelib.BLOCK32_TYPES else 256)):
            return f"{name} is stored in a format with no kernel yet"
        # A tensor this engine would not use is a part of the model it
        # would silently leave out. Refuse rather than produce nonsense.
        part = name.split(".", 2)[2] if name.startswith("blk.") else name
        if part not in KNOWN_TENSORS:
            return (f"the file has a tensor this engine does not "
                           f"implement ({name})")
    if g.arch == "qwen4exp":
        if not g.has("blk.0.hc_attn_down_inject.weight") or \
                not g.has("blk.0.attn_qkv_gate.weight"):
            return "this Qwen4 file keeps its matrices apart, a layout not built here"
        if len(g.kv("ple.layers", []) or []) > 1:
            return "this file adds n-gram embeddings at more than one layer"
        if g.kv("ple.layers") and not g.has(_PLE_TABLE):
            return ("the file with the n-gram embedding table is missing "
                    "(a Qwen4 model is two files and needs both)")
    if g.arch == "nemochonk":
        why = _nemo_why_not(g)
        if why:
            return why
    if g.arch == "step35":
        why = _step_why_not(g)
        if why:
            return why
    hd = int(g.kv("attention.key_length", 0) or 0) or (
        int(g.kv("embedding_length", 0) or 0) // max(1, int(
            np.max(g.kv("attention.head_count", 1) or 1))))
    if not g.kv("attention.key_length_mla") and (hd % 32 or hd > 256):
        return f"its attention heads are {hd} wide, a size with no kernel here"
    return ""


def _per_layer(g, key: str, L: int, default=0):
    """A setting the file gives once, or once per layer."""
    v = g.kv(key, default)
    if isinstance(v, (list, tuple, np.ndarray)):
        return v[L] if L < len(v) else default
    return default if v is None else v


def _step_why_not(g) -> str:
    """Why a Step 3.5 / 3.7 file cannot be run ("" when it can). Its layers
    are not alike (two numbers of query heads, a gate per head), so the
    shapes are held against the settings here and not found out by reading
    past the end of a matrix."""
    n = lambda k: int(g.kv(k, 0) or 0)
    E, hd = n("embedding_length"), n("attention.key_length")
    if E < 1 or hd < 1 or n("attention.value_length") not in (0, hd):
        return "its attention heads have keys and values of different widths"
    if not isinstance(g.kv("attention.sliding_window_pattern"), (list, tuple, np.ndarray)):
        return "it does not say which of its layers see only a window"
    kvs = {int(_per_layer(g, "attention.head_count_kv", L))
           for L in range(n("block_count") - n("nextn_predict_layers"))}
    if len(kvs) != 1 or 0 in kvs:
        return "its layers have different numbers of key heads"
    kv = kvs.pop()
    for L in range(n("block_count") - n("nextn_predict_layers")):
        p, nh = f"blk.{L}.", int(_per_layer(g, "attention.head_count", L))
        if nh < 1 or nh % kv:
            return f"{p} has {nh} query heads on {kv} key heads"
        want = {"attn_q": (nh * hd, E), "attn_k": (kv * hd, E), "attn_v": (kv * hd, E),
                "attn_output": (E, nh * hd), "attn_gate": (nh, E)}
        for nm, shape in want.items():
            t = g.tensors.get(p + nm + ".weight")
            if t is None:
                return f"the file is missing {p}{nm}.weight"
            if tuple(int(x) for x in t.shape) != shape:
                return (f"{p}{nm}.weight has shape {tuple(t.shape)}, not the "
                        f"{shape} this layout needs")
        moe = g.has(p + "ffn_gate_inp.weight")
        if moe != g.has(p + "ffn_gate_shexp.weight"):
            return f"{p} has experts without a shared one, or the reverse"
        if not moe and float(_per_layer(g, "swiglu_clamp_exp", L, 0.0) or 0.0):
            return f"{p} limits a plain feed-forward, which is not built here"
    return ""


def _nemo_layout(g) -> tuple[dict, list[dict]]:
    """NemoChonk's sizes, and for each layer what kind it is, read from the
    settings and from which tensors are there (not from the weights)."""
    n = lambda k: int(g.kv(k, 0) or 0)
    d = {"E": n("embedding_length"), "nh": n("attention.head_count"),
         "hd": n("attention.key_length"), "H": n("hyper_connection.count"),
         "h": n("ssm.group_count"), "ds": n("ssm.state_size"),
         "inner": n("ssm.inner_size"), "kc": n("ssm.conv_kernel"),
         "lat": n("moe_latent_size"), "ne": n("expert_count"), "r": _NEMO_REP,
         "n_layer": n("block_count") - n("nextn_predict_layers")}
    d["dv"] = d["inner"] // d["h"] if d["h"] else 0
    layers = []
    for L in range(d["n_layer"]):
        p = f"blk.{L}."
        rows = lambda nm: int(g.tensors[p + nm].shape[0]) if g.has(p + nm) else 0
        layers.append({"rec": g.has(p + "ssm_conv1d.weight"),
                       "moe": g.has(p + "ffn_gate_inp.weight"),
                       "ff": rows("ffn_up.weight"), "f": rows("ffn_up_shexp.weight")})
    return d, layers


def _nemo_why_not(g) -> str:
    """Why a NemoChonk file cannot be run ("" when it can): every tensor the
    layout needs must be there in the shape the engine multiplies it in."""
    d, layers = _nemo_layout(g)
    E, nh, hd, H, h, ds, dv, kc, lat, ne, r = (d[k] for k in (
        "E", "nh", "hd", "H", "h", "ds", "dv", "kc", "lat", "ne", "r"))
    if not g.has("output_norm.weight") or not g.has("hc_head_read.weight"):
        return ("this file holds the model's draft head only, not the model "
                "(kept beside the model, it is used by itself)")
    if not 1 <= H <= 8:
        return f"{H} residual streams is not a number this engine handles"
    if int(g.kv("expert_gating_func", 0) or 0) != 2 or \
            int(g.kv("expert_shared_count", 0) or 0) != 1:
        return "its experts are chosen or shared in a way not built here"
    if str(g.kv("router_bias_space", "")) not in ("score", "logit"):
        return "its router bias is applied in a way not built here"
    if int(g.kv("attention.value_length", hd) or hd) != hd or E < 1 or nh < 1:
        return "its attention heads have keys and values of different widths"
    if any(ly["rec"] for ly in layers) and (
            not 1 <= h <= 256 or ds < 1 or kc < 2 or d["inner"] != h * dv or
            not 1 <= dv <= ds or int(g.kv("ssm.time_step_rank", 0) or 0) != h):
        return "its delta-net settings are not ones this engine handles"
    fs = {ly["f"] for ly in layers if ly["moe"]}
    if len(fs) > 1 or (fs and (lat < 1 or ne < 1 or 0 in fs)):
        return "its expert layers are not all the same size"
    f = fs.pop() if fs else 0
    want: dict[str, tuple] = {"output_norm.weight": (E,), "hc_head_read.weight": (H,)}
    for L, ly in enumerate(layers):
        p = f"blk.{L}."
        want.update({p + "attn_norm.weight": (E,), p + "hc_attn_read.weight": (H,),
                     p + "hc_attn_write.weight": (H,), p + "hc_attn_mix.weight": (H, H)})
        if ly["rec"]:
            want.update({
                p + "attn_q.weight": (h * ds, E), p + "attn_k.weight": (h * ds * r, E),
                p + "attn_v.weight": (h * dv * r, E), p + "attn_output.weight": (E, h * dv),
                p + "attn_gate.weight": (h * dv, E),
                p + "ssm_conv1d.weight": (h * (ds + r * (ds + dv)), kc),
                p + "ssm_alpha.weight": (h, E), p + "ssm_beta.weight": (h * r, E),
                p + "ssm_a.weight": (h,), p + "ssm_dt.bias": (h,),
                p + "ssm_norm.weight": (h * dv,)})
        else:                             # every query head on one key/value head
            want.update({
                p + "attn_q.weight": (nh * hd, E), p + "attn_k.weight": (hd, E),
                p + "attn_v.weight": (hd, E), p + "attn_output.weight": (E, nh * hd)})
        if ly["moe"] or ly["ff"]:
            want.update({p + "ffn_norm.weight": (E,), p + "hc_ffn_read.weight": (H,),
                         p + "hc_ffn_write.weight": (H,), p + "hc_ffn_mix.weight": (H, H)})
        elif g.has(p + "ffn_norm.weight"):
            return f"{p}ffn_norm is there without a feed-forward to go with it"
        if ly["moe"]:
            want.update({
                p + "hc_moe_read.weight": (H,), p + "ffn_pre_exp_norm.weight": (E,),
                p + "ffn_gate_inp.weight": (ne, E), p + "exp_probs_b.bias": (ne,),
                p + "ffn_latent_down.weight": (lat, E), p + "ffn_latent_up.weight": (E, lat),
                p + "ffn_routed_norm.weight": (lat,),
                p + "ffn_up_exps.weight": (ne, f, lat), p + "ffn_down_exps.weight": (ne, lat, f),
                p + "ffn_up_shexp.weight": (f, E), p + "ffn_down_shexp.weight": (E, f)})
            if ly["ff"]:
                return f"{p} has both a plain feed-forward and experts"
        elif ly["ff"]:
            want.update({p + "ffn_up.weight": (ly["ff"], E), p + "ffn_down.weight": (E, ly["ff"])})
    for name, shape in want.items():
        t = g.tensors.get(name)
        if t is None:
            return f"the file is missing {name}"
        if tuple(int(x) for x in t.shape) != shape:
            return (f"{name} has shape {tuple(t.shape)}, not the {shape} "
                    f"this layout needs")
        if len(shape) >= 2 and t.ggml_type not in corelib.ALL_TYPES \
                and t.ggml_type not in FLOAT_TYPES:
            return f"{name} is stored in a format with no kernel yet"
    # anything in a block that the layout above does not account for would be
    # a part silently left out (the indexer is: see FastModel)
    n_layer = d["n_layer"]
    for name in g.tensors:
        if name.startswith("blk.") and int(name.split(".")[1]) < n_layer and \
                ".indexer." not in name and ".nextn." not in name and name not in want:
            return f"the file has a tensor this layout does not use ({name})"
    # the per-layer settings, where the file gives them, must say the same
    for key, got in (("attention.head_count_kv", [0 if ly["rec"] else 1 for ly in layers]),
                     ("feed_forward_length", [ly["ff"] for ly in layers]),
                     ("expert_feed_forward_length", [f if ly["moe"] else 0 for ly in layers])):
        v = g.kv(key)
        if isinstance(v, (list, tuple, np.ndarray)) and [int(x) for x in v][:n_layer] != got:
            return f"its {key} setting does not match its tensors"
    return ""


def can_run(path: str | Path) -> tuple[bool, str]:
    """Whether this engine can open the file, and if not, why."""
    try:
        g = GGUFFile(path)
    except Exception as e:
        return False, f"could not read the file: {e}"
    try:
        why = why_not(g)
        if why:
            return False, why
        if corelib.load() is None:
            return False, corelib.error()
        return True, ""
    finally:
        g.close()


def _rope_tables(g: GGUFFile, c, n_ctx: int, n_rot: int = 0,
                 plain_length: bool = False, base: float = 0.0,
                 first_factors: bool = False):
    """cos/sin of every position's rotation, [n_ctx, head_dim/2] each.

    Plain RoPE unless the file asks for YaRN (gpt-oss does): then the slow
    frequencies are stretched by the scaling factor, the fast ones are left
    alone, a ramp joins the two, and everything is scaled up slightly.
    """
    hd = n_rot or c.head_dim          # Qwen3-Next rotates only part of a head
    idx = np.arange(0, hd, 2, dtype=np.float64)
    if base:                          # a windowed layer's own table: nothing stretched
        ang = np.arange(n_ctx, dtype=np.float64)[:, None] * (base ** (-idx / hd))[None, :]
        return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    inv = c.rope_base ** (-idx / hd)
    if g.has("rope_freqs.weight"):    # Llama 3: each frequency divided by a factor
        t = g.info("rope_freqs.weight")
        ff = np.asarray(dequantize(g.raw("rope_freqs.weight"), t.ggml_type,
                                   t.shape), dtype=np.float64).reshape(-1)
        if first_factors:             # Step: written for a whole head, half is used
            ff = ff[:inv.size]
        if ff.size == inv.size:
            inv = inv / ff
    scale = 1.0
    # Phi: one list of divisors for windows up to the trained length and
    # another beyond it, and every rotation stretched by a fixed amount
    which = "rope_factors_long.weight" if n_ctx > int(
        g.kv("rope.scaling.original_context_length", 0) or 0) else "rope_factors_short.weight"
    if g.has(which):
        t = g.info(which)
        ff = np.asarray(dequantize(g.raw(which), t.ggml_type, t.shape),
                        dtype=np.float64).reshape(-1)
        if ff.size == inv.size:
            inv = inv / ff
        scale = float(g.kv("rope.scaling.attn_factor", 1.0) or 1.0)
    factor = float(g.kv("rope.scaling.factor", 0.0) or 0.0)
    if str(g.kv("rope.scaling.type", "")) == "linear" and factor > 0.0:
        inv = inv / factor                # every position counted 1/factor as far
    if str(g.kv("rope.scaling.type", "")) == "yarn" and factor > 1.0:
        orig = float(g.kv("rope.scaling.original_context_length", 0)
                     or c.n_ctx_train)
        beta_fast = float(g.kv("rope.scaling.yarn_beta_fast", 32.0) or 32.0)
        beta_slow = float(g.kv("rope.scaling.yarn_beta_slow", 1.0) or 1.0)

        def corr(beta):
            return hd * math.log(orig / (beta * 2 * math.pi)) / (2 * math.log(c.rope_base))
        # The two ends of the ramp are rounded outward, as the reference
        # does. gpt-oss's own config says not to, but the reference's output
        # is what was checked, and unrounded ends made the model lose track
        # of a tool result 190 tokens back.
        low = max(0.0, math.floor(corr(beta_fast)))
        high = min(hd - 1.0, math.ceil(corr(beta_slow)))
        ramp = 1.0 - np.clip((idx / 2 - low) / max(0.001, high - low), 0.0, 1.0)
        inv = inv / factor * (1.0 - ramp) + inv * ramp
        # latent attention keeps the rotation at unit length and scales
        # the attention scores instead (see FastModel.attn_scale)
        scale = 1.0 + 0.1 * math.log(factor)
        # a file that names its own multiplier divides that part back out
        # (Mistral 3: to exactly 1)
        lm = float(g.kv("rope.scaling.yarn_log_multiplier", 0.0) or 0.0)
        if plain_length:
            scale = 1.0
        elif lm:
            scale /= 1.0 + 0.1 * lm * math.log(factor)
    ang = np.arange(n_ctx, dtype=np.float64)[:, None] * inv[None, :]
    return ((np.cos(ang) * scale).astype(np.float32),
            (np.sin(ang) * scale).astype(np.float32))


class _Mat:
    """A weight matrix, multiplied in whatever form it is stored."""

    def __init__(self, lib, g: GGUFFile, name: str):
        t = g.info(name)
        if len(t.shape) not in (2, 3):
            raise Unsupported(f"{name} is not a matrix: {t.shape}")
        self.name = name
        # a 3-D tensor is a stack of matrices, one per head: rows run on
        self.rows = int(np.prod(t.shape[:-1]))
        self.cols = int(t.shape[-1])
        self.type = t.ggml_type
        self.lib = lib
        self.dense: Optional[np.ndarray] = None
        self.resident = 0
        self.elems = 32 if t.ggml_type in corelib.BLOCK32_TYPES else 256
        # 16-bit floats are multiplied as the file stores them: expanding a
        # full-precision model's matrices to float32 would double them in RAM
        self.half = (HALF_TYPES.get(t.ggml_type, 0)
                     if os.environ.get("REVO_HALF", "1") != "0" else 0)
        if self.half:
            self.raw = g.raw(name)
            self.ptr = self.raw.ctypes.data
            self.row_bytes, self.elems = self.cols * 2, 32
        elif t.ggml_type in corelib.ALL_TYPES and self.cols % self.elems == 0:
            self.raw = g.raw(name)                 # view on the mapping
            self.ptr = self.raw.ctypes.data
            self.row_bytes = (self.cols // self.elems) * lib.rc_block_bytes(self.type)
        else:
            self.raw = None
            self.dense = np.ascontiguousarray(
                dequantize(g.raw(name), t.ggml_type, t.shape),
                dtype=np.float32).reshape(self.rows, self.cols)
            self.resident = self.dense.nbytes

    @property
    def ctype(self) -> int:
        """The type the core is told: -1 for plain float32."""
        return -1 if self.dense is not None else (self.half or self.type)

    def as_float(self) -> np.ndarray:
        """The whole matrix as float32 (a copy when it is stored in 16 bits)."""
        if self.dense is not None:
            return self.dense
        return self.rows_as_float(np.arange(self.rows))

    @property
    def cptr(self) -> int:
        return self.dense.ctypes.data if self.dense is not None else self.ptr

    def rows_part(self, start: int, n: int) -> "_Mat":
        """Rows start..start+n as a matrix of their own: Phi stores queries,
        keys and values (and gate and up) as one matrix, one after another."""
        import copy
        m = copy.copy(self)
        m.rows, m.resident = n, 0
        if self.dense is not None:
            m.dense = np.ascontiguousarray(self.dense[start:start + n])
        else:
            m.ptr = self.ptr + start * self.row_bytes
            if self.half:
                m.raw = self.raw.reshape(-1)[start * self.row_bytes:
                                             (start + n) * self.row_bytes]
        return m

    def mul(self, x: np.ndarray) -> np.ndarray:
        """x [B, cols] -> [B, rows]"""
        if self.dense is not None:
            return x @ self.dense.T
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = np.empty((x.shape[0], self.rows), dtype=np.float32)
        if self.elems == 32:
            for i in range(x.shape[0]):
                rc = self.lib.rc_gemv_any(self.ctype, self.ptr, self.rows,
                                          self.cols, x[i].ctypes.data, None,
                                          y[i].ctypes.data)
                if rc != 0:
                    raise RuntimeError(f"rc_gemv_any failed on {self.name}: {rc}")
            return y
        rc = self.lib.rc_gemm(self.type, self.ptr, self.rows, self.cols,
                              x.ctypes.data, x.shape[0], y.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"rc_gemm failed on {self.name}: {rc}")
        return y

    def rows_as_float(self, ids: np.ndarray) -> np.ndarray:
        """Selected rows expanded to float32 (the embedding lookup)."""
        if self.dense is not None:
            return self.dense[ids].astype(np.float32)
        if self.half:
            h = np.frombuffer(self.raw, dtype=np.uint16,
                              count=self.rows * self.cols).reshape(self.rows, self.cols)[ids]
            if self.half == -3:
                return h.view(np.float16).astype(np.float32)
            return (h.astype(np.uint32) << 16).view(np.float32)
        out = np.empty((len(ids), self.cols), dtype=np.float32)
        nb = self.cols // self.elems
        for i, tid in enumerate(ids):
            self.lib.rc_dequant(self.type, self.ptr + int(tid) * self.row_bytes,
                                nb, out[i].ctypes.data)
        return out


class _Rows:
    """Single rows of a table far too big to load. Qwen4's n-gram embedding
    table has 160 million rows and a token uses 16 of them, so they are read
    where they lie: from the mapping, or from the drive when the file is not
    mapped."""

    def __init__(self, lib, g: GGUFFile, name: str, file_id):
        t = g.info(name)
        self.lib = lib
        self.type = t.ggml_type
        self.n_rows, self.cols = int(t.shape[0]), int(t.shape[-1])
        self.row_bytes = t.nbytes // self.n_rows
        elems = 32 if self.type in corelib.BLOCK32_TYPES else 256
        self.blocks = self.cols // elems if (
            self.type in corelib.ALL_TYPES and self.cols % elems == 0) else 0
        self.fid = self.raw = None
        if g.on_drive(name):
            path, self.off = g.where(name)
            self.fid = file_id(path)
            self.buf = np.empty(self.row_bytes, dtype=np.uint8)
        else:
            self.raw = g.raw(name)                # a view; nothing is read yet

    def get(self, rows) -> np.ndarray:
        out = np.empty((len(rows), self.cols), dtype=np.float32)
        for i, r in enumerate(rows):
            if not 0 <= r < self.n_rows:
                raise ValueError(f"row {r} is outside the n-gram table")
            if self.raw is not None:
                b = self.raw[r * self.row_bytes:(r + 1) * self.row_bytes]
            else:
                b = self.buf
                if self.lib.rc_xc_load(self.fid, self.off + r * self.row_bytes,
                                       b.ctypes.data, self.row_bytes) != 0:
                    raise OSError("could not read the n-gram table")
            if self.blocks:
                b = np.ascontiguousarray(b)
                self.lib.rc_dequant(self.type, b.ctypes.data, self.blocks,
                                    out[i].ctypes.data)
            else:
                out[i] = np.asarray(dequantize(b, self.type, (1, self.cols)),
                                    dtype=np.float32).reshape(-1)
        return out


class _Experts:
    def __init__(self, lib, g: GGUFFile, prefix: str, n_embd: int, latent: int = 0):
        self.lib = lib
        self.router = np.ascontiguousarray(
            dequantize(g.raw(prefix + "ffn_gate_inp.weight"),
                       g.info(prefix + "ffn_gate_inp.weight").ggml_type,
                       g.info(prefix + "ffn_gate_inp.weight").shape),
            dtype=np.float32)                       # [n_expert, n_embd]
        self.t, self.p, self.keep = [], [], []
        self.dense = False
        self.where: list[tuple] = []       # (file, offset, bytes per expert)
        shapes = []
        # Mistral 4 keeps each expert's gate rows and up rows in one matrix
        self.fused = g.has(prefix + "ffn_gate_up_exps.weight")
        # NemoChonk's experts have no gate and work at `latent` width
        for part in (("gate_up", "gate_up", "down") if self.fused
                     else ("up", "down") if latent else ("gate", "up", "down")):
            name = f"{prefix}ffn_{part}_exps.weight"
            t = g.info(name)
            if t.ggml_type in FLOAT_TYPES:
                # an unquantised file: expanded to float32 and used as it is
                raw = np.ascontiguousarray(
                    dequantize(g.raw(name), t.ggml_type, t.shape), dtype=np.float32)
                self.dense = True
                self.t.append(-1)
            elif t.ggml_type not in corelib.ALL_TYPES:
                raise Unsupported(f"{name}: no kernel for type {t.ggml_type}")
            elif g.on_drive(name):
                raw = None                 # read from the drive into the cache
                self.t.append(t.ggml_type)
            else:
                raw = g.raw(name)
                self.t.append(t.ggml_type)
            self.p.append(raw.ctypes.data if raw is not None else 0)
            self.keep.append(raw)
            shapes.append(tuple(int(s) for s in t.shape))
            path_, off_ = g.where(name)
            self.where.append((path_, off_, t.nbytes // int(t.shape[0])))
        if latent:
            # the up stack stands where the gate would be, with nothing of
            # its own to fetch from the drive
            self.t.insert(0, self.t[0])
            self.p.insert(0, self.p[0])
            self.keep.insert(0, None)
            shapes.insert(0, shapes[0])
            self.where.insert(0, (self.where[0][0], self.where[0][1], 0))
            n_embd = latent
        if self.fused:
            n_e, two_ff, cols = shapes[0]
            row = cols * 4 if self.t[0] < 0 else (
                cols // (32 if self.t[0] in corelib.BLOCK32_TYPES else 256)
                * lib.rc_block_bytes(self.t[0]))
            self.p[1] = self.p[0] + (two_ff // 2) * row      # up: half-way into each expert
            shapes[0] = shapes[1] = (n_e, two_ff // 2, cols)
        self.n_expert, self.n_ff, cols = shapes[0]
        if cols != n_embd or shapes[1] != shapes[0] or \
                shapes[2] != (self.n_expert, n_embd, self.n_ff):
            raise Unsupported(f"unexpected expert shapes {shapes}")
        self.block32 = any(t in corelib.BLOCK32_TYPES for t in self.t)

        def f32(name):
            if not g.has(name):
                return None
            t = g.info(name)
            return np.ascontiguousarray(
                dequantize(g.raw(name), t.ggml_type, t.shape), dtype=np.float32)
        self.b_router = f32(prefix + "ffn_gate_inp.bias")
        self.probs_b = f32(prefix + "exp_probs_b.bias")
        self.bias = [f32(f"{prefix}ffn_{part}_exps.bias")
                     for part in ("gate", "up", "down")]


def _read_in(parts, stop, advise=None, step: int = 64 << 20) -> int:
    """Ask the system to bring every mapped file of a model into memory,
    a piece at a time so that closing the model is never kept waiting.
    Returns how many pieces were asked for. `advise(file, mapping, offset,
    length)` is for the tests."""
    import mmap as _mmap

    def ask(f, mm, off, n):
        if hasattr(os, "posix_fadvise"):          # Linux: does not hold Python up
            os.posix_fadvise(f.fileno(), off, n, os.POSIX_FADV_WILLNEED)
        else:                                     # macOS
            mm.madvise(_mmap.MADV_WILLNEED, off, n)

    advise = advise or ask
    asked = 0
    try:
        for f, mm in parts:
            size = len(mm)
            for off in range(0, size, step):
                if stop.is_set():
                    return asked
                advise(f, mm, off, min(step, size - off))
                asked += 1
    except Exception:
        pass                # closed under us, or the system has no such call
    return asked


def load_model(path, **kw):
    """Open a model with the class that runs its architecture."""
    g = GGUFFile(path)
    try:
        arch = g.arch
    finally:
        g.close()
    if arch == "deepseek41":
        from .ds41 import Ds41Model
        return Ds41Model(path, **kw)
    return FastModel(path, **kw)


class FastModel:
    """A loaded model with a 16-bit KV cache, driven by the compiled core."""

    compiled = True

    def __init__(self, path: str | Path, *, n_ctx: int = 4096,
                 on_progress=None, n_threads: int = 0, moe_norm: bool = True,
                 experts_used: int = 0, min_expert_weight: float = 0.0,
                 ram_cap_gb: float = 0.0, device: str = ""):
        lib = corelib.load()
        if lib is None:
            raise Unsupported(corelib.error())
        self.lib = lib
        self.file = GGUFFile(path)
        g = self.file
        if g.arch not in SUPPORTED_ARCH:
            raise Unsupported(f"architecture {g.arch!r} is not implemented")
        if g.arch == "deepseek41":
            raise Unsupported("DeepSeek V4.1 is opened with fast.load_model")
        self.cfg = c = ModelConfig(g)
        if not getattr(c, "mla", False) and (c.head_dim % 32 or c.head_dim > 256):
            raise Unsupported(f"head_dim {c.head_dim} has no attention kernel")
        self.tok = Tokenizer.from_gguf(g)
        if not c.n_vocab:
            c.n_vocab = self.tok.n_vocab
        self.n_ctx = min(int(n_ctx), max(512, c.n_ctx_train))
        self.mla = bool(getattr(c, "mla", False))
        if self.mla:
            if g.kv("rope.scaling.type") not in _MLA_ROPE:
                raise Unsupported("this file stretches its position encoding in a "
                                  "way latent attention here does not implement")
            # GLM-5 lets a token look at only the 2,048 earlier tokens its
            # "indexer" picks. That part is not built; within 2,048 tokens it
            # would pick every one, so the context stops there and the
            # result is the same.
            top_k = int(g.kv("attention.indexer.top_k", 0) or 0)
            if top_k:
                self.n_ctx = min(self.n_ctx, top_k)
        # Qwen4: several residual streams. Its attention layers look at the
        # 2,048 earlier tokens an "indexer" picks; that part is not built,
        # and within 2,048 tokens it picks every one, so the context stops
        # there and the result is the same.
        self._batch_ok = None
        self.q4 = g.arch == "qwen4exp"
        self.hc = int(g.kv("hyper_connection.count", 0) or 0) if self.q4 else 0
        self.hc_rank = int(g.kv("hyper_connection.low_rank", 0) or 0) if self.q4 else 0
        if self.q4:
            top_k = int(g.kv("attention.indexer.top_k", 0) or 0)
            if top_k:
                self.n_ctx = min(self.n_ctx, top_k)
        # NemoChonk (Mistral 5 Nano): streams, delta-net layers that write
        # three times a token, attention with one key head and no positions,
        # experts on a narrow copy of the state. Its attention layers too
        # have an "indexer" that picks which 2,048 earlier tokens to look
        # at; it is not built, and the context stops where it would begin.
        self.nemo = g.arch == "nemochonk"
        self.lat = self.streams = self.dv = 0
        if self.nemo:
            why = _nemo_why_not(g)
            if why:
                raise Unsupported(why)
            self.streams = int(g.kv("hyper_connection.count"))
            self.lat = int(g.kv("moe_latent_size", 0) or 0)
            top_k = int(g.kv("attention.indexer.top_k", 0) or 0)
            if top_k and any(".indexer." in n for n in g.tensors):
                self.n_ctx = min(self.n_ctx, top_k)
        # Llama 4 keeps attention inside blocks of this many tokens on most
        # layers; within one block that changes nothing, so the window
        # stops there
        self.llama4 = g.arch == "llama4"
        if self.llama4:
            self.n_ctx = min(self.n_ctx, int(g.kv("attention.chunk_size", 8192) or 8192))
        # the first few layers of some models (GLM-5) are plain, the rest
        # are mixtures of experts
        moe_at = [g.has(f"blk.{L}.ffn_gate_inp.weight") for L in range(c.n_layer)]
        self.is_moe = any(moe_at)
        self.n_expert = int(g.kv("expert_count", 0) or 0)
        self.n_used = int(g.kv("expert_used_count", 0) or 0)
        if experts_used and self.is_moe:
            self.n_used = max(1, min(int(experts_used), self.n_used))
        self.moe_norm = moe_norm
        self.min_w = float(min_expert_weight)
        self.experts_run = 0          # experts actually run, summed over tokens
        self.tokens_run = 0

        if n_threads <= 0:
            n_threads = os.cpu_count() or 4
        lib.rc_set_threads(int(n_threads))
        self._experts_on_drive(float(ram_cap_gb or 0.0))
        self.blas_threads = int(n_threads)

        self.resident_bytes = 0
        self._norm: dict[str, np.ndarray] = {}
        self._bias: dict[str, np.ndarray] = {}
        self._rec_layers: list[bool] = []
        self._mat: dict[str, _Mat] = {}
        self._joined: list[_Mat] = []          # kept alive: others point into them
        self._exp: list[Optional[_Experts]] = []
        total = c.n_layer
        for L in range(c.n_layer):
            p = f"blk.{L}."
            for nm, key in (("attn_norm", "attn_norm"), ("ffn_norm", "ffn_norm"),
                            ("attn_q_a_norm", "attn_q_a_norm"),
                            ("attn_kv_a_norm", "attn_kv_a_norm"),
                            ("post_attention_norm",
                             "post_attn" if g.arch in _POST_NORM else "ffn_norm"),
                            ("post_ffw_norm", "post_ffn"),
                            ("attn_q_norm", "attn_q_norm"),
                            ("attn_k_norm", "attn_k_norm"),
                            ("attn_sinks", "attn_sinks")):
                if g.has(p + nm + ".weight"):
                    t = g.info(p + nm + ".weight")
                    self._norm[p + key] = np.ascontiguousarray(
                        dequantize(g.raw(p + nm + ".weight"), t.ggml_type,
                                   t.shape), dtype=np.float32)
            for nm in ("attn_q", "attn_k", "attn_v", "attn_output"):
                if g.has(p + nm + ".bias"):
                    t = g.info(p + nm + ".bias")
                    self._bias[p + nm] = np.ascontiguousarray(
                        dequantize(g.raw(p + nm + ".bias"), t.ggml_type,
                                   t.shape), dtype=np.float32)
            if self.nemo:
                self._load_nemo_layer(L, p, moe_at[L])
                if on_progress:
                    on_progress(L + 1, total)
                continue
            joined = g.arch == "phi3"
            merged = g.has(p + "attn_qkv_gate.weight")     # Qwen4: [q k v | gate] in one
            recurrent = (g.has(p + "attn_qkv.weight") or merged) and not joined
            self._rec_layers.append(recurrent)
            split_ba = g.has(p + "ssm_beta.weight")
            parts = (list(_REC_MATS35 if split_ba else _REC_MATS) if recurrent
                     else list(_MLA_MATS) if self.mla
                     else ["attn_q", "attn_k", "attn_v", "attn_output"])
            if g.arch in ("muse-glimmer", "step35"):
                parts.append("attn_gate")          # gates what attention puts out
            if not moe_at[L]:
                parts += ["ffn_gate", "ffn_up", "ffn_down"]
            if g.has(p + "ffn_gate_shexp.weight"):
                parts += list(_SHEXP_MATS)
            if merged:
                nk_ = int(g.kv("ssm.group_count", 0) or 0)
                nv_ = int(g.kv("ssm.time_step_rank", 0) or 0)
                ds_ = int(g.kv("ssm.state_size", 0) or 0)
                qg = _Mat(lib, g, p + "attn_qkv_gate.weight")
                ba = _Mat(lib, g, p + "ssm_beta_alpha.weight")
                if qg.rows != (2 * nk_ + 2 * nv_) * ds_ or ba.rows != 2 * nv_:
                    raise Unsupported(f"{p}attn_qkv_gate has an unexpected shape")
                self._joined += [qg, ba]
                self._mat[p + "attn_qkv"] = qg.rows_part(0, (2 * nk_ + nv_) * ds_)
                self._mat[p + "attn_gate"] = qg.rows_part((2 * nk_ + nv_) * ds_, nv_ * ds_)
                self._mat[p + "ssm_beta"] = ba.rows_part(0, nv_)
                self._mat[p + "ssm_alpha"] = ba.rows_part(nv_, nv_)
                parts = [x for x in parts if x not in _REC_MATS35 and x not in _REC_MATS]
                parts.append("ssm_out")
            if self.hc:
                parts += list(_HC_MATS)
                if g.has(p + "ple_key.weight"):
                    parts += ["ple_key", "ple_value"]
            if joined:
                parts = ["attn_output", "ffn_down"]
                qkv = _Mat(lib, g, p + "attn_qkv.weight")
                a, kv = c.n_head * c.head_dim, c.n_head_kv * c.head_dim
                self._joined.append(qkv)
                self._mat[p + "attn_q"] = qkv.rows_part(0, a)
                self._mat[p + "attn_k"] = qkv.rows_part(a, kv)
                self._mat[p + "attn_v"] = qkv.rows_part(a + kv, kv)
                gu = _Mat(lib, g, p + "ffn_up.weight")
                self._joined.append(gu)
                self._mat[p + "ffn_gate"] = gu.rows_part(0, gu.rows // 2)
                self._mat[p + "ffn_up"] = gu.rows_part(gu.rows // 2, gu.rows // 2)
            for nm in parts:
                self._mat[p + nm] = _Mat(lib, g, p + nm + ".weight")
            for nm in ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a",
                       "ssm_norm.weight", "ffn_gate_inp_shexp.weight",
                       "hc_attn_norm.weight", "hc_ffn_norm.weight",
                       "ple_norm_key.weight", "ple_norm_query.weight",
                       "ple_norm_conv.weight", "ple_conv1d.weight"):
                if g.has(p + nm):
                    t = g.info(p + nm)
                    self._norm[p + nm] = np.ascontiguousarray(
                        dequantize(g.raw(p + nm), t.ggml_type, t.shape),
                        dtype=np.float32)
            self._exp.append(_Experts(lib, g, p, c.hidden) if moe_at[L] else None)
            if on_progress:
                on_progress(L + 1, total)
        if self.hc:
            # no norm before the vocabulary: the streams are mixed one last time
            t = g.info("output_hc_norm.weight")
            self._norm["output_hc_norm"] = np.ascontiguousarray(
                dequantize(g.raw("output_hc_norm.weight"), t.ggml_type, t.shape),
                dtype=np.float32)
            for nm in ("output_hc_down", "output_hc_up"):
                self._mat[nm] = _Mat(lib, g, nm + ".weight")
            self._norm["output_norm"] = None
        else:
            t = g.info("output_norm.weight")
            self._norm["output_norm"] = np.array(
                dequantize(g.raw("output_norm.weight"), t.ggml_type, t.shape),
                dtype=np.float32)
        if self.nemo:
            t = g.info("hc_head_read.weight")
            self._norm["hc_head_read"] = np.ascontiguousarray(
                dequantize(g.raw("hc_head_read.weight"), t.ggml_type, t.shape),
                dtype=np.float32).reshape(-1)
        # Qwen4's n-gram embeddings: the current token hashed with the one
        # before it, and with the two before it, picks rows of a huge table
        self.ple = None
        if self.q4 and g.kv("ple.layers"):
            n = int(g.kv("ple.ngram_size"))
            per = int(g.kv("ple.heads_per_ngram"))
            heads = (n - 1) * per
            self.ple = {
                "n": n, "per": per, "heads": heads,
                "k": int(g.kv("ple.conv_kernel")),
                "eos": int(g.kv("ple.eos_token_id")),
                "mult": [int(x) for x in g.kv("ple.layer_multipliers")][:n],
                "off": [int(x) for x in g.kv("ple.head_offsets")][:heads],
                "voc": [int(x) for x in g.kv("ple.head_vocab_sizes")][:heads],
                "layer": int(list(g.kv("ple.layers"))[0]),
            }
            if not 2 <= n <= 8 or heads > 64 or self.ple["k"] < 1 or \
                    len(self.ple["mult"]) < n or len(self.ple["off"]) < heads or \
                    len(self.ple["voc"]) < heads or min(self.ple["voc"]) < 1:
                raise Unsupported("the n-gram embedding settings are not usable")
            self.ple_rows = _Rows(lib, g, _PLE_TABLE, self._xc_file)
            if max(o + v for o, v in zip(self.ple["off"], self.ple["voc"])) > self.ple_rows.n_rows:
                raise Unsupported("the n-gram table is smaller than its settings say")
            self._ple_emb = np.zeros(heads * self.ple_rows.cols, dtype=np.float32)
            self._ple_prev: list[int] = []
        self.embd = _Mat(lib, g, "token_embd.weight")
        self.tied_output = not g.has("output.weight")
        self.out = self.embd if self.tied_output else _Mat(lib, g, "output.weight")
        self.resident_bytes = (sum(m.resident for m in self._mat.values())
                               + self.embd.resident
                               + (0 if self.tied_output else self.out.resident)
                               + sum(e.router.nbytes for e in self._exp if e))
        self.mapped_bytes = g.total_bytes if hasattr(g, "total_bytes") else 0

        self.gpt_oss = g.arch == "gpt-oss"
        self.rope_pairs = g.arch in ("llama", "granite", "mistral3", "llama4",
                                     "muse-glimmer") or self.mla
        self.gemma = g.arch == "gemma3"
        # Muse Glimmer (Meta): Gemma's shape (norms after each half, windowed
        # layers, capped scores) with SiLU, a gate on attention's output, the
        # embedding normed instead of scaled, and its own list of which
        # layers are windowed
        self.glimmer = g.arch == "muse-glimmer"
        # Step 3.5 / 3.7 Flash (StepFun): every fourth layer sees everything
        # with fewer heads and rotates half of each; the rest see a window
        # and rotate all of it, by a base of their own. A gate per head.
        self.step = g.arch == "step35"
        self.softcap = float(g.kv("final_logit_softcapping", 0) or 0) if self.glimmer else 0.0
        self.swa_pattern = [bool(x) for x in (g.kv("attention.sliding_window_pattern", []) or [])] \
            if self.glimmer or self.step else []
        if self.glimmer and float(g.kv("rope.freq_base_swa", 0) or 0) not in (0.0, float(c.rope_base)):
            raise Unsupported("this file gives its windowed layers a rotation base of their own")
        # Granite scales four things: the embeddings, each residual branch,
        # the attention scores and the final logits
        self.granite = g.arch == "granite"
        self.embd_scale = float(g.kv("embedding_scale", 0) or 0) if self.granite else 0.0
        self.logit_scale = float(g.kv("logit_scale", 0) or 0) if self.granite else 0.0
        if self.glimmer and float(g.kv("logit_scale", 0) or 0):
            self.logit_scale = 1.0 / float(g.kv("logit_scale"))     # it multiplies; Granite divides
        self.resid_scale = float(g.kv("residual_scale", 0) or 0) if self.granite else 0.0
        self.attn_scale = float(g.kv("attention.scale", 0) or 0) if self.granite else 0.0
        self.window = int(g.kv("attention.sliding_window", 0) or 0)
        if self.gemma:
            # embeddings scaled up; five windowed layers, then one that sees
            # everything; the 27B divides scores by its own number
            self.embd_scale = float(np.float32(math.sqrt(c.hidden)))
            if c.n_layer == 62:
                self.attn_scale = 1.0 / math.sqrt(c.hidden / c.n_head)
        # Mistral 3 sharpens attention as positions pass multiples of the
        # length it was trained on
        self.temp_beta = float(g.kv("attention.temperature_scale", 0) or 0)
        self.temp_floor = int(g.kv("rope.scaling.original_context_length", 0) or 0)
        if self.llama4:
            # every fourth layer has no positions at all and instead sharpens
            # with distance; the others norm queries and keys (the
            # 128-expert model does not)
            self.temp_len = int(g.kv("attention.temperature_length", 8192) or 8192)
            self._q_mul = 0.0
            if self.n_expert != 128:
                ones = np.ones(c.head_dim, dtype=np.float32)
                for L in range(c.n_layer):
                    if not self._no_rope(L):
                        self._norm[f"blk.{L}.attn_q_norm"] = ones
                        self._norm[f"blk.{L}.attn_k_norm"] = ones
        # Formats in blocks of 32, or gpt-oss's extra parts, go through the
        # general token path; there is no batched prompt reader for them yet.
        self.rec = any(self._rec_layers)       # has layers that keep a state
        self.n_rot = int(g.kv("rope.dimension_count", 0) or 0) \
            if (self.rec or self.mla) else 0
        # GLM-4 rotates only the first part of each head
        part = int(g.kv("rope.dimension_count", 0) or 0)
        self.part_rot = (not self.n_rot) and 0 < part < c.head_dim and not self.step
        if self.part_rot:
            self.n_rot = part
        self.q_rank = int(g.kv("attention.q_lora_rank", 0) or 0)
        self.kv_rank = int(g.kv("attention.kv_lora_rank", 0) or 0)
        self.hk_mla = int(g.kv("attention.key_length_mla", 0) or 0)
        self.hv_mla = int(g.kv("attention.value_length_mla", 0) or 0)
        self.sigmoid_gate = int(g.kv("expert_gating_func", 0) or 0) == 2 or \
            (g.arch == "glm-dsa" and not g.kv("expert_gating_func"))
        self.w_scale = float(g.kv("expert_weights_scale", 0) or 0)
        if g.kv("expert_weights_norm") is not None:
            self.moe_norm = bool(g.kv("expert_weights_norm"))
        # DeepSeek V3 picks experts from the best few of several groups
        self.n_group = int(g.kv("expert_group_count", 0) or 0)
        self.topk_group = int(g.kv("expert_group_used_count", 0) or 0)
        if self.mla and str(g.kv("rope.scaling.type", "")) == "yarn":
            # a stretched position encoding comes with sharper attention:
            # every score is multiplied by (1 + m ln factor)^2
            f = float(g.kv("rope.scaling.factor", 1.0) or 1.0)
            lm = float(g.kv("rope.scaling.yarn_log_multiplier", 0.0) or 0.0)
            if f > 1.0 and lm:
                ms = 1.0 + lm * math.log(f)
                self.attn_scale = ms * ms / math.sqrt(self.hk_mla)
        self.nk = int(g.kv("ssm.group_count", 0) or 0)
        self.nv = int(g.kv("ssm.time_step_rank", 0) or 0)
        self.d_state = int(g.kv("ssm.state_size", 0) or 0)
        self.d_conv = int(g.kv("ssm.conv_kernel", 0) or 0)
        if self.nemo and self.nk:
            self.dv = int(g.kv("ssm.inner_size", 0) or 0) // self.nk
        self._snaps: dict[int, tuple] = {}
        # what the batched prompt reader in Python does not do
        special = (self.part_rot or self.sigmoid_gate or self.w_scale not in (0.0, 1.0)
                   or any(nm.endswith("ffn_gate_shexp") for nm in self._mat)
                   or any(e is not None and e.probs_b is not None for e in self._exp))
        self._any = (self.gpt_oss or self.rec or self.granite or self.mla or special
                     or self.nemo or self.gemma or self.glimmer or self.step
                     or bool(self.temp_beta) or self.llama4
                     or any(m.dense is not None for m in
                            list(self._mat.values()) + [self.out])
                     or any(e is not None and e.dense for e in self._exp)
                     or any(m.elems == 32 and m.dense is None
                            for m in list(self._mat.values()) + [self.out])
                     or any(e is not None and e.block32 for e in self._exp))
        self._plan_expert_cache(float(ram_cap_gb or 0.0))
        self._settle_in_ram()
        if self.xc_slots:
            self._any = True              # cached experts are asked for a token at a time
        self._make_tables()
        self.reset(alloc=True)
        self._c = self._build_c_model()
        if self._any and self._c is None:
            raise Unsupported("a weight matrix of this file is stored in a "
                              "format revo's engine has no kernel for")
        self._gpu = None
        self.gpu_note = ""
        self._start_gpu(device)
        self._drafter = None              # see revo.native.draft
        self._multi = None                # tokens decoded ahead, not yet taken
        self._alt: list[tuple] = []       # spare copies of the running state
        self._multi_ok = None             # can the core take several tokens in a pass
        self._hout = None
        self._head, self._head_k, self._head_recent = None, 0, []

    def _load_nemo_layer(self, L: int, p: str, moe: bool) -> None:
        """One NemoChonk layer's matrices and vectors (the norms before
        attention and the feed-forward are loaded with every family's)."""
        g, lib = self.file, self.lib
        rec = g.has(p + "ssm_conv1d.weight")
        self._rec_layers.append(rec)
        parts = ["attn_q", "attn_k", "attn_v", "attn_output"]
        if rec:
            parts += ["attn_gate", "ssm_alpha", "ssm_beta"]
        if moe:
            parts += ["ffn_latent_down", "ffn_latent_up", "ffn_up_shexp", "ffn_down_shexp"]
        elif g.has(p + "ffn_up.weight"):
            parts += ["ffn_up", "ffn_down"]
        for nm in parts:
            self._mat[p + nm] = _Mat(lib, g, p + nm + ".weight")
        for nm in _NEMO_VECS:
            if g.has(p + nm):
                t = g.info(p + nm)
                self._norm[p + nm] = np.ascontiguousarray(
                    dequantize(g.raw(p + nm), t.ggml_type, t.shape), dtype=np.float32)
        self._exp.append(_Experts(lib, g, p, self.cfg.hidden, latent=self.lat) if moe else None)

    def _start_gpu(self, device: str = "") -> None:
        """Run on the graphics processor when there is one worth using and
        this model is one it can run (see gpu.py); otherwise stay on the
        processor and remember why. device: auto, cpu or gpu; empty means
        REVO_DEVICE, else auto."""
        from . import gpu
        self.device_wanted = want = (device or gpu.wanted()).lower()
        if want == "cpu":
            return
        try:
            self._gpu = gpu.GpuDecoder(self, want)
        except gpu.GpuUnavailable as e:
            self.gpu_note = str(e)
        except Exception as e:           # a driver's own failure: the processor still works
            self.gpu_note = f"the GPU could not be set up ({type(e).__name__}: {e})"

    @property
    def on_gpu(self) -> bool:
        return getattr(self, "_gpu", None) is not None

    # -- a fixed amount of memory for the experts -----------------------------
    def _experts_on_drive(self, cap_gb: float) -> None:
        """Decide, before anything is loaded, whether this model's experts
        are read from the drive into a fixed cache (see _plan_expert_cache).
        If so the file is not mapped at all: everything else is copied into
        memory now. REVO_EXPERT_CACHE=1 / 0 forces it on or off."""
        g = self.file
        self.xc_on = False
        force = os.environ.get("REVO_EXPERT_CACHE", "")
        names = {n for n in g.tensors if _EXPERT_TENSOR.search(n)}
        if not names or cap_gb <= 0 or force == "0":
            return
        if any(_EXPERT_EXTRA.search(n) for n in g.tensors) or \
                any(g.info(n).ggml_type in FLOAT_TYPES or
                    g.info(n).ggml_type not in corelib.ALL_TYPES for n in names):
            return                        # biases, unquantised or joined stacks: not cached
        # never in memory whatever happens: Qwen4's n-gram table (a token
        # reads 16 of its 160 million rows) and the parts this engine does
        # not use from this file (a draft head inside it, the indexer)
        n_layer = self.cfg.n_layer
        self._idle = {n for n in g.tensors if n == _PLE_TABLE or ".nextn." in n
                      or ".indexer." in n
                      or (n.startswith("blk.") and int(n.split(".")[1]) >= n_layer)}
        idle_bytes = sum(g.info(n).nbytes for n in self._idle)
        if g.total_bytes() - idle_bytes <= cap_gb * (1 << 30) and force != "1":
            return                        # it all fits: nothing to limit
        self.xc_on = True
        names |= self._idle

        def read(path, off, arr):
            if self.lib.rc_xc_load(self._xc_file(path), int(off),
                                   arr.ctypes.data, arr.nbytes) != 0:
                raise OSError(f"could not read {path}")
        self.xc_unmapped = g.to_ram(names, read)

    def _settle_in_ram(self) -> None:
        """Linux and macOS, a mapped model that fits in free memory: ask for
        the whole file once, in the background, and stop asking for each
        token's experts.

        A mapped file comes in a few pages at a time as it is touched, so
        the first replies wait on the drive; one request for all of it is a
        single sequential read. And once it is in memory the per-token
        request finds nothing to do yet still costs a walk over every page
        it names, 24 ranges a layer. REVO_PREFETCH=1 / 0 forces the
        per-token request on or off. Windows keeps it: its request is how a
        cold file gets read in large pieces there."""
        self.in_ram = False
        self._read_in_stop = self._read_in_thread = None
        force = os.environ.get("REVO_PREFETCH", "")
        if self.xc_on or os.name != "posix":
            if force in ("0", "1"):
                self.lib.rc_set_prefetch(int(force))
            return
        try:
            import psutil
            free = psutil.virtual_memory().available
            size = sum(os.path.getsize(p) for p in self.file.paths)
        except Exception:
            return
        self.in_ram = size + (1 << 30) <= free
        self.lib.rc_set_prefetch(int(force) if force in ("0", "1")
                                 else 0 if self.in_ram else 1)
        if not self.in_ram:
            return
        import threading
        parts = [(f, mm) for f, mm, _ in self.file._parts if mm is not None]
        stop = self._read_in_stop = threading.Event()
        self._read_in_thread = threading.Thread(
            target=_read_in, args=(parts, stop), daemon=True)
        self._read_in_thread.start()

    def _plan_expert_cache(self, cap_gb: float) -> None:
        """Decide whether the experts are read into a fixed number of slots
        instead of being left to the operating system, and how many slots.

        With a RAM limit and a file bigger than it, the parts every token
        uses (attention, embeddings, the shared expert) are held in memory;
        what is left of the limit is divided into expert-sized slots, the
        same number for every layer. Whether this happens at all is decided
        by _experts_on_drive, before the model is loaded."""
        self.xc_slots, self.xc_gb, self.xc_note = 0, 0.0, ""
        self._xc_pool = 0
        self._xc: list = []
        exps = [e for e in self._exp if e is not None]
        if not exps or not self.xc_on:
            return
        expert_bytes = sum(w[2] * e.n_expert for e in exps for w in e.where)
        total = self.file.total_bytes() - sum(
            self.file.info(n).nbytes for n in getattr(self, "_idle", ())
            if not _EXPERT_TENSOR.search(n))
        per_slot = sum(w[2] for e in exps for w in e.where)   # one slot in every layer
        always = total - expert_bytes                          # in memory, used every token
        room = cap_gb * (1 << 30) - always - (1 << 30)         # 1 GB for everything else
        least = min(max(self.n_used, 1) * 2, min(e.n_expert for e in exps))
        slots = int(room // per_slot) if room > 0 else 0
        if slots < least:
            self.xc_note = (
                f"a {cap_gb:g} GB limit is below what this model needs at the "
                f"least ({(always + least * per_slot) / (1 << 30) + 1:.0f} GB: "
                f"{always / (1 << 30):.0f} GB that every token uses plus "
                f"{least} experts a layer); using that")
            slots = least
        self.xc_slots = min(slots, max(e.n_expert for e in exps))
        # layers whose experts are all one size can share their slots
        same = len({(e.n_expert,) + tuple(w[2] for w in e.where) for e in exps}) == 1
        self._xc_pool = len(exps) if same and len(exps) > 1 and \
            self.xc_slots < exps[0].n_expert and \
            os.environ.get("REVO_XC_POOL", "1") != "0" else 0
        self.xc_gb = self.xc_slots * per_slot / (1 << 30)

    def hot_experts(self) -> list[list[int]]:
        """The experts each layer has in memory, most recently used first.
        Saved when a model is closed and given to warm() when it is next
        opened, so the first reply does not start by fetching them one at a
        time."""
        out = []
        cap = max(self.xc_slots * max(self._xc_pool, 1), 1)
        buf = (ctypes.c_int32 * cap)()
        for x in self._xc:
            n = self.lib.rc_xc_held(x, buf, cap)
            out.append([int(buf[i]) for i in range(n)])
        return out

    def warm(self, hot: list[list[int]]) -> None:
        """Read those experts into empty slots, in the background. Nothing
        already held is given up for them, and decoding can go on meanwhile."""
        if not self._xc or not isinstance(hot, list) or len(hot) != len(self._xc):
            return
        import threading
        import time
        hot = [[int(e) for e in h] for h in hot]
        stop = self._warm_stop = threading.Event()
        xcs = list(self._xc)

        def feed():
            pending = ctypes.c_int32(0)
            step = 8
            for r in range(0, max((len(h) for h in hot), default=0), step):
                started = wanted = 0
                for x, h in zip(xcs, hot):
                    part = h[r:r + step]
                    if not part or stop.is_set():
                        continue
                    wanted += len(part)
                    arr = (ctypes.c_int32 * len(part))(*part)
                    started += self.lib.rc_xc_warm(x, arr, len(part), ctypes.byref(pending))
                while pending.value > 256 and not stop.is_set():
                    time.sleep(0.002)
                    self.lib.rc_xc_warm(xcs[0], None, 0, ctypes.byref(pending))
                if stop.is_set() or (wanted and not started and pending.value == 0):
                    return                # closed, or no empty slot is left

        self._warm_thread = threading.Thread(target=feed, daemon=True)
        self._warm_thread.start()

    def expert_io_stats(self) -> dict:
        """What reading experts from the drive has cost so far."""
        sec, by = ctypes.c_double(0), ctypes.c_int64(0)
        self.lib.rc_xc_io(ctypes.byref(sec), ctypes.byref(by), 0)
        a, u = ctypes.c_uint64(0), ctypes.c_uint64(0)
        ahead = used = 0
        for x in self._xc:
            self.lib.rc_xc_ahead(x, ctypes.byref(a), ctypes.byref(u))
            ahead += a.value
            used += u.value
        hits, misses = self.expert_cache_stats()
        return {"wait_seconds": sec.value, "waited_bytes": by.value,
                "read_ahead": ahead, "read_ahead_used": used,
                "hits": hits, "misses": misses}

    def expert_cache_stats(self) -> tuple[int, int]:
        """(experts found in memory, experts read from disk) so far."""
        h, m = ctypes.c_uint64(0), ctypes.c_uint64(0)
        hits = misses = 0
        for x in self._xc:
            self.lib.rc_xc_stats(x, ctypes.byref(h), ctypes.byref(m))
            hits += h.value
            misses += m.value
        return hits, misses

    # -- state -------------------------------------------------------------
    def reset(self, alloc: bool = False) -> None:
        c = self.cfg
        if not alloc:
            self._multi = None
            if self._drafter is not None:
                self._drafter.reset()
        if alloc:
            shape = (c.n_layer, self.n_ctx, c.n_head_kv, c.head_dim)
            # zeros are not touched until written, so the cache costs RAM only
            # for the tokens actually in it
            self.kq = np.zeros(shape, dtype=np.int16)
            self.vq = np.zeros(shape, dtype=np.int16)
            self.ks = np.zeros(shape[:3], dtype=np.float32)
            self.vs = np.zeros(shape[:3], dtype=np.float32)
            if self.mla:
                # one compressed key per token and layer, shared by all heads
                self.mk = np.zeros((c.n_layer, self.n_ctx,
                                    self.kv_rank + self.n_rot), np.float32)
            if self.ple is not None:
                self.ple_hist = np.zeros(((self.ple["k"] - 1) * self.ple["n"],
                                          self.hc * c.hidden), np.float32)
            if self.rec:
                n_rec = sum(self._rec_layers)
                cd = 2 * self.nk * self.d_state + self.nv * self.d_state
                head = (self.nv, self.d_state, self.d_state)
                if self.nemo:             # q | k three times | v three times; values narrower
                    cd = self.nk * (self.d_state + _NEMO_REP * (self.d_state + self.dv))
                    head = (self.nk, self.dv, self.d_state)
                self.rconv = np.zeros((n_rec, cd, self.d_conv - 1), np.float32)
                self.rS = np.zeros((n_rec,) + head, np.float32)
        if self.rec:
            self.rconv[:] = 0.0
            self.rS[:] = 0.0
            self._snaps = {}
        if self.ple is not None:
            self.ple_hist[:] = 0.0
            self._ple_prev = []
        if getattr(self, "_gpu", None) is not None:
            self._gpu.reset()
        self.pos = 0

    # -- the cache in a file instead of in memory ----------------------------
    _CACHE_PARTS = ("kq", "vq", "ks", "vs", "mk")

    def cache_bytes_per_token(self) -> int:
        c = self.cfg
        n = c.n_layer * c.n_head_kv * (c.head_dim * 2 * 2 + 4 * 2)
        if self.mla:
            n += c.n_layer * (self.kv_rank + self.n_rot) * 4
        return n

    def max_window(self) -> int:
        """The largest window this model can be given, whatever holds it."""
        n = max(512, self.cfg.n_ctx_train)
        if self.llama4:
            n = min(n, int(self.file.kv("attention.chunk_size", 8192) or 8192))
        if self.mla or self.q4 or self.nemo:
            top_k = int(self.file.kv("attention.indexer.top_k", 0) or 0)
            if top_k:
                n = min(n, top_k)
        return n

    def recache(self, n_ctx: int, folder=None) -> int:
        if self.on_gpu:
            raise Unsupported("the conversation cache cannot be moved or resized "
                              "while the model runs on the GPU (use --device cpu)")
        return self._recache(n_ctx, folder)

    def _recache(self, n_ctx: int, folder=None) -> int:
        """Move the conversation cache: into files under `folder` (the
        operating system keeps in memory only the parts in use and can drop
        the rest at any time), or back into memory when folder is None. The
        window becomes n_ctx tokens; what has been read so far is carried
        over. Returns the new window."""
        n_ctx = max(self.pos + 1, min(int(n_ctx), self.max_window()))
        old = {k: getattr(self, k) for k in self._CACHE_PARTS if hasattr(self, k)}
        old_dir = getattr(self, "_cache_dir", None)
        new = {}
        if folder is not None:
            folder = Path(folder)
            folder.mkdir(parents=True, exist_ok=True)
        for k, a in old.items():
            shape = (a.shape[0], n_ctx) + a.shape[2:]
            if folder is None:
                b = np.zeros(shape, dtype=a.dtype)
            else:
                b = np.lib.format.open_memmap(folder / f"{k}.npy", mode="w+",
                                              dtype=a.dtype, shape=shape)
            b[:, :self.pos] = a[:, :self.pos]
            new[k] = b
        for k, b in new.items():
            setattr(self, k, b)
        if n_ctx != self.n_ctx:
            self.n_ctx = n_ctx
            self._make_tables()
            if getattr(self, "_drafter", None) is not None:
                self._drafter.resize(n_ctx)
        self._repoint()
        self._cache_dir = folder
        a = b = None                         # the loop's last pair still maps the file
        del old, new
        self._drop_cache_files(old_dir if old_dir != folder else None)
        return self.n_ctx

    def flush_cache(self) -> None:
        """Hand what has been written to the window files to the system."""
        if self.cache_in_file:
            for k in self._CACHE_PARTS:
                a = getattr(self, k, None)
                if isinstance(a, np.memmap):
                    a.flush()

    def attach_cache(self, folder, pos: int) -> bool:
        """Take up window files an earlier run left in `folder`, with the
        first `pos` tokens of them valid. False (and nothing changed) when
        they do not belong to this model. A model that carries running state
        between tokens cannot be taken up this way: its state is not in the
        files."""
        folder = Path(folder)
        if self.rec or self.pos != 0:
            return False
        names = [k for k in self._CACHE_PARTS if hasattr(self, k)]
        new = {}
        try:
            for k in names:
                cur = getattr(self, k)
                b = np.load(folder / f"{k}.npy", mmap_mode="r+")
                if (b.dtype != cur.dtype or b.ndim != cur.ndim
                        or b.shape[0] != cur.shape[0] or b.shape[2:] != cur.shape[2:]):
                    raise ValueError("another model's files")
                new[k] = b
            n_ctx = {b.shape[1] for b in new.values()}
            if len(n_ctx) != 1:
                raise ValueError("files of different lengths")
            n_ctx = n_ctx.pop()
            if not (0 < pos <= n_ctx <= self.max_window()):
                raise ValueError("does not fit this model")
        except Exception:
            new.clear()
            return False
        for k, b in new.items():
            setattr(self, k, b)
        self._cache_dir = folder
        self.n_ctx = n_ctx
        self._make_tables()
        self._repoint()
        self.pos = int(pos)
        return True

    def _no_rope(self, L: int) -> bool:
        """Whether layer L of a Llama 4 model has no position rotation."""
        if self.glimmer:                  # only its windowed layers are rotated
            return not self._windowed(L)
        return self.llama4 and (L + 1) % 4 == 0

    def _own_tables(self, L: int):
        """The rotation tables of a layer that does not use the model's."""
        if self.glimmer:
            return (self._cos_l, self._sin_l) if self._no_rope(L) else None
        if self.step:                     # the model's tables are the windowed layers'
            return None if self._windowed(L) else (self._cos_l, self._sin_l)
        if self._windowed(L) or self._no_rope(L):
            return self._cos_l, self._sin_l
        return None

    def _windowed(self, L: int) -> bool:
        """Whether layer L of a Gemma model sees only its window."""
        if self.glimmer or self.step:
            return L < len(self.swa_pattern) and self.swa_pattern[L]
        return self.gemma and L % 6 < 5

    def _make_tables(self) -> None:
        """Rotation tables for every position of the window; Gemma's windowed
        layers have their own."""
        g, c = self.file, self.cfg
        cs = _rope_tables(g, c, self.n_ctx, self.n_rot, self.mla)
        self._cos, self._sin = (np.ascontiguousarray(a) for a in cs)
        self._cos_l = self._sin_l = None
        if self.step:
            cs = _rope_tables(g, c, self.n_ctx, base=float(
                g.kv("rope.freq_base_swa", 0) or 10000.0))
            self._cos, self._sin = (np.ascontiguousarray(a) for a in cs)
            cs = _rope_tables(g, c, self.n_ctx, c.head_dim // 2, first_factors=True)
            self._cos_l, self._sin_l = (np.ascontiguousarray(a) for a in cs)
        if self.gemma:
            cs = _rope_tables(g, c, self.n_ctx, self.n_rot, base=10000.0)
            self._cos_l, self._sin_l = (np.ascontiguousarray(a) for a in cs)
        if self.llama4 or self.glimmer:   # "no rotation": turn by nothing
            self._cos_l = np.ones_like(self._cos)
            self._sin_l = np.zeros_like(self._sin)

    def _repoint(self) -> None:
        """The core holds addresses of the cache and the position tables:
        renew them after either has moved."""
        if self._c is None:
            return
        layers = self._c_keep[0]
        for L in range(self.cfg.n_layer):
            ly = layers[L]
            ly.kq, ly.vq = self.kq[L].ctypes.data, self.vq[L].ctypes.data
            ly.ks, ly.vs = self.ks[L].ctypes.data, self.vs[L].ctypes.data
            if self.mla:
                ly.mk = self.mk[L].ctypes.data
            own = self._own_tables(L)
            if own:
                ly.cos, ly.sin = own[0].ctypes.data, own[1].ctypes.data
        self._c.cos, self._c.sin = self._cos.ctypes.data, self._sin.ctypes.data

    @property
    def cache_in_file(self) -> bool:
        return getattr(self, "_cache_dir", None) is not None

    @staticmethod
    def _drop_cache_files(folder) -> None:
        if folder is None:
            return
        import gc
        import shutil
        gc.collect()                         # Windows will not delete a mapped file
        shutil.rmtree(folder, ignore_errors=True)

    # A layer that keeps a running state cannot be wound back token by token
    # the way a cache can: the state at an earlier point has to have been
    # kept. So the state is copied at the points worth returning to -- the end
    # of each prompt read -- and "forget after n" goes back to the latest copy
    # at or before n.
    def snapshot(self) -> None:
        if not self.rec:
            return
        if self.on_gpu:
            self._gpu.snapshot(self.pos)
            return
        self._snaps[self.pos] = (self.rconv.copy(), self.rS.copy()) + (
            (self.ple_hist.copy(), list(self._ple_prev)) if self.ple is not None else ())
        for old in sorted(self._snaps)[:-SNAPS_KEPT]:
            del self._snaps[old]

    def truncate(self, n: int) -> int:
        """Forget everything after the first n tokens. Returns how many are
        kept, which for a model with running state can be fewer than n."""
        n = max(0, min(int(n), self.pos))
        self._multi = None
        if self.on_gpu:
            if self.rec and n != self.pos:
                n = self._gpu.truncate(n)
            self.pos = n
            return n
        n = self._truncate(n)
        if self._drafter is not None:
            self._drafter.truncate(n)
        return n

    def _truncate(self, n: int) -> int:
        if self.rec and n != self.pos:
            at = max((p for p in self._snaps if p <= n), default=0)
            if at > 0:
                self.rconv[:], self.rS[:] = self._snaps[at][:2]
                if self.ple is not None:
                    self.ple_hist[:] = self._snaps[at][2]
                    self._ple_prev = list(self._snaps[at][3])
            else:
                self.rconv[:] = 0.0
                self.rS[:] = 0.0
                if self.ple is not None:
                    self.ple_hist[:] = 0.0
                    self._ple_prev = []
            self._snaps = {p: v for p, v in self._snaps.items() if p <= at}
            n = at
        self.pos = n
        return n

    @property
    def kv_bytes(self) -> int:
        return self.kq.nbytes + self.vq.nbytes + self.ks.nbytes + self.vs.nbytes

    @property
    def kv_bytes_per_token(self) -> int:
        c = self.cfg
        return c.n_layer * c.n_head_kv * (c.head_dim * 2 + 4) * 2

    def save_state(self, path: str | Path, tokens: list[int]) -> int:
        """Write the cache for the first len(tokens) positions. Returns bytes."""
        n = len(tokens)
        if self.on_gpu:
            raise Unsupported("saving the conversation cache is not available "
                              "while the model runs on the GPU")
        if n > self.pos:
            raise ValueError("cannot save more tokens than are cached")
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "wb") as f:
            extra = {}
            if self.rec:
                if n == self.pos:
                    extra = {"rconv": self.rconv, "rS": self.rS}
                    if self.ple is not None:
                        extra["ple_hist"] = self.ple_hist
                        extra["ple_prev"] = np.asarray(self._ple_prev, dtype=np.int64)
                elif n in self._snaps:
                    extra = {"rconv": self._snaps[n][0], "rS": self._snaps[n][1]}
                    if self.ple is not None:
                        extra["ple_hist"] = self._snaps[n][2]
                        extra["ple_prev"] = np.asarray(self._snaps[n][3], dtype=np.int64)
                else:
                    raise ValueError("no saved state at that position")
            if self.mla:
                extra["mk"] = self.mk[:, :n]
            np.savez(f, magic=np.array(STATE_MAGIC),
                     tokens=np.asarray(tokens, dtype=np.int32),
                     kq=self.kq[:, :n], vq=self.vq[:, :n],
                     ks=self.ks[:, :n], vs=self.vs[:, :n], **extra)
        os.replace(tmp, path)
        return path.stat().st_size

    def load_state(self, path: str | Path) -> list[int]:
        """Restore a saved cache. Returns its tokens ([] if it does not fit)."""
        if self.on_gpu:
            return []                     # the state lives on the GPU: read it again
        try:
            with np.load(path, allow_pickle=False) as z:
                if str(z["magic"]) != STATE_MAGIC:
                    return []
                tokens = z["tokens"]
                n = len(tokens)
                kq = z["kq"]
                if n > self.n_ctx or kq.shape != (self.cfg.n_layer, n,
                                                  self.cfg.n_head_kv,
                                                  self.cfg.head_dim):
                    return []
                self.kq[:, :n] = kq
                self.vq[:, :n] = z["vq"]
                if self.rec:
                    if "rS" not in z or z["rS"].shape != self.rS.shape:
                        return []
                    if self.ple is not None and (
                            "ple_hist" not in z or z["ple_hist"].shape != self.ple_hist.shape):
                        return []
                    self.rconv[:] = z["rconv"]
                    self.rS[:] = z["rS"]
                    if self.ple is not None:
                        self.ple_hist[:] = z["ple_hist"]
                        self._ple_prev = [int(t) for t in z["ple_prev"]]
                self.ks[:, :n] = z["ks"]
                self.vs[:, :n] = z["vs"]
                if self.mla:
                    if "mk" not in z or z["mk"].shape != self.mk[:, :n].shape:
                        return []
                    self.mk[:, :n] = z["mk"]
        except Exception:
            return []
        self.pos = n
        self._multi = None
        if self._drafter is not None:
            self._drafter.reset()
            self._drafter.unseen()        # it saw none of these tokens
        if self.rec:
            self._snaps = {}
            self.snapshot()
        return [int(t) for t in tokens]

    # -- the single-token path, all in C -----------------------------------
    def _build_c_model(self):
        """Describe the model to the core so one token is one call."""
        c = self.cfg
        if not self._any and ((c.n_head * c.head_dim) % 256 or c.hidden % 256):
            return None
        F32P = lambda a: a.ctypes.data if a is not None else None
        layers = (corelib.RcLayer * c.n_layer)()
        keep = []
        for L in range(c.n_layer):
            p = f"blk.{L}."
            ly = layers[L]
            if self.nemo:
                self._nemo_c_layer(ly, L, p)
                continue
            if self._rec_layers[L]:
                if p + "ssm_alpha" in self._mat:
                    qkv, z, ba, so, al = (self._mat[p + n] for n in _REC_MATS35)
                    ly.tal, ly.al = al.ctype, al.cptr
                    ly.ktile = 1
                else:
                    qkv, z, ba, so = (self._mat[p + n] for n in _REC_MATS)
                ly.kind = 1
                ly.tq, ly.q = qkv.ctype, qkv.cptr
                ly.tz, ly.z, ly.tba, ly.ba = z.ctype, z.cptr, ba.ctype, ba.cptr
                ly.tso, ly.so = so.ctype, so.cptr
                for field, nm in (("conv", "ssm_conv1d.weight"), ("ssm_dt", "ssm_dt.bias"),
                                  ("ssm_a", "ssm_a"), ("ssm_norm", "ssm_norm.weight")):
                    setattr(ly, field, F32P(self._norm[p + nm]))
                ri = sum(self._rec_layers[:L])
                ly.conv_state = self.rconv[ri].ctypes.data
                ly.S = self.rS[ri].ctypes.data
            elif self.mla:
                qa, qb, kva, kb, vb, o = (self._mat[p + n] for n in _MLA_MATS)
                ly.kind = 2
                ly.tqa, ly.tqb, ly.tkva = qa.ctype, qb.ctype, kva.ctype
                ly.tkb, ly.tvb = kb.ctype, vb.ctype
                ly.qa, ly.qb, ly.kva = qa.cptr, qb.cptr, kva.cptr
                ly.kb, ly.vb = kb.cptr, vb.cptr
                ly.to, ly.o = o.ctype, o.cptr
                ly.qa_norm = F32P(self._norm[p + "attn_q_a_norm"])
                ly.kva_norm = F32P(self._norm[p + "attn_kv_a_norm"])
                ly.mk = self.mk[L].ctypes.data
            else:
                q, k, v, o = (self._mat[p + n] for n in
                              ("attn_q", "attn_k", "attn_v", "attn_output"))
                ly.tq, ly.tk, ly.tv, ly.to = q.ctype, k.ctype, v.ctype, o.ctype
                ly.q, ly.k, ly.v, ly.o = q.cptr, k.cptr, v.cptr, o.cptr
            if self.hc:
                ad, au, fd, fu = (self._mat[p + n] for n in _HC_MATS)
                if ad.rows != self.hc_rank + self.hc or ad.cols != self.hc * c.hidden \
                        or au.rows != self.hc * c.hidden or au.cols != self.hc_rank \
                        or (fd.rows, fd.cols, fu.rows, fu.cols) != (ad.rows, ad.cols,
                                                                   au.rows, au.cols):
                    raise Unsupported(f"{p}hc_* matrices have an unexpected shape")
                ly.thad, ly.thau, ly.thfd, ly.thfu = ad.ctype, au.ctype, fd.ctype, fu.ctype
                ly.had, ly.hau, ly.hfd, ly.hfu = ad.cptr, au.cptr, fd.cptr, fu.cptr
                ly.han = F32P(self._norm[p + "hc_attn_norm.weight"])
                ly.hfn = F32P(self._norm[p + "hc_ffn_norm.weight"])
                if p + "ple_key" in self._mat and self.ple is not None:
                    if L != self.ple["layer"]:
                        raise Unsupported("the n-gram layer is not where the settings say")
                    pk, pv = self._mat[p + "ple_key"], self._mat[p + "ple_value"]
                    dim = self._ple_emb.size
                    if (pk.rows, pk.cols, pv.rows, pv.cols) != (
                            self.hc * c.hidden, dim, c.hidden, dim):
                        raise Unsupported(f"{p}ple_* matrices have an unexpected shape")
                    ly.tpk, ly.tpv, ly.pk, ly.pv = pk.ctype, pv.ctype, pk.cptr, pv.cptr
                    ly.pnk = F32P(self._norm[p + "ple_norm_key.weight"])
                    ly.pnq = F32P(self._norm[p + "ple_norm_query.weight"])
                    ly.pnc = F32P(self._norm[p + "ple_norm_conv.weight"])
                    conv = self._norm[p + "ple_conv1d.weight"]
                    if conv.shape != (self.hc * c.hidden, self.ple["k"]):
                        raise Unsupported(f"{p}ple_conv1d has an unexpected shape")
                    ly.pconv = F32P(conv)
                    ly.phist = self.ple_hist.ctypes.data
            if p + "ffn_gate_shexp" in self._mat:
                sg, su, sd = (self._mat[p + n] for n in _SHEXP_MATS)
                ly.tsg, ly.tsu, ly.tsd = sg.ctype, su.ctype, sd.ctype
                ly.sg, ly.su, ly.sd = sg.cptr, su.cptr, sd.cptr
                ly.sh_gate = F32P(self._norm.get(p + "ffn_gate_inp_shexp.weight"))
            e = self._exp[L]
            if e is not None:
                ly.tg, ly.tu, ly.td = e.t
                ly.g, ly.u, ly.d = e.p
                ly.router = e.router.ctypes.data
                ly.fused = int(e.fused)
                ly.b_router = F32P(e.b_router)
                ly.probs_b = F32P(e.probs_b)
                if self.xc_slots:
                    ly.xc = self._new_xc(e)
                ly.bg, ly.bu, ly.bd = (F32P(b) for b in e.bias)
            else:
                g, u, d = (self._mat[p + n] for n in
                           ("ffn_gate", "ffn_up", "ffn_down"))
                ly.tg, ly.tu, ly.td = g.ctype, u.ctype, d.ctype
                ly.g, ly.u, ly.d = g.cptr, u.cptr, d.cptr
                ly.router = None
                ly.n_ff_l = g.rows
            for field, nm in (("attn_norm", "attn_norm"), ("ffn_norm", "ffn_norm"),
                              ("q_norm", "attn_q_norm"), ("k_norm", "attn_k_norm")):
                a = self._norm.get(p + nm)
                if a is not None:
                    a = np.ascontiguousarray(a, dtype=np.float32)
                    self._norm[p + nm] = a
                setattr(ly, field, F32P(a))
            for field, nm in (("bq", "attn_q"), ("bk", "attn_k"),
                              ("bv", "attn_v"), ("bo", "attn_output")):
                setattr(ly, field, F32P(self._bias.get(p + nm)))
            ly.sinks = F32P(self._norm.get(p + "attn_sinks"))
            # gpt-oss alternates: even layers see the last `window` tokens,
            # odd layers see everything
            ly.window = self.window if (self.gpt_oss and L % 2 == 0) else 0
            if self._windowed(L):
                ly.window = self.window
            own = self._own_tables(L)
            if own:
                ly.cos, ly.sin = own[0].ctypes.data, own[1].ctypes.data
            if self.glimmer:
                ag = self._mat[p + "attn_gate"]
                if ag.rows != c.n_head * c.head_dim or ag.cols != c.hidden:
                    raise Unsupported(f"{p}attn_gate has an unexpected shape")
                ly.tag, ly.ag, ly.post_eps = ag.ctype, ag.cptr, 1e-8
            if self.step:
                ag = self._mat[p + "attn_gate"]
                ly.tag, ly.ag, ly.ag_heads = ag.ctype, ag.cptr, 1
                ly.n_head_l = int(_per_layer(self.file, "attention.head_count", L))
                ly.n_rot_l = 0 if self._windowed(L) else c.head_dim // 2
                ly.lim_exp = float(_per_layer(self.file, "swiglu_clamp_exp", L, 0.0) or 0.0)
                ly.lim_sh = float(_per_layer(self.file, "swiglu_clamp_shexp", L, 0.0) or 0.0)
            for field in ("post_attn", "post_ffn"):
                a = self._norm.get(p + field)
                if a is not None:
                    a = self._norm[p + field] = np.ascontiguousarray(a, dtype=np.float32)
                setattr(ly, field, F32P(a))
            ly.kq, ly.vq = self.kq[L].ctypes.data, self.vq[L].ctypes.data
            ly.ks, ly.vs = self.ks[L].ctypes.data, self.vs[L].ctypes.data
        m = corelib.RcModel()
        m.n_layer, m.n_embd = c.n_layer, c.hidden
        m.n_head, m.n_kv, m.hd = c.n_head, c.n_head_kv, c.head_dim
        first = next((e for e in self._exp if e is not None), None)
        m.n_ff = first.n_ff if first is not None else c.ffn
        m.n_ff_max = max([m.n_ff] + [mt.rows for nm, mt in self._mat.items()
                                     if nm.endswith(("ffn_gate", "ffn_gate_shexp"))])
        m.q_rank, m.kv_rank = self.q_rank if self.mla else 0, self.kv_rank
        m.hk_mla, m.hv_mla = self.hk_mla, self.hv_mla
        m.w_scale = self.w_scale
        m.n_group, m.topk_group = self.n_group, self.topk_group
        if not self.is_moe and not self._any and m.n_ff % 256:
            return None
        m.act = m.gating = 1 if self.gpt_oss else 0
        if self.gemma:
            m.act = 2
        if self.llama4:
            m.gating, m.w_in = 3, 1
        if self.sigmoid_gate and not self.gpt_oss:
            m.gating = 2
        m.rope_pairs = int(self.rope_pairs)
        m.resid_scale, m.attn_scale = self.resid_scale, self.attn_scale
        m.n_rot = self.n_rot
        m.q_gate = int(self.rec)          # its attention layers gate their output
        m.nk, m.nv, m.d_state, m.d_conv = self.nk, self.nv, self.d_state, self.d_conv
        sh = next((mt for nm, mt in self._mat.items()
                   if nm.endswith("ffn_gate_shexp")), None)
        m.n_ff_sh = sh.rows if sh is not None else 0
        m.n_expert, m.n_used = self.n_expert, self.n_used
        m.moe_norm, m.t_out = int(self.moe_norm), self.out.ctype
        m.eps, m.min_w = c.rms_eps, self.min_w
        m.n_vocab = self.out.rows
        m.out = self.out.cptr
        if self.nemo:
            m.nemo, m.hc, m.lat, m.dv, m.n_rep = 1, self.streams, self.lat, self.dv, _NEMO_REP
            m.relu_clamp = _NEMO_CLAMP
            m.decay_min = float(self.file.kv("ssm.decay_min", 0.0) or 0.0)
            m.bias_logit = int(str(self.file.kv("router_bias_space", "")) == "logit")
            m.head_read = self._norm["hc_head_read"].ctypes.data
            m.n_ff_sh = max([mt.rows for nm, mt in self._mat.items()
                             if nm.endswith("ffn_up_shexp")] or [0])
            m.n_ff_max = max([m.n_ff, m.n_ff_sh] + [mt.rows for nm, mt in self._mat.items()
                                                    if nm.endswith("ffn_up")])
        if self.hc:
            od, ou = self._mat["output_hc_down"], self._mat["output_hc_up"]
            m.hc, m.hc_rank, m.z_sigmoid = self.hc, self.hc_rank, 1
            m.t_ohd, m.t_ohu, m.ohd, m.ohu = od.ctype, ou.ctype, od.cptr, ou.cptr
            m.ohn = F32P(self._norm["output_hc_norm"])
            if self.ple is not None:
                m.ple_dim, m.ple_k, m.ple_dil = self._ple_emb.size, self.ple["k"], self.ple["n"]
                m.ple_emb = self._ple_emb.ctypes.data
        else:
            on = np.ascontiguousarray(self._norm["output_norm"], dtype=np.float32)
            self._norm["output_norm"] = on
            m.out_norm = on.ctypes.data
        self._cos = np.ascontiguousarray(self._cos)
        self._sin = np.ascontiguousarray(self._sin)
        m.cos, m.sin = self._cos.ctypes.data, self._sin.ctypes.data
        m.layers = layers
        self._c_keep = (layers, keep)
        return m

    def _new_xc(self, e: _Experts):
        """A cache for one layer's experts, read from the drive as needed."""
        ids = (ctypes.c_int32 * 3)(*[self._xc_file(w[0]) for w in e.where])
        offs = (ctypes.c_int64 * 3)(*[w[1] for w in e.where])
        szs = (ctypes.c_int64 * 3)(*[w[2] for w in e.where])
        if not self._xc_pool:
            xc = self.lib.rc_xc_new(e.n_expert, self.xc_slots, ids, offs, szs)
        elif not self._xc:
            # one pool for every layer: a slot goes to whichever layer needs
            # it, so the layers that spread over many experts are not held
            # to the same share as the rest
            xc = self.lib.rc_xc_new_pool(
                e.n_expert, self.xc_slots * self._xc_pool, ids, offs, szs)
        else:
            xc = self.lib.rc_xc_new_shared(self._xc[0], e.n_expert, ids, offs, szs)
        if not xc:
            raise MemoryError("could not set up the expert cache")
        self._xc.append(xc)
        return xc

    def _nemo_c_layer(self, ly, L: int, p: str) -> None:
        """Describe one NemoChonk layer to the core (see nemo_decode)."""
        N, M = self._norm, self._mat
        F32P = lambda a: a.ctypes.data if a is not None else None
        q, k, v, o = (M[p + n] for n in ("attn_q", "attn_k", "attn_v", "attn_output"))
        ly.tq, ly.tk, ly.tv, ly.to = q.ctype, k.ctype, v.ctype, o.ctype
        ly.q, ly.k, ly.v, ly.o = q.cptr, k.cptr, v.cptr, o.cptr
        if self._rec_layers[L]:
            z, al, ba = M[p + "attn_gate"], M[p + "ssm_alpha"], M[p + "ssm_beta"]
            ly.kind = 3
            ly.tz, ly.z, ly.tal, ly.al, ly.tba, ly.ba = (
                z.ctype, z.cptr, al.ctype, al.cptr, ba.ctype, ba.cptr)
            for field, nm in (("conv", "ssm_conv1d.weight"), ("ssm_dt", "ssm_dt.bias"),
                              ("ssm_a", "ssm_a.weight"), ("ssm_norm", "ssm_norm.weight")):
                setattr(ly, field, F32P(N[p + nm]))
            ri = sum(self._rec_layers[:L])
            ly.conv_state = self.rconv[ri].ctypes.data
            ly.S = self.rS[ri].ctypes.data
        ly.attn_norm = F32P(N[p + "attn_norm"])
        ly.ffn_norm = F32P(N.get(p + "ffn_norm"))
        for field, nm in (("ha_read", "hc_attn_read"), ("ha_write", "hc_attn_write"),
                          ("ha_mix", "hc_attn_mix"), ("hf_read", "hc_ffn_read"),
                          ("hf_write", "hc_ffn_write"), ("hf_mix", "hc_ffn_mix"),
                          ("hm_read", "hc_moe_read"), ("pre_exp_norm", "ffn_pre_exp_norm"),
                          ("routed_norm", "ffn_routed_norm")):
            setattr(ly, field, F32P(N.get(p + nm + ".weight")))
        e = self._exp[L]
        if e is not None:
            ly.tg, ly.tu, ly.td = e.t
            ly.g, ly.u, ly.d = e.p
            ly.router = e.router.ctypes.data
            ly.probs_b = F32P(e.probs_b)
            if self.xc_slots:
                ly.xc = self._new_xc(e)
            ld, lu, su, sd = (M[p + n] for n in ("ffn_latent_down", "ffn_latent_up",
                                                 "ffn_up_shexp", "ffn_down_shexp"))
            ly.tld, ly.ld, ly.tlu, ly.lu = ld.ctype, ld.cptr, lu.ctype, lu.cptr
            ly.tsu, ly.su, ly.tsd, ly.sd = su.ctype, su.cptr, sd.ctype, sd.cptr
        elif p + "ffn_up" in M:
            u, d = M[p + "ffn_up"], M[p + "ffn_down"]
            ly.tu, ly.u, ly.td, ly.d = u.ctype, u.cptr, d.ctype, d.cptr
            ly.n_ff_l = u.rows
        ly.kq, ly.vq = self.kq[L].ctypes.data, self.vq[L].ctypes.data
        ly.ks, ly.vs = self.ks[L].ctypes.data, self.vs[L].ctypes.data

    def _xc_file(self, path) -> int:
        """The core's id for one of the model's files, opened once."""
        if not hasattr(self, "_xc_ids"):
            self._xc_ids: dict[str, int] = {}
        key = str(path)
        if key not in self._xc_ids:
            # REVO_IO=buffered goes through the system's file cache instead
            self.lib.rc_xc_set_direct(
                0 if os.environ.get("REVO_IO", "") == "buffered" else 1)
            # REVO_LOOK=depth,count[,near]: read experts ahead for the layer
            # `depth` on, naming `count` of them; "0" turns reading ahead off.
            # The default names a quarter more experts than a token uses, one
            # layer ahead: guesses from further back are wrong more often,
            # and every wrong one costs a read and pushes a held expert out
            # (30B stand-in, 5 GB: 12.2 tok/s like this, 10.7 with no reading
            # ahead, 8.3 three layers ahead; from RAM 19.7).
            auto = (1, self.n_used + max(2, self.n_used // 4))
            look = os.environ.get("REVO_LOOK", "").split(",")
            try:
                self.look = ((int(look[0]), int(look[1]) if len(look) > 1 else auto[1])
                             if look[0] else auto)
            except ValueError:
                self.look = auto
            self.lib.rc_xc_set_look(*self.look)
            try:
                self.lib.rc_xc_set_near(int(look[2]) if len(look) > 2 else 0)
            except ValueError:
                self.lib.rc_xc_set_near(0)
            fid = self.lib.rc_xc_open(key.encode("utf-8"))
            if fid < 0:
                raise OSError(f"could not open {path} for the expert cache")
            self._xc_ids[key] = fid
        return self._xc_ids[key]

    def _prompt_batch(self, ids: list[int], total: int, on_progress=None) -> int:
        """Read prompt tokens a layer at a time: each matrix is unpacked once
        for a whole batch of tokens and each expert is fetched once, instead
        of once per token. Returns how many tokens were read this way (0 for
        a model it does not cover); the caller decodes the rest one by one,
        which also leaves the expert cache holding what the last tokens used."""
        if self._batch_ok is None:
            self._batch_ok = bool(
                os.environ.get("REVO_PROMPT_BATCH", "1") != "0" and self._c is not None
                and not self.hc and not self.llama4
                and not (self.temp_beta and self.temp_floor)
                and self.lib.rc_prompt_any_ok(ctypes.byref(self._c)))
        if not self._batch_ok:
            return 0
        done = 0
        size = min(NEMO_FIRST, BATCH_NEMO) if self.nemo else BATCH
        while done < len(ids):
            t0 = time.perf_counter()
            part = np.asarray(ids[done:done + size], dtype=np.int64)
            h = np.ascontiguousarray(self.embd.rows_as_float(part), dtype=np.float32)
            if self.embd_scale:
                h = h * np.float32(self.embd_scale)
            used = ctypes.c_int32(0)
            rc = self.lib.rc_prompt_any(ctypes.byref(self._c), h.ctypes.data, self.pos,
                                        len(part), ctypes.byref(used))
            if rc == -9:
                self._batch_ok = False
                break
            if rc != 0:
                raise RuntimeError(f"rc_prompt_any failed: {rc}")
            if self._drafter is not None:
                for i, t in enumerate(part):
                    self._drafter.advance(int(t), self.pos + i, h[i] if self.nemo else None)
            self.pos += len(part)
            self.experts_run += used.value
            self.tokens_run += len(part)
            done += len(part)
            if self.nemo:
                # Larger batches are faster (an expert is read and unpacked
                # once for all of it), but between two of them nothing is
                # shown and nothing can be stopped: about fifteen seconds' worth.
                rate = len(part) / max(time.perf_counter() - t0, 1e-6)
                size = int(min(BATCH_NEMO, max(NEMO_FIRST, rate * 15)))
            if on_progress:
                on_progress(done, total)
        return done

    def _embed_one(self, token: int) -> np.ndarray:
        """What the first layer is given for a token."""
        h = self.embd.rows_as_float(np.asarray([token], dtype=np.int64))[0]
        h = np.ascontiguousarray(h, dtype=np.float32)
        if self.embd_scale:
            h = h * np.float32(self.embd_scale)
        if self.glimmer:                  # the embedding is normed, not scaled
            h = h / np.sqrt(np.mean(h * h, dtype=np.float32) + np.float32(self.cfg.rms_eps))
        return h

    def _set_position_scales(self) -> None:
        """What the core is told that depends on the position alone."""
        if self.temp_beta and self.temp_floor:
            base = self.attn_scale or 1.0 / math.sqrt(
                self.hk_mla if self.mla else self.cfg.head_dim)
            self._c.attn_scale = base * (1.0 + self.temp_beta * math.log(
                1 + self.pos // self.temp_floor))
        if self.llama4:
            f = 1.0 + 0.1 * math.log1p((self.pos + 1) // self.temp_len)
            if f != self._q_mul:
                self._q_mul = f
                for L in range(self.cfg.n_layer):
                    if self._no_rope(L):
                        self._c_keep[0][L].q_mul = f

    def _decode_one(self, token: int, want_logits: bool = True):
        h = self._embed_one(token)
        self._head_tokens([token])
        logits = (np.empty((1, self.out.rows), dtype=np.float32)
                  if want_logits else None)
        used = ctypes.c_int32(0)
        if self.pos >= self.n_ctx:
            raise ValueError(f"the window of {self.n_ctx} tokens is full")
        self._multi = None                # anything decoded ahead is void now
        if self._gpu is not None:
            logits = self._gpu.decode(h, self.pos, want_logits)
            self.pos += 1
            self.tokens_run += 1
            if logits is not None and self.logit_scale:
                logits /= np.float32(self.logit_scale)
            return logits
        if self.hc:
            h = np.ascontiguousarray(np.tile(h, self.hc))     # every stream starts the same
            if self.ple is not None:
                self._ple_emb[:] = self.ple_rows.get(self._ple_which(int(token))).reshape(-1)
                self._ple_prev = ([int(token)] + self._ple_prev)[:self.ple["n"] - 1]
        fn = self.lib.rc_decode_any if self._any else self.lib.rc_decode
        self._set_position_scales()
        rc = fn(ctypes.byref(self._c), h.ctypes.data, self.pos,
                logits.ctypes.data if want_logits else None,
                ctypes.byref(used))
        if rc != 0:
            raise RuntimeError(f"rc_decode failed: {rc}")
        if self._drafter is not None:
            self._drafter.advance(int(token), self.pos, self._hout)
        self.pos += 1
        self.experts_run += used.value
        self.tokens_run += 1
        if logits is not None and self.logit_scale:
            logits /= np.float32(self.logit_scale)
        if logits is not None and self.softcap:
            np.tanh(logits / np.float32(self.softcap), out=logits)
            logits *= np.float32(self.softcap)
        return logits

    def _ple_which(self, token: int) -> list[int]:
        """Rows of the n-gram table for this token: the pair (token, the one
        before) hashed for the first heads, the triple for the rest. A token
        that is missing before the start reads as the end-of-text token, and
        nothing older than an end-of-text token is looked at."""
        P = self.ple
        ctx, cut = [token], False
        for s in range(1, P["n"]):
            t = self._ple_prev[s - 1] if s - 1 < len(self._ple_prev) else None
            cut = cut or t is None or t < 0 or t == P["eos"]
            ctx.append(P["eos"] if cut else t)
        mask, rows = (1 << 64) - 1, []
        for n in range(2, P["n"] + 1):
            mixed = (ctx[0] * P["mult"][0]) & mask
            for j in range(1, n):
                mixed ^= (ctx[j] * P["mult"][j]) & mask
            for gi in range(P["per"]):
                hh = (n - 2) * P["per"] + gi
                rows.append(mixed % P["voc"][hh] + P["off"][hh])
        return rows

    # -- forward -----------------------------------------------------------
    def _rope(self, x: np.ndarray, start: int) -> np.ndarray:
        n, _, d = x.shape
        half = d // 2
        cos = self._cos[start:start + n][:, None, :]
        sin = self._sin[start:start + n][:, None, :]
        if self.rope_pairs:               # Llama: (2i, 2i+1) turn together
            out = np.empty_like(x)
            a, b = x[:, :, 0::2], x[:, :, 1::2]
            out[:, :, 0::2] = a * cos - b * sin
            out[:, :, 1::2] = b * cos + a * sin
            return out
        x1, x2 = x[:, :, :half], x[:, :, half:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

    def _route(self, e: _Experts, x: np.ndarray):
        probs = _softmax(x @ e.router.T)                      # [n, n_expert]
        k = self.n_used
        idx = np.argpartition(-probs, k - 1, axis=-1)[:, :k]
        w = np.take_along_axis(probs, idx, axis=-1)
        if self.moe_norm:
            w = w / np.sum(w, axis=-1, keepdims=True)
        return (np.ascontiguousarray(idx, dtype=np.int32),
                np.ascontiguousarray(w, dtype=np.float32))

    def _block(self, h: np.ndarray, L: int, start: int) -> np.ndarray:
        c, lib = self.cfg, self.lib
        p = f"blk.{L}."
        n = h.shape[0]
        nm = self._norm

        x = _rms_norm(h, nm[p + "attn_norm"], c.rms_eps)
        b = self._bias
        q, k, v = (self._mat[p + nm].mul(x) + b[p + nm] if p + nm in b
                   else self._mat[p + nm].mul(x)
                   for nm in ("attn_q", "attn_k", "attn_v"))
        q = q.reshape(n, c.n_head, c.head_dim)
        k = k.reshape(n, c.n_head_kv, c.head_dim)
        if p + "attn_q_norm" in nm:
            q = _rms_norm(q, nm[p + "attn_q_norm"], c.rms_eps)
        if p + "attn_k_norm" in nm:
            k = _rms_norm(k, nm[p + "attn_k_norm"], c.rms_eps)
        q = np.ascontiguousarray(self._rope(q, start), dtype=np.float32)
        k = np.ascontiguousarray(self._rope(k, start), dtype=np.float32)
        v = np.ascontiguousarray(v, dtype=np.float32)

        kq, vq, ks, vs = self.kq[L], self.vq[L], self.ks[L], self.vs[L]
        rows = n * c.n_head_kv
        lib.rc_quant_rows(k.ctypes.data, rows, c.head_dim,
                          kq[start].ctypes.data, ks[start].ctypes.data)
        lib.rc_quant_rows(v.ctypes.data, rows, c.head_dim,
                          vq[start].ctypes.data, vs[start].ctypes.data)
        att = np.empty((n, c.n_head * c.head_dim), dtype=np.float32)
        rc = lib.rc_attn(q.ctypes.data, kq.ctypes.data, ks.ctypes.data,
                         vq.ctypes.data, vs.ctypes.data, start, n, c.n_head,
                         c.n_head_kv, c.head_dim, 1.0 / math.sqrt(c.head_dim),
                         att.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"rc_attn failed: {rc}")
        ao = self._mat[p + "attn_output"].mul(att)
        if p + "attn_output" in b:
            ao = ao + b[p + "attn_output"]
        h = h + ao

        x = np.ascontiguousarray(_rms_norm(h, nm[p + "ffn_norm"], c.rms_eps),
                                 dtype=np.float32)
        e = self._exp[L]
        if e is None:
            g = self._mat[p + "ffn_gate"].mul(x)
            u = self._mat[p + "ffn_up"].mul(x)
            act = g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0))) * u
            return h + self._mat[p + "ffn_down"].mul(act)
        idx, w = self._route(e, x)
        out = np.empty((n, c.hidden), dtype=np.float32)
        rc = lib.rc_moe(e.t[0], e.p[0], e.t[1], e.p[1], e.t[2], e.p[2],
                        e.n_expert, e.n_ff, c.hidden, x.ctypes.data, n,
                        idx.ctypes.data, w.ctypes.data, idx.shape[1],
                        out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"rc_moe failed: {rc}")
        return h + out

    def _step(self, ids: list[int], want_all: bool) -> np.ndarray:
        start, n = self.pos, len(ids)
        h = self.embd.rows_as_float(np.asarray(ids, dtype=np.int64))
        for L in range(self.cfg.n_layer):
            h = self._block(h, L, start)
        self.pos = start + n
        if not want_all:
            h = h[-1:]
        h = np.ascontiguousarray(
            _rms_norm(h, self._norm["output_norm"], self.cfg.rms_eps),
            dtype=np.float32)
        return self.out.mul(h)

    def forward(self, token_ids: list[int], *, all_logits: bool = False,
                on_progress=None) -> np.ndarray:
        """Run tokens through the model, appending to the KV cache.

        Returns logits for the final position, or every position when
        `all_logits` is set. Long inputs are read CHUNK tokens at a time.
        """
        if not token_ids:
            raise ValueError("no tokens to run")
        n = len(token_ids)
        if self.pos + n > self.n_ctx:
            raise ValueError(f"context full: {self.pos} cached + {n} new "
                             f"exceeds {self.n_ctx}")
        if n == 1 and self._c is not None:
            return self._decode_one(int(token_ids[0]))
        if self._any or self._gpu is not None:
            outs = []
            done = 0
            if n >= BATCH_MIN and not all_logits and self._gpu is None:
                done = self._prompt_batch(token_ids[:n - BATCH_TAIL], n, on_progress)
            for i, tid in enumerate(token_ids):
                if i < done:
                    continue
                if i == n - BATCH_TAIL and i > 0:
                    # The next prompt seldom keeps this one's last tokens:
                    # a prompt ends by opening the reply, and once the reply
                    # is history that opening is written differently. A copy
                    # taken at the very end would then be one token too far,
                    # and the whole prompt would be read again.
                    self.snapshot()
                last = i == n - 1
                lg = self._decode_one(int(tid), want_logits=all_logits or last)
                if lg is not None:
                    outs.append(lg)
                if on_progress and (last or i % 8 == 7):
                    on_progress(i + 1, n)
            if n > 1:
                self.snapshot()           # a prompt was read: worth returning to
            return np.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]
        outs = []
        for i in range(0, n, CHUNK):
            part = token_ids[i:i + CHUNK]
            last = i + CHUNK >= n
            if all_logits:
                outs.append(self._step(part, True))
            elif last:
                outs.append(self._step(part, False))
            else:
                self._skip_logits(part)
            if on_progress:
                on_progress(min(i + CHUNK, n), n)
        return np.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]

    def hidden_last(self, token_ids: list[int]) -> np.ndarray:
        """The model's final state for the last token, at unit length.

        This is what an embedding model is for: the text becomes one vector.
        The cache is cleared first, so nothing of a conversation survives.
        """
        if not token_ids:
            raise ValueError("no tokens to embed")
        if self.nemo:
            raise Unsupported("embeddings are not built for this architecture")
        ids = [int(t) for t in token_ids][:self.n_ctx]
        self.reset()
        if self._any or (self._c is not None and len(ids) < 4):
            fn = self.lib.rc_decode_any if self._any else self.lib.rc_decode
            h = None
            for tid in ids:
                h = np.ascontiguousarray(self.embd.rows_as_float(
                    np.asarray([tid], dtype=np.int64))[0], dtype=np.float32)
                rc = fn(ctypes.byref(self._c), h.ctypes.data, self.pos, None, None)
                if rc != 0:
                    raise RuntimeError(f"decode failed: {rc}")
                self.pos += 1               # h now holds the final residual
            last = h
        else:
            last = None
            for i in range(0, len(ids), CHUNK):
                part = ids[i:i + CHUNK]
                h = self.embd.rows_as_float(np.asarray(part, dtype=np.int64))
                for L in range(self.cfg.n_layer):
                    h = self._block(h, L, self.pos)
                self.pos += len(part)
                last = h[-1]
        out = _rms_norm(last[None, :], self._norm["output_norm"],
                        self.cfg.rms_eps)[0].astype(np.float32)
        return out / max(float(np.linalg.norm(out)), 1e-12)

    def _skip_logits(self, ids: list[int]) -> None:
        """Extend the cache without computing the vocabulary projection."""
        start, n = self.pos, len(ids)
        h = self.embd.rows_as_float(np.asarray(ids, dtype=np.int64))
        for L in range(self.cfg.n_layer):
            h = self._block(h, L, start)
        self.pos = start + n

    # -- several tokens in one pass (see revo.native.draft) ------------------
    def can_multi(self) -> bool:
        """Whether this model has a pass over several tokens at all: every
        architecture the core decodes on the processor, bar the ones with
        several streams (Qwen4). REVO_MULTI=0 says no."""
        if self._c is None or self._gpu is not None:
            return False
        if self._multi_ok is None:
            self._multi_ok = bool(
                os.environ.get("REVO_MULTI", "1") != "0"
                and (self.nemo or self.lib.rc_decode_k_ok(ctypes.byref(self._c))))
        return self._multi_ok

    def multi_max(self) -> int:
        """How many tokens one pass can take, the later ones to be accepted
        or taken back one by one. 1: this model has no such pass."""
        if not self.can_multi():
            return 1
        n = 8
        # what the core is told per position must hold for the whole pass
        if self.temp_beta and self.temp_floor:
            n = min(n, self.temp_floor - self.pos % self.temp_floor)
        if self.llama4:
            n = min(n, self.temp_len - (self.pos + 1) % self.temp_len)
        return max(1, n)

    def multi_pending(self) -> int:
        mp = self._multi
        return len(mp["tokens"]) - 1 - mp["done"] if mp else 0

    def multi_drop(self) -> None:
        """Forget the tokens decoded ahead. Their keys and values lie past
        the position and are written over; the running state they left is in
        spare copies that are simply not taken."""
        self._multi = None

    def _point_state(self) -> None:
        """The core holds addresses into the running state: renew them."""
        layers = self._c_keep[0]
        ri = 0
        for L, rec in enumerate(self._rec_layers):
            if rec:
                layers[L].conv_state = self.rconv[ri].ctypes.data
                layers[L].S = self.rS[ri].ctypes.data
                ri += 1

    def decode_multi(self, tokens: list[int]) -> np.ndarray:
        """tokens[0] at the current position and the rest after it, in one
        pass. Returns the scores after each, [len(tokens), n_vocab]. The
        model is left where forward([tokens[0]]) would leave it; the others
        are pending (multi_accept / multi_drop)."""
        K = len(tokens)
        self._multi = None
        if K == 1:
            return self._decode_one(int(tokens[0]))
        if K < 1 or K > self.multi_max():
            raise ValueError(f"cannot take {K} tokens in one pass")
        if self.pos + K > self.n_ctx:
            raise ValueError(f"the window of {self.n_ctx} tokens is full")
        self._head_tokens(tokens)
        if self.rec:
            while len(self._alt) < K - 1:
                self._alt.append((np.zeros_like(self.rconv), np.zeros_like(self.rS)))
        if not self.nemo:
            return self._decode_multi_any([int(t) for t in tokens])
        h = np.ascontiguousarray(self.embd.rows_as_float(
            np.asarray([int(t) for t in tokens], dtype=np.int64)), dtype=np.float32)
        logits = np.empty((K, self.out.rows), dtype=np.float32)
        hout = np.empty((K, self.cfg.hidden), dtype=np.float32)
        used = ctypes.c_int32(0)
        VP = ctypes.c_void_p
        sets = [(self.rconv, self.rS)] + self._alt[:K - 1] if self.rec else []
        cset = (VP * K)(*[a[0].ctypes.data for a in sets]) if sets else None
        sset = (VP * K)(*[a[1].ctypes.data for a in sets]) if sets else None
        rc = self.lib.rc_nemo_decode_k(ctypes.byref(self._c), K, h.ctypes.data, self.pos,
                                       logits.ctypes.data, hout.ctypes.data,
                                       sset, cset, ctypes.byref(used))
        if rc != 0:
            raise RuntimeError(f"rc_nemo_decode_k failed: {rc}")
        if self._drafter is not None:
            self._drafter.advance(int(tokens[0]), self.pos, hout[0])
        self.pos += 1
        self.experts_run += used.value // K
        self.tokens_run += 1
        self._multi = {"tokens": [int(t) for t in tokens], "hout": hout, "done": 0,
                       "used": [used.value // K] * K}
        return logits

    def _decode_multi_any(self, tokens: list[int]) -> np.ndarray:
        """decode_multi for the models rc_decode_any (or rc_decode) runs:
        what _decode_one does around the core, for each token."""
        K = len(tokens)
        h = np.ascontiguousarray(np.stack([self._embed_one(t) for t in tokens]),
                                 dtype=np.float32)
        logits = np.empty((K, self.out.rows), dtype=np.float32)
        used = (ctypes.c_int32 * K)()
        VP = ctypes.c_void_p
        sets = [(self.rconv, self.rS)] + self._alt[:K - 1] if self.rec else []
        cset = (VP * K)(*[a[0].ctypes.data for a in sets]) if sets else None
        sset = (VP * K)(*[a[1].ctypes.data for a in sets]) if sets else None
        self._set_position_scales()
        rc = self.lib.rc_decode_k(ctypes.byref(self._c), K, h.ctypes.data, self.pos,
                                  logits.ctypes.data, sset, cset, used)
        if rc != 0:
            raise RuntimeError(f"rc_decode_k failed: {rc}")
        if self.logit_scale:
            logits /= np.float32(self.logit_scale)
        if self.softcap:
            for j in range(K):            # row by row, as one token's scores are
                row = logits[j:j + 1]
                np.tanh(row / np.float32(self.softcap), out=row)
                row *= np.float32(self.softcap)
        if self._drafter is not None:
            self._drafter.advance(int(tokens[0]), self.pos, None)
        self.pos += 1
        self.experts_run += used[0]
        self.tokens_run += 1
        self._multi = {"tokens": list(tokens), "hout": [None] * K, "done": 0,
                       "used": list(used)}
        return logits

    def multi_accept(self) -> None:
        """The next pending token was the right one: take it. The running
        state it left becomes the model's by exchanging the arrays."""
        mp = self._multi
        if not mp or mp["done"] + 1 >= len(mp["tokens"]):
            raise ValueError("no token is pending")
        j = mp["done"] + 1
        if self.rec:
            (self.rconv, self.rS), self._alt[j - 1] = self._alt[j - 1], (self.rconv, self.rS)
            self._point_state()
        if self._drafter is not None:
            self._drafter.advance(mp["tokens"][j], self.pos, mp["hout"][j])
        if self._head_k:
            self._head_recent.append(int(mp["tokens"][j]))
        self.pos += 1
        self.experts_run += mp["used"][j]
        self.tokens_run += 1
        mp["done"] = j
        if j + 1 >= len(mp["tokens"]):
            self._multi = None

    def make_drafter(self, path=None, draft_model=None, lookup: bool = True,
                     threads: int = 0):
        """The drafter for this model, attached to it, or None when it can
        have none (self.draft_note says why). Up to two take turns, the one
        that costs nothing first:
          lookup        what followed the same tokens earlier in the conversation
          a draft model draft_model: a small model with the same tokenizer
          or a draft head   the one beside the model's file (path names one)
        self.draft_notes lists what was left out and why."""
        from . import draft
        self.draft_note = ""
        self.draft_notes = []
        if self._drafter is not None:
            return self._drafter
        if not self.can_multi():
            self.draft_note = ("this model has no pass that takes several tokens"
                               if self._gpu is None else "the model is running on the GPU")
            return None
        parts: list = []
        if lookup:
            parts.append(draft.LookupDrafter(self))
        if draft_model:
            try:
                parts.append(draft.small_model_drafter(self, draft_model, threads=threads))
            except (Unsupported, OSError, KeyError, ValueError, MemoryError) as e:
                self.draft_notes.append(f"the draft model cannot be used: {e}")
        if len(parts) < 2 and (path or self.file.arch in draft.DRAFT_ARCHS):
            path = path or draft.find_draft_file(self.file.paths[0])
            if path is None:
                self.draft_notes.append("no draft head beside the model")
            else:
                try:
                    parts.append(draft.MtpDrafter(self, path))
                except (Unsupported, OSError, KeyError, ValueError, MemoryError) as e:
                    self.draft_notes.append(f"the draft head cannot be used: {e}")
        self.draft_note = "; ".join(self.draft_notes)
        if not parts:
            return None
        d = parts[0] if len(parts) == 1 else draft.ChainDrafter(parts)
        self.attach_drafter(d)
        return d

    # -- the vocabulary head, only as much of it as the pick needs (head.h)
    def head_for(self, sampler, recent=()) -> bool:
        """The scores from now on are only for `sampler`, with `recent` the
        tokens it may penalise: words that cannot be among its best are left
        at a rough score. None: every score is wanted again. Used only where
        the pick comes out the same: a top-k of up to 64 (or the single best)
        and penalties that only ever push a token down. REVO_HEAD=0 turns it
        off, 1 keeps it on even where it was timed slower."""
        env = os.environ.get("REVO_HEAD", "")
        k = 0
        if sampler is not None and env != "0" and self._c is not None and self._gpu is None:
            k = 1 if sampler.temperature <= 1e-6 else sampler.top_k
            if not 1 <= k <= 64 or sampler.repeat_penalty < 1.0 or \
                    sampler.presence_penalty < 0 or not 0 < sampler.repeat_last_n <= 200:
                k = 0
        self._head_k, self._head_mode = k, int(env == "1")
        if not k:
            if self._head:
                self.lib.rc_head_want(self._head, 0, None, 0, 0)
            return False
        self.head_build()
        self._head_last = sampler.repeat_last_n
        self._head_recent = list(recent)[-self._head_last:]
        return bool(self._head)

    def head_build(self) -> None:
        """Make the sketch (a second or a few; one bit for each of the head's
        weights). Called when the model is loaded, so no reply waits for it."""
        if self._head is None and self._c is not None and self._gpu is None \
                and os.environ.get("REVO_HEAD", "") != "0":
            self._head = self.lib.rc_head_new(self.out.ctype, self.out.cptr, self.out.rows,
                                              self.out.cols) or 0
            self._c.head = self._head or None

    def _head_tokens(self, tokens) -> None:
        """These go through the model now, so they may be penalised next."""
        if not self._head or not self._head_k:
            return
        r = self._head_recent
        seen = np.asarray((r + [int(t) for t in tokens])[-(self._head_last + 8):], np.int32)
        self.lib.rc_head_want(self._head, self._head_k, seen.ctypes.data, seen.size,
                              self._head_mode)
        r.append(int(tokens[0]))          # the rest are guesses, added if they are taken
        del r[:-self._head_last]

    def head_stats(self) -> dict:
        o = np.zeros(5)
        self.lib.rc_head_stats(self._head or None, o.ctypes.data)
        return {"passes": int(o[0]), "rows": o[1] / o[0] if o[0] else 0.0,
                "slower": bool(o[2]), "full_ms": o[3], "sketch_ms": o[4]}

    def attach_drafter(self, d) -> None:
        """Tell `d` about every token from now on (None: stop)."""
        self._multi = None
        self._drafter = d
        if d is None:
            if self._c is not None:
                self._c.hout = None
            return
        if self.nemo and self._c is not None:
            self._hout = np.zeros(self.cfg.hidden, np.float32)
            self._c.hout = self._hout.ctypes.data
        d.unseen()                        # what the model holds now, it did not see

    def close(self) -> None:
        if getattr(self, "_drafter", None) is not None:
            self._c is not None and setattr(self._c, "hout", None)
            self._drafter.close()
            self._drafter = None
        if getattr(self, "_gpu", None) is not None:
            self._gpu.close()
            self._gpu = None
        if getattr(self, "_read_in_thread", None) is not None:
            self._read_in_stop.set()
            self._read_in_thread.join()
            self._read_in_thread = None
        if getattr(self, "_warm_thread", None) is not None:
            self._warm_stop.set()
            self._warm_thread.join()
            self._warm_thread = None
        if getattr(self, "_xc", None):
            self._c = None               # nothing may decode after this
            for x in self._xc:
                self.lib.rc_xc_free(x)
            self._xc = []
            for fid in getattr(self, "_xc_ids", {}).values():
                self.lib.rc_xc_close(fid)
            self._xc_ids = {}
        if getattr(self, "_head", None):
            if self._c is not None:
                self._c.head = None
            self.lib.rc_head_free(self._head)
        self._head, self._head_k = None, 0
        folder = getattr(self, "_cache_dir", None)
        if folder is not None:
            self.flush_cache()
            for k in self._CACHE_PARTS:
                if hasattr(self, k):
                    setattr(self, k, None)
            self._c = None
            self._cache_dir = None
            if getattr(self, "keep_cache_files", False):
                import gc
                gc.collect()                 # let go of the files, leave them there
            else:
                self._drop_cache_files(folder)
        self._mat.clear()
        self._exp.clear()
        self.embd = self.out = None
        try:
            self.file.close()
        except Exception:
            pass
