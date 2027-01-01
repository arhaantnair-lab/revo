"""Qwen model registry, quantisation ladder, and the memory/speed planner.

The planner is the brain of revo's "optimized for every PC" claim. Given a
HW profile it answers: which Qwen model, which quant, how many layers on the
GPU, how many MoE expert layers to leave on the CPU, how big a KV cache, and
what throughput to expect -- all from first principles (bytes touched per token
divided by memory bandwidth) rather than hardcoded presets.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from .hw import HW, CUDA, METAL, VULKAN, SYCL, ROCM, CPU


# Architectures revo's engine runs. Kept here (not imported from the engine)
# so planning never has to load the compiled core.
RUNNABLE_ARCH = ("qwen3", "qwen2", "qwen3moe", "gpt-oss", "llama", "qwen3next",
                 "qwen35", "qwen35moe", "granite", "glm-dsa", "deepseek2",
                 "glm4moe", "seed_oss", "mistral3", "gemma3", "phi3",
                 "llama4", "mistral4", "qwen4exp", "muse-glimmer", "nemochonk", "step35",
                 "deepseek41")
# Families whose files use an architecture the engine does not have yet, even
# though the registry files them under a runnable one. (Qwen3.8 Flash-Next
# is built like Qwen4 but has not been checked against its header.)
UNRUNNABLE_FAMILY = ("qwen3.8-next", "twil")

@dataclass
class ModelSpec:
    alias: str
    repo: str                   # HF GGUF repo
    params_b: float             # total params, billions
    active_b: float             # active params per token (== params_b if dense)
    layers: int
    attn_layers: int = 0        # layers that hold a KV cache (< layers on hybrids)
    n_experts: int = 0
    n_experts_used: int = 0
    hidden: int = 0
    n_head_kv: int = 0          # KV heads (GQA) -- drives KV cache size
    head_dim: int = 128
    moe_inter: int = 0          # moe_intermediate_size: one expert's FFN width
    shared_inter: int = 0       # shared_expert_intermediate_size, if any
    max_ctx: int = 262144
    capability: float = 50.0    # aggregate capability prior, 0-100 (see below)
    code_capability: float = 0.0  # 0 = same as `capability`
    kind: str = "chat"          # chat | coder | embed | draft
    family: str = "qwen3"
    experimental: bool = False
    custom: bool = False        # built from a file header; never auto-picked
    thinking: str = "hybrid"    # hybrid | always | never -- reasoning behaviour
    vision: bool = False        # a vision *specialist*: not picked for text work
    # From Qwen3.5 on, every model ships a projector and is multimodal, but the
    # text GGUF runs perfectly well on its own. Such a model must stay in the
    # normal text ranking -- excluding it the way a dedicated VL model is
    # excluded would rule out the whole generation.
    vision_optional: bool = False
    draft_repo: str = ""        # MTP head for speculative decoding, if any
    table_gb: float = 0.0       # a lookup table in its files that is never in memory
    arch: str = "qwen3"         # GGUF architecture id (general.architecture)
    disk_only_gb: float = 0.0   # part of every file that is only ever read from
                                # the drive a few rows at a time, so needs no RAM
    # Some repos publish several tunes of one model side by side, e.g.
    # TwIL-8B-Q4_K_M-balanced.gguf next to TwIL-8B-Q4_K_M-verbose.gguf. They
    # are different weights at the same quant, so picking between them is a
    # choice and not a size comparison: this substring selects one.
    variant: str = ""
    # Further repos publishing the same weights. The first-party repo is
    # authoritative but often ships only two or three quants; community
    # conversions add the small quants that let the model fit a smaller
    # machine. Quants are pooled across all of them.
    alt_repos: tuple = ()
    # Pre-training tokens in trillions, 0 when not known. Used only to raise
    # the safe quantisation floor: a model trained on more tokens per
    # parameter has less slack to give back. Left at 0 unless the figure is
    # actually published -- guessing here would move real planning decisions.
    train_tokens_t: float = 0.0
    notes: str = ""

    def __post_init__(self):
        if not self.attn_layers:
            self.attn_layers = self.layers

    @property
    def is_moe(self) -> bool:
        return self.n_experts > 0

    @property
    def sparsity(self) -> float:
        return self.active_b / self.params_b if self.params_b else 1.0

    def size_gb(self, quant: str) -> float:
        """Approximate on-disk / in-RAM size of the whole model at a quant."""
        return self.params_b * bits_per_weight(quant) / 8

    def active_gb(self, quant: str) -> float:
        """Bytes touched per decoded token -- what actually sets tokens/sec."""
        return self.active_b * bits_per_weight(quant) / 8

    def kv_gb(self, ctx: int, kq: str = "f16", vq: str = "f16") -> float:
        """KV cache footprint at a context length, honouring cache quantisation."""
        kvdim = max(1, self.n_head_kv) * self.head_dim
        bk = _cache_bits(kq) / 8
        bv = _cache_bits(vq) / 8
        return self.attn_layers * ctx * kvdim * (bk + bv) / 1e9


# Capability priors (0-100). These encode the published Qwen3 ordering --
# notably that Qwen3-30B-A3B-Instruct-2507 lands at or slightly above the dense
# Qwen3-32B on general evals despite activating only 3.3B params, and that
# Qwen3-Coder-30B-A3B leads on code while trailing slightly on general tasks.
# Using priors instead of log(params) matters: parameter count alone would
# rank a dense 14B above a 30B MoE that is both smarter AND 7x faster here.

# bits per weight, including the block overhead that k-quants carry
_QUANT_BPW = {
    "f32": 32.0, "f16": 16.0, "bf16": 16.0,
    "q8_0": 8.5,
    "q6_k": 6.56,
    "q5_k_m": 5.67, "q5_k_s": 5.52, "q5_0": 5.5, "q5_1": 6.0,
    "q4_k_m": 4.83, "q4_k_s": 4.57, "q4_1": 5.0, "q4_0": 4.55,
    "iq4_nl": 4.5, "iq4_xs": 4.25,
    "q3_k_l": 4.27, "q3_k_m": 3.91, "q3_k_s": 3.5,
    "iq3_m": 3.66, "iq3_s": 3.44, "iq3_xxs": 3.06,
    "q2_k_l": 3.35, "q2_k": 2.96,
    "iq2_m": 2.7, "iq2_s": 2.5, "iq2_xxs": 2.06,
    "iq1_m": 1.75,
}

# Preference ladder: best quality first. The planner walks *down* this list
# until the model fits the memory budget.
QUANT_LADDER = [
    "q8_0", "q6_k", "q5_k_m", "q4_k_m", "iq4_xs", "q4_0",
    "q3_k_m", "q3_k_s", "iq3_m", "iq3_xxs", "q2_k_l", "q2_k", "iq2_m",
]

# Below this, Qwen3 models degrade sharply; we warn instead of silently shipping
# a lobotomised model.
_RISKY_QUANTS = {"q2_k", "iq2_m", "iq2_s", "iq2_xxs", "iq1_m"}


def bits_per_weight(quant: str) -> float:
    return _QUANT_BPW.get(quant.lower().strip(), 4.83)


def _cache_bits(q: str) -> float:
    return {"f32": 32, "f16": 16, "bf16": 16, "q8_0": 8.5,
            "q5_1": 6, "q5_0": 5.5, "q4_1": 5, "q4_0": 4.5}.get(q.lower(), 16)


# ---------------------------------------------------------------------------
# the registry -- Qwen only, by request
# ---------------------------------------------------------------------------
REGISTRY: dict[str, ModelSpec] = {}


# Published pre-training token counts, in trillions, by model family.
# Qwen3's technical report states 36T; later Qwen generations are at least
# that, so 36 is used as a known lower bound rather than a guess upward.
# A family that is absent keeps 0.0, meaning "unknown": the quantisation
# floor then falls back to size alone instead of inventing a correction.
_FAMILY_TRAIN_TOKENS = {
    "qwen3": 36.0,
    "qwen3.5": 36.0,
    "qwen4": 36.0,
    "qwen3.8-next": 36.0,
}


def _add(*args, **kw) -> ModelSpec:
    m = ModelSpec(*args, **kw)
    if not m.train_tokens_t:
        m.train_tokens_t = _FAMILY_TRAIN_TOKENS.get(m.family, 0.0)
    REGISTRY[m.alias] = m
    return m


# --- Qwen3 dense ---------------------------------------------------------
_add("qwen3-0.6b", "unsloth/Qwen3-0.6B-GGUF", 0.75, 0.75, 28,
     hidden=1024, n_head_kv=8, max_ctx=40960, capability=26, kind="draft",
     notes="draft model for speculative decoding; also a usable autocomplete")
_add("qwen3-1.7b", "unsloth/Qwen3-1.7B-GGUF", 2.03, 2.03, 28,
     hidden=2048, n_head_kv=8, max_ctx=40960, capability=39,
     notes="fast tier: routing, summarisation, trivial turns")
_add("qwen3-4b", "unsloth/Qwen3-4B-Instruct-2507-GGUF", 4.02, 4.02, 36,
     hidden=2560, n_head_kv=8, max_ctx=262144, capability=57, thinking="never",
     notes="dense 4B, 256K native context - the low-RAM workhorse")
_add("qwen3-4b-thinking", "unsloth/Qwen3-4B-Thinking-2507-GGUF", 4.02, 4.02, 36,
     hidden=2560, n_head_kv=8, max_ctx=262144, capability=60, thinking="always",
     notes="4B tuned to reason before answering; slower per answer, smarter")
_add("qwen3-8b", "unsloth/Qwen3-8B-GGUF", 8.19, 8.19, 36,
     hidden=4096, n_head_kv=8, max_ctx=131072, capability=62)
_add("qwen3-14b", "unsloth/Qwen3-14B-GGUF", 14.8, 14.8, 40,
     hidden=5120, n_head_kv=8, max_ctx=131072, capability=67)
_add("qwen3-32b", "unsloth/Qwen3-32B-GGUF", 32.8, 32.8, 64,
     hidden=5120, n_head_kv=8, max_ctx=131072, capability=72,
     notes="dense 32B: best quality per GB, but every param is read per token")
_add("qwq-32b", "unsloth/QwQ-32B-GGUF", 32.8, 32.8, 64,
     hidden=5120, n_head_kv=8, max_ctx=131072, capability=73, thinking="always",
     notes="long-form reasoning specialist; expect many thinking tokens")

# --- Qwen3 MoE: the 30B-120B band ---------------------------------------
_add("qwen3-30b-a3b", "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF", 30.5, 3.3, 48,
     n_experts=128, n_experts_used=8, hidden=2048, n_head_kv=4, head_dim=128,
     max_ctx=262144, capability=74, thinking="never",
     notes="MoE 30B/3.3B active - the sweet spot for consumer hardware")
_add("qwen3-30b-a3b-thinking", "unsloth/Qwen3-30B-A3B-Thinking-2507-GGUF", 30.5, 3.3, 48,
     n_experts=128, n_experts_used=8, hidden=2048, n_head_kv=4, head_dim=128,
     max_ctx=262144, capability=77, thinking="always",
     notes="same cost per token as 30b-a3b, trades latency for accuracy")
_add("qwen3-30b-a3b-base", "unsloth/Qwen3-30B-A3B-GGUF", 30.5, 3.3, 48,
     n_experts=128, n_experts_used=8, hidden=2048, n_head_kv=4, head_dim=128,
     max_ctx=131072, capability=70,
     notes="original (pre-2507) hybrid-thinking release")
_add("qwen3-coder-30b-a3b", "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF", 30.5, 3.3, 48,
     n_experts=128, n_experts_used=8, hidden=2048, n_head_kv=4, head_dim=128,
     max_ctx=262144, capability=71, code_capability=78, kind="coder", thinking="never",
     notes="MoE coder, tuned for tool calling and repo-scale edits")
# ---------------------------------------------------------------------------
# Qwen3.5 and Qwen4: hybrid linear attention
# ---------------------------------------------------------------------------
# Every model in this generation sets full_attention_interval=4, so only one
# layer in four keeps a KV cache (verified from each config.json). That makes
# long context roughly 4x cheaper in memory than the Qwen3 dense/MoE tier,
# which is why these outrank their predecessors at equal size here.
#
# head_dim is 256 (not 128) and n_head_kv is 2 on most of them, so the KV
# arithmetic differs from Qwen3 -- the numbers below are read from the
# published configs, not inferred.
#
# capability values are PRIORS, not measured scores: same-size successors are
# assumed better than the Qwen3 entries above, spaced to keep the ordering
# sane. `revo bench` measures speed; it cannot measure quality, so if a prior
# is wrong the fix is to pass --model explicitly.
_add("qwen3.5-0.8b", "unsloth/Qwen3.5-0.8B-GGUF", 0.87, 0.87, 24,
     attn_layers=6, hidden=1024, n_head_kv=2, head_dim=256,
     max_ctx=262144, capability=32, family="qwen3.5", vision_optional=True,
     notes="tiny but hybrid-attention: long context on almost any machine")
_add("qwen3.5-2b", "unsloth/Qwen3.5-2B-GGUF", 2.27, 2.27, 24,
     attn_layers=6, hidden=2048, n_head_kv=2, head_dim=256,
     max_ctx=262144, capability=46, family="qwen3.5", vision_optional=True,
     notes="replaces qwen3-1.7b; same class of machine, better at everything")
_add("qwen3.5-4b", "unsloth/Qwen3.5-4B-GGUF", 4.66, 4.66, 32,
     attn_layers=8, hidden=2560, n_head_kv=4, head_dim=256,
     max_ctx=262144, capability=62, family="qwen3.5", vision_optional=True,
     notes="strong small dense model, good on an iGPU laptop")
_add("qwen3.5-9b", "unsloth/Qwen3.5-9B-GGUF", 9.65, 9.65, 32,
     attn_layers=8, hidden=4096, n_head_kv=4, head_dim=256,
     max_ctx=262144, capability=70, family="qwen3.5", vision_optional=True,
     notes="dense 9B; pick it over the 35B MoE only when RAM is tight")
_add("qwen3.5-27b", "unsloth/Qwen3.5-27B-GGUF", 27.78, 27.78, 64,
     attn_layers=16, hidden=5120, n_head_kv=4, head_dim=256,
     max_ctx=262144, capability=78, family="qwen3.5", vision_optional=True,
     notes="dense 27B: highest quality per parameter, but decode reads it all")
_add("qwen3.5-35b-a3b", "unsloth/Qwen3.5-35B-A3B-GGUF", 35.95, 3.0, 40,
     attn_layers=10, n_experts=256, n_experts_used=8, moe_inter=512, shared_inter=512, hidden=2048,
     n_head_kv=2, head_dim=256, max_ctx=262144, capability=80,
     family="qwen3.5", vision_optional=True,
     notes="the consumer sweet spot: 36B of knowledge, 3B read per token, "
           "and a KV cache 5x smaller than qwen3-30b-a3b")
_add("qwen3.5-122b-a10b", "unsloth/Qwen3.5-122B-A10B-GGUF", 125.09, 10.0, 48,
     attn_layers=12, n_experts=256, n_experts_used=8, moe_inter=1024, shared_inter=1024, hidden=3072,
     n_head_kv=2, head_dim=256, max_ctx=262144, capability=88,
     family="qwen3.5", vision_optional=True,
     notes="frontier-class on a 64 GB workstation at ~32 GB in iq1_m")
_add("qwen3.5-397b-a17b", "unsloth/Qwen3.5-397B-A17B-GGUF", 403.40, 17.0, 60,
     attn_layers=15, n_experts=512, n_experts_used=10, moe_inter=1024, shared_inter=1024, hidden=4096,
     n_head_kv=2, head_dim=256, max_ctx=262144, capability=93,
     family="qwen3.5", vision_optional=True,
     notes="datacenter tier; needs ~100 GB even at 2 bits")
_add("qwen4-35b-a3b", "unsloth/Qwen4-35B-A3B-GGUF", 56.82, 3.0, 40,
     attn_layers=10, n_experts=256, n_experts_used=8, moe_inter=512, shared_inter=512, hidden=2048,
     n_head_kv=2, head_dim=256, max_ctx=2048, capability=84,
     family="qwen4", vision_optional=True, arch="qwen4exp", disk_only_gb=11.52,
     draft_repo="unsloth/Qwen4-35B-A3B-GGUF",
     notes="newest generation. 20B of its 57B are a table of n-gram "
           "embeddings in a second 11.5 GB file, read from the SSD 16 rows "
           "a token and never loaded. revo runs it in a 2,048-token window "
           "for now (the model's own is 1M: the part that picks which "
           "earlier tokens to look at beyond 2,048 is not built)")
_add("qwen3.8-flash-next", "unsloth/Qwen3.8-Flash-Next-GGUF", 180.0, 5.0, 48,
     attn_layers=12, n_experts=512, n_experts_used=10, moe_inter=640, shared_inter=640, hidden=2560,
     n_head_kv=2, head_dim=256, max_ctx=262144, capability=86,
     family="qwen3.8-next", vision_optional=True,
     draft_repo="unsloth/Qwen3.8-Flash-Next-GGUF",
     notes="180B total but only ~5B active, plus an MTP head: very fast for "
           "its class, though it needs ~62 GB at the smallest quant")
_add("qwen3-coder-next", "unsloth/Qwen3-Coder-Next-GGUF", 79.67, 3.5, 48,
     attn_layers=12, n_experts=512, n_experts_used=10, moe_inter=512, shared_inter=512, hidden=2048,
     n_head_kv=2, head_dim=256, max_ctx=262144, capability=84,
     code_capability=90, kind="coder", family="qwen3.5", thinking="never",
     notes="current best local coding model; ~18 GB at the smallest quant")

_add("qwen3-next-80b-a3b", "unsloth/Qwen3-Next-80B-A3B-Instruct-GGUF", 80.0, 3.0, 48,
     attn_layers=12, n_experts=512, n_experts_used=10, moe_inter=512, shared_inter=512, hidden=2048,
     n_head_kv=2, head_dim=256, max_ctx=262144, capability=79, thinking="never",
     experimental=True,
     # the only repo with a file under 20 GB (iq1_s, 16.6 GB)
     alt_repos=("bartowski/Qwen_Qwen3-Next-80B-A3B-Instruct-GGUF",),
     notes="80B/3B active, hybrid Gated-DeltaNet: only 12 of 48 layers hold KV, "
           "so long context is 4x cheaper than its size suggests")
_add("qwen3-next-80b-a3b-thinking", "unsloth/Qwen3-Next-80B-A3B-Thinking-GGUF", 80.0, 3.0, 48,
     attn_layers=12, n_experts=512, n_experts_used=10, hidden=2048,
     n_head_kv=2, head_dim=256, max_ctx=262144, capability=82, thinking="always",
     experimental=True, notes="reasoning variant of next-80b")

# --- beyond 120B: workstation / server hosts ----------------------------
_add("qwen3-235b-a22b", "unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", 235.0, 22.0, 94,
     n_experts=128, n_experts_used=8, hidden=4096, n_head_kv=4, head_dim=128,
     max_ctx=262144, capability=85, thinking="never",
     notes="needs ~90 GB at Q2 / ~140 GB at Q4")
_add("qwen3-235b-a22b-thinking", "unsloth/Qwen3-235B-A22B-Thinking-2507-GGUF", 235.0, 22.0, 94,
     n_experts=128, n_experts_used=8, hidden=4096, n_head_kv=4, head_dim=128,
     max_ctx=262144, capability=88, thinking="always")
_add("qwen3-coder-480b-a35b", "unsloth/Qwen3-Coder-480B-A35B-Instruct-GGUF", 480.0, 35.0, 62,
     n_experts=160, n_experts_used=8, hidden=6144, n_head_kv=8, head_dim=128,
     max_ctx=262144, capability=87, code_capability=91, kind="coder", thinking="never",
     notes="frontier-class coder; multi-GPU or 256 GB+ host only")

# GLM-5.2: 744B in total, about 40B used per token (8 of 256 experts a layer).
# Runs on revo's engine through the "glm-dsa" layer type. Two limits, both
# stated in the note: the context stops at 2,048 tokens because the model's
# long-context token picker is not built, and nobody has run revo on the real
# weights yet -- the layer is checked against the reference maths on a small
# synthetic model only.
_add("glm-5.2", "unsloth/GLM-5.2-GGUF", 744.0, 40.0, 78,
     n_experts=256, n_experts_used=8, hidden=6144, n_head_kv=1, head_dim=576,
     moe_inter=2048, shared_inter=2048, max_ctx=2048, capability=93,
     family="glm5", arch="glm-dsa", experimental=True,
     notes="744B, ~40B active per token. 217 GB at the smallest size; context "
           "limited to 2,048 tokens here; untested on the real weights")

# --- Qwen3-VL (vision) ---------------------------------------------------
_add("qwen3-vl-8b", "unsloth/Qwen3-VL-8B-Instruct-GGUF", 8.19, 8.19, 36,
     hidden=4096, n_head_kv=8, max_ctx=262144, capability=62, vision=True,
     notes="reads images; needs the mmproj projector file")
_add("qwen3-vl-30b-a3b", "unsloth/Qwen3-VL-30B-A3B-Instruct-GGUF", 30.5, 3.3, 48,
     n_experts=128, n_experts_used=8, hidden=2048, n_head_kv=4, head_dim=128,
     max_ctx=262144, capability=73, vision=True,
     notes="MoE vision model: screenshots and diagrams at 3.3B active cost")
_add("qwen3-vl-32b", "unsloth/Qwen3-VL-32B-Instruct-GGUF", 32.8, 32.8, 64,
     hidden=5120, n_head_kv=8, max_ctx=262144, capability=72, vision=True)

# --- Qwen2.5-Coder: fill-in-the-middle, small and fast -------------------
_add("qwen2.5-coder-1.5b", "unsloth/Qwen2.5-Coder-1.5B-Instruct-GGUF", 1.54, 1.54, 28,
     hidden=1536, n_head_kv=2, max_ctx=32768, capability=32, code_capability=42,
     kind="coder", family="qwen2.5", thinking="never",
     notes="FIM-capable; good inline-completion tier")
_add("qwen2.5-coder-3b", "unsloth/Qwen2.5-Coder-3B-Instruct-GGUF", 3.09, 3.09, 36,
     hidden=2048, n_head_kv=2, max_ctx=32768, capability=40, code_capability=50,
     kind="coder", family="qwen2.5", thinking="never")
_add("qwen2.5-coder-7b", "unsloth/Qwen2.5-Coder-7B-Instruct-GGUF", 7.62, 7.62, 28,
     hidden=3584, n_head_kv=4, max_ctx=131072, capability=50, code_capability=61,
     kind="coder", family="qwen2.5", thinking="never")
_add("qwen2.5-coder-14b", "unsloth/Qwen2.5-Coder-14B-Instruct-GGUF", 14.7, 14.7, 48,
     hidden=5120, n_head_kv=8, max_ctx=131072, capability=58, code_capability=68,
     kind="coder", family="qwen2.5", thinking="never")
_add("qwen2.5-coder-32b", "unsloth/Qwen2.5-Coder-32B-Instruct-GGUF", 32.8, 32.8, 64,
     hidden=5120, n_head_kv=8, max_ctx=131072, capability=64, code_capability=74,
     kind="coder", family="qwen2.5", thinking="never")

# --- embeddings (for the retrieval half of infinite context) -------------
# ---------------------------------------------------------------------------
# Non-Qwen models
# ---------------------------------------------------------------------------
# revo started Qwen-only so that one tokenizer and one chat template covered
# everything. Anything added here has to carry its own `family`, which keeps it
# out of cross-family speculative decoding: a draft model from another family
# has a different vocabulary, so its token ids would mean something else.
#
# TwIL-8B is a Granite-4.2 derivative (GraniteForCausalLM, model_type
# "granite"), published in GGUF as the `granite` architecture.
# Specs below are read from its published config.json: 40 layers, hidden 4096,
# 32 query heads over 8 KV heads, head_dim 128, 100,352-token vocabulary,
# 131,072 context.
#
# The capability figures are PRIORS, like every other entry here, and this one
# is less grounded than the Qwen ones: the model postdates anything measured,
# so it is placed just above qwen3-8b on the strength of its stated focus
# (reasoning, math, code, GRPO-tuned) without claiming more.
_TWIL_SPECS = dict(
    layers=40, attn_layers=40, hidden=4096, n_head_kv=8, head_dim=128,
    max_ctx=131072, family="twil", arch="granite", thinking="never",
    capability=66, code_capability=68,
)
# The community conversions are built from this repo's root weights, which are
# the *balanced* tune (model-balanced.safetensors); the verbose tune lives in
# verbose/. So only the balanced alias may pool them -- serving balanced
# weights under the verbose alias would be the wrong model.
_add("twil-8b", "webAI-Official/TwIL-8B", 8.79, 8.79,
     variant="balanced", **_TWIL_SPECS,
     alt_repos=("mradermacher/TwIL-8B-GGUF", "mradermacher/TwIL-8B-i1-GGUF"),
     notes="Granite-4.2 derivative, Apache-2.0. The 'balanced' tune: concise "
           "answers, which is what an agent loop wants. The first-party repo "
           "publishes q4_k_m only, so the smaller quants that fit an 8 GB "
           "machine come from community conversions of the same weights")
_add("twil-8b-verbose", "webAI-Official/TwIL-8B", 8.79, 8.79,
     variant="verbose", **_TWIL_SPECS,
     notes="the 'verbose' tune of twil-8b: longer, more explicit reasoning, at "
           "the cost of more tokens per answer. Only the first-party quants "
           "exist for it (q4_k_m, q8_0, f16)")

_add("qwen3-embed-0.6b", "Qwen/Qwen3-Embedding-0.6B-GGUF", 0.6, 0.6, 28,
     hidden=1024, n_head_kv=8, max_ctx=32768, kind="embed", capability=0,
     notes="1024-dim embeddings; the default retrieval model")
_add("qwen3-embed-4b", "Qwen/Qwen3-Embedding-4B-GGUF", 4.02, 4.02, 36,
     hidden=2560, n_head_kv=8, max_ctx=32768, kind="embed", capability=0,
     notes="2560-dim; better recall on large corpora")
_add("qwen3-embed-8b", "Qwen/Qwen3-Embedding-8B-GGUF", 8.19, 8.19, 36,
     hidden=4096, n_head_kv=8, max_ctx=32768, kind="embed", capability=0)

ALIASES = {
    # size shorthands
    "0.6b": "qwen3-0.6b", "1.7b": "qwen3-1.7b", "4b": "qwen3-4b",
    "8b": "qwen3-8b", "14b": "qwen3-14b", "32b": "qwen3-32b",
    # new generation first: a bare size or nickname should mean the current
    # model, not the one it replaced
    "35b": "qwen3.5-35b-a3b",
    "qwen3.5": "qwen3.5-35b-a3b",
    "3.5": "qwen3.5-35b-a3b",
    "qwen4": "qwen4-35b-a3b",
    "q4": "qwen4-35b-a3b",
    "122b": "qwen3.5-122b-a10b",
    "397b": "qwen3.5-397b-a17b",
    "flash-next": "qwen3.8-flash-next",
    "coder-next": "qwen3-coder-next",
    "9b": "qwen3.5-9b",
    "27b": "qwen3.5-27b",
    "2b": "qwen3.5-2b",
    "0.8b": "qwen3.5-0.8b",
    "twil": "twil-8b",
    "twil8b": "twil-8b",
    "30b": "qwen3-30b-a3b", "80b": "qwen3-next-80b-a3b",
    "235b": "qwen3-235b-a22b", "480b": "qwen3-coder-480b-a35b",
    # role shorthands
    "moe": "qwen3-30b-a3b", "a3b": "qwen3-30b-a3b", "default": "qwen3-30b-a3b",
    "coder": "qwen3-coder-30b-a3b", "code": "qwen3-coder-30b-a3b",
    "flash": "qwen3-coder-30b-a3b", "30b-coder": "qwen3-coder-30b-a3b",
    "next": "qwen3-next-80b-a3b", "80b-next": "qwen3-next-80b-a3b",
    "think": "qwen3-30b-a3b-thinking", "thinking": "qwen3-30b-a3b-thinking",
    "reason": "qwq-32b", "qwq": "qwq-32b",
    "draft": "qwen3-0.6b", "tiny": "qwen3-0.6b", "fast": "qwen3-1.7b",
    "embed": "qwen3-embed-0.6b", "embedding": "qwen3-embed-0.6b",
    "vl": "qwen3-vl-30b-a3b", "vision": "qwen3-vl-30b-a3b",
    "big": "qwen3-235b-a22b", "huge": "qwen3-coder-480b-a35b",
    "glm": "glm-5.2", "glm5": "glm-5.2", "glm-5": "glm-5.2", "744b": "glm-5.2",
}


def resolve(name: str) -> ModelSpec:
    key = (name or "").lower().strip()
    key = ALIASES.get(key, key)
    if key in REGISTRY:
        return REGISTRY[key]
    # fuzzy: let "qwen3-30b-a3b-instruct-2507" or "Qwen3 30B A3B" work
    norm = re.sub(r"[^a-z0-9]", "", key)
    for k, spec in REGISTRY.items():
        if re.sub(r"[^a-z0-9]", "", k) in norm or norm in re.sub(r"[^a-z0-9]", "", k):
            return spec
    raise KeyError(f"unknown model {name!r}; try: {', '.join(sorted(REGISTRY))}")


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------
@dataclass
class Plan:
    model: ModelSpec
    quant: str
    ctx: int
    n_gpu_layers: int
    n_cpu_moe: int                  # MoE layers whose experts stay in system RAM
    threads: int
    threads_batch: int
    batch: int
    ubatch: int
    cache_type_k: str
    cache_type_v: str
    flash_attn: bool
    mlock: bool
    no_mmap: bool
    backend: str
    draft: Optional[ModelSpec] = None
    draft_quant: str = "q4_k_m"
    gguf: object = None            # hub.GGUFFile when resolved online/cached
    weights_gb: float = 0.0
    kv_gb: float = 0.0
    total_gb: float = 0.0
    predicted_tps: float = 0.0
    predicted_tps_max: float = 0.0   # experts from the drive: when every pick is in memory
    efficiency: float = 0.65
    warnings: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    placement: object = None
    tensor_split: str = ""

    def describe(self) -> str:
        m = self.model
        out = [
            f"model        {m.alias}  ({m.params_b:g}B"
            + (f", {m.active_b:g}B active, {m.n_experts_used}/{m.n_experts} experts" if m.is_moe else " dense")
            + ")",
            f"quant        {self.quant}   ({self.weights_gb:.1f} GB weights)",
            f"context      {self.ctx:,} tokens   (KV {self.kv_gb:.1f} GB "
            f"@ k={self.cache_type_k}/v={self.cache_type_v})",
            f"memory       {self.total_gb:.1f} GB total",
            f"backend      {self.backend}",
            f"gpu layers   {self.n_gpu_layers}"
            + (f"   cpu-moe layers {self.n_cpu_moe}" if m.is_moe else ""),
            f"threads      {self.threads} (batch {self.threads_batch})   "
            f"batch {self.batch}/{self.ubatch}",
            f"flash-attn   {'on' if self.flash_attn else 'off'}   "
            f"mlock {'on' if self.mlock else 'off'}   mmap {'off' if self.no_mmap else 'on'}",
        ]
        if self.draft:
            out.append(f"draft model  {self.draft.alias} @ {self.draft_quant}  (speculative decoding)")
        pl = self.placement
        if pl is not None:
            tiers = []
            if pl.vram_gb > 0.01:
                tiers.append(f"{pl.vram_gb:.1f} GB VRAM")
            if pl.ram_gb > 0.01:
                tiers.append(f"{pl.ram_gb:.1f} GB RAM")
            if pl.disk_gb > 0.01:
                tiers.append(f"{pl.disk_gb:.1f} GB paged from disk")
            if tiers:
                out.append("placement    " + " + ".join(tiers))
            ptb = pl.per_token_vram_gb + pl.per_token_ram_gb + pl.per_token_disk_gb
            out.append(f"per token    {ptb*1000:.0f} MB read "
                       f"({self.model.sparsity:.0%} of weights)")
        if self.predicted_tps_max > 0:
            out.append(f"predicted    {self.predicted_tps:.0f} to "
                       f"{self.predicted_tps_max:.0f} tok/s decode (experts partly "
                       f"from the drive)")
        else:
            out.append(f"predicted    ~{self.predicted_tps:.0f} tok/s decode "
                       f"(bandwidth-bound, {self.efficiency:.0%} of peak)")
        if self.model.thinking == "always":
            out.append(f"             reasoning model: expect ~3x more tokens per answer, "
                       f"so ~{self.predicted_tps/3:.0f} tok/s of visible output")
        for r in self.reasons:
            out.append(f"  . {r}")
        for w in self.warnings:
            out.append(f"  ! {w}")
        return "\n".join(out)


def _ctx_ladder(mx: int) -> list[int]:
    out, c = [], 1024
    while c <= mx:
        out.append(c)
        c *= 2
    return out


def available_quants(spec: ModelSpec, offline: bool = False):
    """Real GGUF variants with real byte sizes, or [] if unreachable.

    Pools the first-party repo with any alt_repos, keeping the first-party
    file whenever both publish the same quant, and filters to the model's
    variant if its repo holds more than one.
    """
    if offline:
        return []
    from . import hub
    out: dict = {}
    for repo in (spec.repo,) + tuple(spec.alt_repos):
        try:
            files = hub.list_ggufs(repo, variant=spec.variant)
        except Exception:
            continue
        for f in files:
            # The first repo listed is first-party; a mirror never displaces it
            if f.quant not in out:
                out[f.quant] = f
    return sorted(out.values(), key=lambda f: -f.size)


def pick_quant(spec: ModelSpec, budget_gb: float, want: str = "",
               reserve_kv_gb: float = 1.0, offline: bool = False,
               spill_factor: float = 1.0):
    """Simple quant pick (kept for callers that do not need a full plan)."""
    from . import hub
    files = available_quants(spec, offline=offline)
    allowance = budget_gb * spill_factor - reserve_kv_gb
    if files:
        if want:
            f = hub.best_fit(files, 1e9, want=want)
            if f:
                return f.quant, f.size_gb, f
        f = hub.best_fit(files, allowance)
        if f:
            return f.quant, f.size_gb, f
        pool = [x for x in files if x.quant not in hub.SERVING_EXCLUDED] or files
        sm = min(pool, key=lambda x: x.size)
        return sm.quant, sm.size_gb, sm
    if want:
        return want.lower(), spec.size_gb(want), None
    for q in QUANT_LADDER:
        if spec.size_gb(q) <= allowance:
            return q, spec.size_gb(q), None
    return "iq2_m", spec.size_gb("iq2_m"), None


# ---------------------------------------------------------------------------
# memory tiers
# ---------------------------------------------------------------------------
@dataclass
class Placement:
    """Where the bytes end up, and what that costs per token."""
    vram_gb: float = 0.0        # weights resident in GPU memory
    ram_gb: float = 0.0         # weights resident in system RAM
    disk_gb: float = 0.0        # weights that must be paged from storage
    kv_in_vram: bool = False
    n_gpu_layers: int = 0
    n_cpu_moe: int = 0
    per_token_vram_gb: float = 0.0
    per_token_ram_gb: float = 0.0
    per_token_disk_gb: float = 0.0
    notes: list = field(default_factory=list)


def _expert_fraction(spec: ModelSpec) -> float:
    """Share of total weights held by expert FFNs.

    Everything else -- attention, norms, router, embeddings -- is read on every
    token regardless of routing, so the split decides what --n-cpu-moe buys.
    """
    if not spec.is_moe:
        return 0.0

    # Exact arithmetic where the published config gives the FFN widths. An
    # expert is three matrices (gate, up, down), each hidden x moe_inter:
    if spec.moe_inter and spec.hidden and spec.layers:
        per_layer = spec.n_experts * 3 * spec.hidden * spec.moe_inter
        if spec.shared_inter:
            per_layer += 3 * spec.hidden * spec.shared_inter
        expert_b = per_layer * spec.layers / 1e9
        if 0.0 < expert_b < spec.params_b:
            return round(max(0.40, min(0.97, expert_b / spec.params_b)), 4)

    # Otherwise fall back to an estimate from active/total: everything that is
    # not an expert is read on every token regardless of routing.
    non_expert_b = min(spec.active_b * 0.55, spec.params_b * 0.18)
    return round(max(0.60, min(0.95, 1.0 - non_expert_b / spec.params_b)), 4)


def _place(hw: HW, spec: ModelSpec, weights_gb: float, kv_gb: float,
           ram_budget_gb: float) -> Placement:
    """Decide the offload split and the per-token byte traffic it implies."""
    pl = Placement()
    L = max(1, spec.layers)
    ef = _expert_fraction(spec)
    expert_gb = weights_gb * ef
    non_expert_gb = weights_gb - expert_gb
    # Bytes actually read per decoded token. The split between "read always"
    # and "read if routed" is what decides the offload, but its *total* has to
    # agree with the model's published active parameter count.
    active_expert_gb = expert_gb * (spec.n_experts_used / max(1, spec.n_experts)) \
        if spec.is_moe else 0.0
    active_dense_gb = non_expert_gb if spec.is_moe else weights_gb

    if spec.is_moe and spec.active_b > 0:
        # Treating every non-expert parameter as read per token over-counts the
        # token embedding matrix: it holds vocab x hidden parameters but a
        # single token reads one row. That matters now -- Qwen3.5/Qwen4 have a
        # 248,320-token vocabulary, so the embeddings alone are ~1B params, and
        # counting them in full made qwen3.5-35b-a3b look like 1500 MB per
        # token against its true ~885 MB.
        #
        # active_b is exactly "parameters read per token", so rescale the two
        # buckets to match it and keep their ratio.
        bpw = (weights_gb * 8) / max(spec.params_b, 1e-9)
        want = spec.active_b * bpw / 8
        have = active_dense_gb + active_expert_gb
        if have > 0 and want > 0:
            k = want / have
            active_dense_gb *= k
            active_expert_gb *= k

    gpus = hw.compute_gpus
    if hw.backend == CPU or not gpus:
        pl.n_gpu_layers = 0
        resident = min(weights_gb, ram_budget_gb)
        pl.ram_gb = resident
        pl.disk_gb = max(0.0, weights_gb - resident)
        frac_disk = pl.disk_gb / max(1e-9, weights_gb)
        tot = active_dense_gb + active_expert_gb
        pl.per_token_ram_gb = tot * (1 - frac_disk)
        pl.per_token_disk_gb = tot * frac_disk
        # Say which kind of CPU-only machine this is. A box with no GPU and a
        # box whose GPU was deliberately passed over are both "everything in
        # RAM", but only one of them needs explaining -- and that explanation
        # is the measurement that demoted the device in the first place.
        idle = next((g for g in hw.gpus
                     if g.compute_class == "weak" and g.shared_memory), None)
        if idle is not None:
            pl.notes.append(
                f"{idle.name} is a low-compute iGPU on shared memory, so revo "
                f"runs on the CPU and keeps every layer in system RAM "
                f"(measured ~1.5x faster decode than partial offload).")
        else:
            pl.notes.append("CPU backend: everything in system RAM")
        return pl

    if hw.apple_silicon:
        # Unified memory: one pool, GPU-speed access, no copies at all.
        pl.n_gpu_layers = 999
        pl.kv_in_vram = True
        resident = min(weights_gb, ram_budget_gb)
        pl.vram_gb = resident
        pl.disk_gb = max(0.0, weights_gb - resident)
        frac_disk = pl.disk_gb / max(1e-9, weights_gb)
        tot = active_dense_gb + active_expert_gb
        pl.per_token_vram_gb = tot * (1 - frac_disk)
        pl.per_token_disk_gb = tot * frac_disk
        pl.notes.append("Metal unified memory: all layers on GPU, zero host copies")
        return pl

    g0 = gpus[0]
    if g0.shared_memory:
        if g0.compute_class == "weak":
            # Measured, not assumed: a low-compute iGPU makes decode *slower*.
            # It adds no bandwidth (same DRAM, same bus) and a split model pays
            # a device sync every layer, costing more than its compute saves.
            # On an i5-12450H / Intel UHD / Vulkan, a dense 1.7B decoded at
            # 19.0 tok/s with 18 of 28 layers offloaded and 27.9 tok/s with
            # none -- the GPU was 1.47x slower. Prefill is ~20% better on the
            # iGPU, but a chat turn generates far more tokens than it reads.
            pl.n_gpu_layers = 0
            pl.n_cpu_moe = 0
            resident = min(weights_gb, ram_budget_gb)
            pl.ram_gb = resident
            pl.disk_gb = max(0.0, weights_gb - resident)
            frac_disk = pl.disk_gb / max(1e-9, weights_gb)
            tot = active_dense_gb + active_expert_gb
            pl.per_token_ram_gb = tot * (1 - frac_disk)
            pl.per_token_disk_gb = tot * frac_disk
            pl.notes.append(
                f"{g0.name} is a low-compute iGPU on shared memory: every "
                f"layer stays on the CPU (measured ~1.5x faster decode than "
                f"partial offload).")
            return pl

        # A stronger iGPU has enough compute to earn the sync cost.
        # The "VRAM" carve-out is still the same DRAM at the same bandwidth,
        # so experts gain nothing by moving there and often fail to allocate.
        pl.n_gpu_layers = 999
        pl.n_cpu_moe = L if spec.is_moe else 0
        resident = min(weights_gb, ram_budget_gb)
        pl.ram_gb = resident
        pl.disk_gb = max(0.0, weights_gb - resident)
        frac_disk = pl.disk_gb / max(1e-9, weights_gb)
        tot = active_dense_gb + active_expert_gb
        pl.per_token_ram_gb = tot * (1 - frac_disk)
        pl.per_token_disk_gb = tot * frac_disk
        if spec.is_moe:
            pl.notes.append(
                "iGPU: attention/router on the GPU for prefill, experts in RAM "
                "(same bus, so offloading them would buy nothing)")
        else:
            # dense on an iGPU: only as many layers as the carve-out holds
            cap = max(0.0, hw.vram_mb / 1024 - 0.6)
            pl.n_gpu_layers = max(0, min(L, int(cap / max(1e-9, weights_gb / L))))
            pl.notes.append(f"iGPU: {pl.n_gpu_layers}/{L} layers offloaded for prefill")
        return pl

    # ---- discrete GPU(s) -------------------------------------------
    usable = hw.vram_mb / 1024 * 0.93        # driver + fragmentation headroom
    pl.n_gpu_layers = 999

    if kv_gb <= usable * 0.8:
        pl.kv_in_vram = True
        usable -= kv_gb
    else:
        pl.notes.append(f"KV cache ({kv_gb:.1f} GB) stays in host RAM")

    if weights_gb <= usable:
        pl.vram_gb = weights_gb
        pl.per_token_vram_gb = active_dense_gb + active_expert_gb
        pl.notes.append(f"entire model resident in {hw.vram_mb/1024:.0f} GB VRAM"
                        + (f" across {len(gpus)} GPUs" if len(gpus) > 1 else ""))
        return pl

    if spec.is_moe:
        # Keep all non-expert tensors plus as many whole expert layers as fit.
        room = usable - min(non_expert_gb, usable)
        per_layer_experts = expert_gb / L
        gpu_expert_layers = max(0, min(L, int(room / max(1e-9, per_layer_experts))))
        pl.n_cpu_moe = L - gpu_expert_layers
        pl.vram_gb = min(usable, non_expert_gb + gpu_expert_layers * per_layer_experts)
        rest = weights_gb - pl.vram_gb
        pl.ram_gb = min(rest, ram_budget_gb)
        pl.disk_gb = max(0.0, rest - pl.ram_gb)

        gpu_share = gpu_expert_layers / L
        pl.per_token_vram_gb = active_dense_gb + active_expert_gb * gpu_share
        ram_part = active_expert_gb * (1 - gpu_share)
        d = pl.disk_gb / max(1e-9, rest) if rest > 0 else 0.0
        pl.per_token_ram_gb = ram_part * (1 - d)
        pl.per_token_disk_gb = ram_part * d
        pl.notes.append(
            f"MoE split: all attention/router + experts of {gpu_expert_layers}/{L} layers "
            f"in VRAM, experts of {pl.n_cpu_moe} layers in RAM (--n-cpu-moe {pl.n_cpu_moe})")
        return pl

    # dense, does not fit: classic layer offload
    per_layer = weights_gb / L
    n = max(0, min(L, int(usable / max(1e-9, per_layer))))
    pl.n_gpu_layers = n
    pl.vram_gb = n * per_layer
    rest = weights_gb - pl.vram_gb
    pl.ram_gb = min(rest, ram_budget_gb)
    pl.disk_gb = max(0.0, rest - pl.ram_gb)
    share = n / L
    pl.per_token_vram_gb = weights_gb * share
    cpu_part = weights_gb * (1 - share)
    d = pl.disk_gb / max(1e-9, rest) if rest > 0 else 0.0
    pl.per_token_ram_gb = cpu_part * (1 - d)
    pl.per_token_disk_gb = cpu_part * d
    pl.notes.append(f"{n}/{L} layers in VRAM, {L-n} on the CPU")
    return pl


def _predict_tps(hw: HW, spec: ModelSpec, pl: Placement, quant: str) -> tuple:
    """Tokens/sec from bytes-per-token over per-tier bandwidth."""
    gpu_bw = hw.gpu_bandwidth() or 300.0
    sys_bw = hw.bandwidth_gbs or 20.0
    disk_bw = 2.2 if hw.nvme else 0.12       # random-ish reads, GB/s

    eff = _efficiency(hw, spec, pl)
    # Always-on overhead: embeddings, output head, norms, sampling.
    overhead = min(0.40, (pl.vram_gb + pl.ram_gb) * 0.04)
    t = (pl.per_token_vram_gb / gpu_bw
         + (pl.per_token_ram_gb + overhead) / sys_bw
         + pl.per_token_disk_gb / disk_bw)
    if t <= 0:
        return 0.0, eff
    return (1.0 / t) * eff, eff


# Measured with the expert slots, on the i5-12450H (68.3 GB/s peak), cool, on
# charge: Qwen3.5-35B-A3B at 17.0 tok/s reading 1.6 GB a token, 27 GB/s.
SLOTS_EFF_CPU = 0.40


def _slots_tps(hw: HW, spec: ModelSpec, size_gb: float, budget_gb: float) -> tuple:
    """(slowest, fastest, share of experts in memory) for a model of experts
    larger than memory, run the way the engine runs it: what every token uses
    stays in memory, what is left of the budget holds experts, and the others
    are read from the drive when a token picks them. Slowest: tokens pick
    evenly among the experts. Fastest: every pick is already in memory. Real
    text falls between, nearer the top the more it repeats itself."""
    ef = _expert_fraction(spec)
    # what every token uses is kept at more bits than the experts: about
    # three times the file's average in the files read so far (5.5 bits in a
    # 2-bit file, 16 in the largest)
    bpw = size_gb * 8 / max(spec.params_b, 1e-9)
    dense_gb = min(spec.params_b * (1 - ef) * min(16.0, max(5.5, 2.8 * bpw)) / 8,
                   0.4 * size_gb)
    expert_gb = size_gb - dense_gb
    tok_exp = expert_gb * spec.n_experts_used / max(1, spec.n_experts)
    share = min(1.0, max(0.0, budget_gb - dense_gb - 1.0) / max(expert_gb, 1e-9))
    pl = Placement(ram_gb=min(size_gb, budget_gb), per_token_ram_gb=dense_gb + tok_exp)
    eff = _efficiency(hw, spec, pl)
    if not hw.apple_silicon and not (hw.compute_gpus and not hw.compute_gpus[0].shared_memory):
        eff = max(eff, SLOTS_EFF_CPU)
    bw = (hw.bandwidth_gbs or 20.0) * eff
    t_mem = (dense_gb + tok_exp) / bw
    disk_bw = 2.2 if hw.nvme else 0.12
    slow = 1.0 / (t_mem + tok_exp * (1.0 - share) / disk_bw)
    return slow, 1.0 / t_mem, share


def _efficiency(hw: HW, spec: ModelSpec, pl: Placement) -> float:
    """Fraction of peak bandwidth an engine realistically sustains."""
    if hw.apple_silicon:
        eff = 0.80
    elif hw.compute_gpus and not hw.compute_gpus[0].shared_memory:
        eff = 0.85 if pl.ram_gb < 0.01 else 0.70   # mixed CPU/GPU syncs per layer
        if hw.n_gpus > 1:
            eff *= 0.93
    elif hw.compute_gpus and hw.compute_gpus[0].shared_memory:
        klass = hw.compute_gpus[0].compute_class
        if klass == "weak" or pl.n_gpu_layers == 0:
            # calibrated against measurement on Intel UHD + LPDDR4X-4267:
            # 27.9 tok/s on 1.15 GB/token against a 68.3 GB/s peak
            eff = 0.47
        elif klass == "medium":
            eff = 0.55
        else:
            eff = 0.62
    else:
        eff = 0.65
    if spec.is_moe:
        eff *= _moe_access_factor(pl)
    return round(eff, 3)


# A dense model streams its weights; an MoE gathers a different scattered
# subset of experts for every token. Scattered reads do not get the sequential
# rate, and on DRAM the gap is large.
#
# Measured on an i5-12450H / LPDDR4X-4267 (68.3 GB/s peak):
#   qwen3-1.7b   dense  q4_k_m    1.11 GB/token -> 27.9 tok/s
#   qwen3-30b-a3b  MoE  ud-iq2_m  1.28 GB/token -> 10.0 tok/s
# The MoE reads *more* per token yet runs 2.8x slower. Fitting the two points
# through the same bandwidth model leaves this residual factor for experts
# read out of system memory.
#
# A GPU tolerates scatter far better -- wide memory, many threads in flight --
# so the penalty is applied only to the share of expert bytes that actually
# come from RAM or disk.
MOE_SCATTER_RAM = 0.52      # measured, one machine
MOE_SCATTER_VRAM = 0.90     # assumed; no measurement on a discrete card yet


def _moe_access_factor(pl: "Placement") -> float:
    per_tok = (pl.per_token_vram_gb + pl.per_token_ram_gb
               + pl.per_token_disk_gb)
    if per_tok <= 0:
        return MOE_SCATTER_VRAM
    off_gpu = (pl.per_token_ram_gb + pl.per_token_disk_gb) / per_tok
    return MOE_SCATTER_VRAM + (MOE_SCATTER_RAM - MOE_SCATTER_VRAM) * off_gpu


# Tokens per parameter at which the size-only floor below was calibrated.
# The k-quant perplexity data it rests on is Llama/Llama2-era: ~2T tokens on a
# 7B is roughly 285 tokens per parameter.
_CALIBRATION_DENSITY = 285.0


def _safe_bpw_floor(params_b: float, train_tokens_t: float = 0.0) -> float:
    """Bits per weight below which quality starts falling away sharply.

    Two things set it.

    Size: the same 2-bit scheme that wrecks a 7B is usable on a 400B, because
    a bigger model carries more redundancy per weight. The floor drops about a
    bit per decade of parameters -- ~5.0 bpw at 1B, ~4.0 at 8B, ~3.4 at 30B,
    ~2.2 at 400B -- anchored on published k-quant perplexity behaviour (Q2_K
    costs a 7B on the order of 10-20% perplexity, a 70B only a few).

    How hard it was trained: a model trained on more tokens per parameter has
    packed more into each weight and has less slack to give back. Samsung's
    LittleBit paper (arXiv 2506.13771, Table 1) shows this cleanly, because it
    holds size and method fixed and varies only the model generation. At 1.0
    bits per weight, perplexity relative to FP16:

        Llama-7B    ~1T tokens    1.59x
        Llama2-7B   ~2T tokens    1.66x
        Llama3-8B  ~15T tokens    2.67x

    Same size, same quantiser, two-thirds more damage on the token-dense one,
    and the ordering holds at every bit-width they tested. This matters here
    because Qwen3 and newer are trained on ~36T tokens -- far denser than the
    Llama2-era data the size curve came from -- so they need a higher floor
    than size alone implies.

    The correction only ever raises the floor. Below the calibration density
    it is clamped off, since that is where the original data already sits.
    """
    floor = 5.0 - 1.077 * math.log10(max(params_b, 1.0))
    if train_tokens_t > 0 and params_b > 0:
        density = (train_tokens_t * 1e12) / (params_b * 1e9)
        if density > _CALIBRATION_DENSITY:
            bump = 0.45 * math.log10(density / _CALIBRATION_DENSITY)
            floor += min(bump, 0.8)
    return max(1.9, floor)


def _effective_bpw(spec: ModelSpec, quant: str, size_gb: float) -> float:
    """Bits per weight, credited for the parts a scheme keeps precise.

    A nominal bit-width understates two cases. Unsloth's dynamic quants hold
    attention, the router and the first and last layers at high precision and
    squeeze only the expert FFNs. An MoE is mostly expert FFN by weight, so its
    attention path stays comparatively accurate either way. Both leave the
    paths that matter most sharper than the headline number suggests.
    """
    bpw = (size_gb * 8) / max(spec.params_b, 1e-9)
    if quant.startswith("ud-"):
        bpw += 1.2
    elif spec.is_moe:
        bpw += 0.8
    return bpw


def _size_quality(spec: ModelSpec, quant: str, size_gb: float) -> float:
    """Quant quality adjusted for how much this model can take.

    Without this the planner put an 8B dense model at iq2_xs (2.5 bpw) while
    10 GB sat unused, because the quality table scored 2-bit the same for an
    8B as for a 400B MoE and the freed bandwidth bought apparent speed.
    """
    from . import hub
    q = hub.quality(quant)
    floor = _safe_bpw_floor(spec.params_b, spec.train_tokens_t)
    eff = _effective_bpw(spec, quant, size_gb)
    if eff >= floor:
        return q
    return q * (eff / floor) ** 0.6


def _ctx_utility(ctx: int, prefer: str) -> float:
    """Marginal value of native context length."""
    if ctx <= 0:
        return 0.0
    target = 16384.0 if prefer == "speed" else 32768.0
    if ctx < target:
        return 0.40 + 0.60 * (math.log2(max(1024, ctx) / 1024) / math.log2(target / 1024))
    return 1.0 + 0.14 * min(1.0, math.log2(ctx / target) / math.log2(262144 / target))


def _thinking_overhead(spec: ModelSpec, prefer: str) -> float:
    """Tokens a reasoning model spends per token of final answer."""
    if spec.thinking != "always":
        return 1.0
    return {"speed": 4.5, "balanced": 3.0, "code": 3.0, "quality": 1.25}.get(prefer, 3.0)


def _speed_utility(tps: float, prefer: str) -> float:
    """Usefulness of a given speed. Saturating, with a cliff below 4 tok/s."""
    knee = {"speed": 45.0, "balanced": 22.0, "quality": 12.0, "code": 25.0}.get(prefer, 22.0)
    if tps <= 0:
        return 0.0
    u = 1.0 - math.exp(-tps / (knee / 2.2))
    if tps < 4.0:
        u *= tps / 4.0
    if prefer == "speed":
        u *= 1.0 + min(0.35, tps / 200.0)
    return max(0.0, min(1.35, u))


def _compute_overhead_gb(spec: ModelSpec, ctx: int) -> float:
    """Activation buffers, logits and graph scratch."""
    return 0.30 + (ctx / 131072.0) * (spec.hidden / 2048.0) * 0.45


@dataclass
class _Cand:
    score: float
    quant: str
    size_gb: float
    gguf: object
    ctx: int
    kq: str
    vq: str
    place: Placement
    tps: float
    eff: float


def _evaluate(hw: HW, spec: ModelSpec, quant: str, size_gb: float, gguf,
              ram_budget_gb: float, ctx_cap: int, prefer: str) -> Optional[_Cand]:
    """Best (context, KV precision, placement) for one quant, and its score."""
    from . import hub
    kv_options = (("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q5_1"), ("q4_0", "q4_0"))
    # Total fast memory available for weights + KV + scratch.
    pool_gb = ram_budget_gb
    if hw.compute_gpus and not hw.compute_gpus[0].shared_memory and not hw.apple_silicon:
        pool_gb += hw.vram_mb / 1024 * 0.93

    best: Optional[_Cand] = None
    for kq, vq in kv_options:
        room = pool_gb - size_gb
        ctx = 0
        for c in _ctx_ladder(min(ctx_cap, spec.max_ctx)):
            if spec.kv_gb(c, kq, vq) + _compute_overhead_gb(spec, c) <= room:
                ctx = c
            else:
                break
        if ctx <= 0:
            # Weights overflow the pool; still allow a minimal window so mmap
            # spill remains an option rather than a hard failure.
            ctx = 4096 if size_gb <= pool_gb * 1.35 else 0
            if ctx == 0:
                continue
        if kq == "f16" and spec.kv_gb(ctx, kq, vq) > max(0.1, room) * 0.55:
            continue

        kv_gb = spec.kv_gb(ctx, kq, vq)
        place = _place(hw, spec, size_gb, kv_gb, ram_budget_gb)
        tps, eff = _predict_tps(hw, spec, place, quant)
        answer_tps = tps / _thinking_overhead(spec, prefer)

        qscore = _size_quality(spec, quant, size_gb) ** 1.5
        if quant in hub.RISKY:
            qscore *= 0.85
        kv_pen = {"f16": 1.0, "q8_0": 0.997, "q4_0": 0.985}.get(kq, 0.995)
        score = qscore * kv_pen * _ctx_utility(ctx, prefer) * _speed_utility(answer_tps, prefer)
        if place.disk_gb > 0.05:
            score *= 0.75        # paging from storage is a real experience hit
        cand = _Cand(score, quant, size_gb, gguf, ctx, kq, vq, place, tps, eff)
        if best is None or cand.score > best.score:
            best = cand
    return best


def _candidate_quants(spec: ModelSpec, pool_gb: float, want: str,
                      offline: bool, warnings: list) -> list:
    from . import hub
    files = available_quants(spec, offline=offline)

    def gb(f) -> float:
        # what can be in memory: a lookup table read from the drive is not
        t = getattr(f, "table_size", 0) / 1e9 or getattr(spec, "table_gb", 0.0)
        return f.size_gb - t if f.size_gb > t * 1.2 else f.size_gb

    if files:
        if want:
            f = hub.best_fit(files, 1e9, want=want)
            if f:
                return [(f.quant, gb(f), f)]
            warnings.append(f"{want} is not published for {spec.repo}; auto-selecting")
        pool = [f for f in files if f.quant not in hub.SERVING_EXCLUDED]
        cands = [(f.quant, gb(f), f) for f in pool if gb(f) <= pool_gb * 1.35]
        if not cands and pool:
            sm = min(pool, key=lambda x: x.size)
            cands = [(sm.quant, gb(sm), sm)]
        return cands
    if want:
        return [(want.lower(), spec.size_gb(want), None)]
    return [(q, spec.size_gb(q), None) for q in QUANT_LADDER
            if spec.size_gb(q) <= pool_gb * 1.35] or \
           [("iq2_m", spec.size_gb("iq2_m"), None)]


def plan(hw: HW, model: str = "", quant: str = "", ctx: int = 0,
         prefer: str = "balanced", cfg=None, offline: bool = False) -> Plan:
    """Build an optimal launch plan for this machine.

    Jointly searches model x quant x KV precision x context x offload split,
    scoring each by (quality x context value x speed value) rather than
    optimising any one axis in isolation.
    """
    from . import hub
    reasons: list[str] = []
    warnings: list[str] = []
    ram_budget_gb = hw.budget_mb() / 1024
    pool_gb = ram_budget_gb
    discrete = bool(hw.compute_gpus) and not hw.compute_gpus[0].shared_memory \
        and not hw.apple_silicon
    if discrete:
        pool_gb += hw.vram_mb / 1024 * 0.93

    if model:
        spec = resolve(model)
    else:
        spec, ranking = _autopick(hw, pool_gb, ram_budget_gb, prefer, ctx, offline)
        best = ranking[0]
        reasons.append(f"auto-selected {spec.alias} @ {best[2].quant} "
                       f"(~{best[2].tps:.0f} tok/s predicted)")
        rivals = [r for r in ranking[1:] if not r[1].is_moe and r[1].params_b >= 8]
        if spec.is_moe and rivals:
            r = rivals[0]
            if r[2].tps < best[2].tps * 0.8:
                reasons.append(
                    f"beat {r[1].alias} @ {r[2].quant} ({r[2].tps:.0f} tok/s): the MoE is "
                    f"bigger AND {best[2].tps/max(0.1, r[2].tps):.1f}x faster here, because "
                    f"decode cost tracks active params ({spec.active_b:g}B) not total "
                    f"({spec.params_b:g}B)")

    if spec.kind == "embed":
        warnings.append(f"{spec.alias} is an embedding model, not a chat model")

    cands = _candidate_quants(spec, pool_gb, quant, offline, warnings)
    ctx_cap = min(ctx or (262144 if prefer != "speed" else 65536), spec.max_ctx)
    evals = [c for c in (_evaluate(hw, spec, q, sz, g, ram_budget_gb, ctx_cap, prefer)
                         for q, sz, g in cands) if c]
    if not evals:
        q, sz, g = cands[0]
        pl0 = _place(hw, spec, sz, 0.3, ram_budget_gb)
        # a model of experts still runs: the ones a token picks are read from
        # the drive. The figure counts every one of them as a read, so it is
        # the floor; experts used again from memory make it faster.
        tps0, eff0 = _predict_tps(hw, spec, pl0, q) if spec.is_moe else (0.0, 0.6)
        chosen = _Cand(0.0, q, sz, g, 4096, "q8_0", "q8_0", pl0, tps0, eff0)
        warnings.append(
            f"{spec.alias} is larger than this machine's memory at "
            f"{quant or 'every published size'}: its experts are read from the drive as tokens pick them, and the "
            "speed shown counts none of them as already in memory" if spec.is_moe else
            f"{spec.alias} does not fit this machine at any published quant")
    else:
        evals.sort(key=lambda c: -c.score)
        chosen = evals[0]
        stronger = [c for c in evals if hub.quality(c.quant) > hub.quality(chosen.quant)]
        if stronger:
            b = max(stronger, key=lambda c: hub.quality(c.quant))
            if b.tps < chosen.tps * 0.85:
                reasons.append(
                    f"chose {chosen.quant} over {b.quant}: {chosen.tps:.0f} vs {b.tps:.0f} tok/s "
                    f"for {hub.quality(b.quant)-hub.quality(chosen.quant):.3f} less quality")
            elif b.ctx < chosen.ctx:
                reasons.append(
                    f"chose {chosen.quant} over {b.quant}: {chosen.ctx:,} vs {b.ctx:,} native "
                    f"context")

    place = chosen.place
    kv_gb = spec.kv_gb(chosen.ctx, chosen.kq, chosen.vq)
    reasons.extend(place.notes)
    tps_max = 0.0
    if spec.is_moe and spec.n_experts and place.disk_gb > 0.05:
        lo, hi, share = _slots_tps(hw, spec, chosen.size_gb, ram_budget_gb)
        chosen.tps, tps_max = lo, hi
        reasons.append(
            f"{share:.0%} of its experts fit in memory beside what every token "
            f"uses. {lo:.0f} tok/s if tokens picked experts evenly, {hi:.0f} if "
            f"every pick were already in memory; real text falls between. A "
            f"smaller file or more free memory raises the share")

    if chosen.gguf is not None and getattr(chosen.gguf, "is_ud", False):
        reasons.append(
            f"{chosen.quant}: Unsloth dynamic quant - attention, router and first/last "
            f"layers stay high-precision, only expert FFNs are squeezed (ideal for MoE)")
    if chosen.kq != "f16":
        reasons.append(
            f"KV quantised to k={chosen.kq}/v={chosen.vq}: "
            f"{16/_cache_bits(chosen.kq):.1f}x more context per GB, at a "
            f"quality cost that measures as negligible for these models")
    if spec.attn_layers < spec.layers:
        reasons.append(
            f"hybrid attention: only {spec.attn_layers}/{spec.layers} layers hold a KV "
            f"cache, so long context costs {spec.layers/spec.attn_layers:.1f}x less than "
            f"the parameter count suggests")
    if chosen.quant in hub.RISKY:
        warnings.append(f"{chosen.quant} is an aggressive quant; expect quality loss")
    if place.disk_gb > 0.05:
        warnings.append(
            f"{place.disk_gb:.1f} GB of weights will not fit in RAM and must page from "
            + ("NVMe - tolerable for MoE (expert use is skewed) but it will stutter"
               if hw.nvme else "a slow disk; this will crawl"))
    if ctx and chosen.ctx < ctx:
        warnings.append(
            f"asked for {ctx:,} context but only {chosen.ctx:,} fits; revo's rolling "
            f"context keeps the conversation unbounded on top of it")

    # Threads: decode is bandwidth-bound, prefill is compute-bound -- but how
    # many threads best saturate the bus depends on the access pattern, and
    # dense and MoE models differ. Measured on an i5-12450H (4 P + 8 E):
    #
    #   qwen3-1.7b  dense   4 threads 27.9 tok/s   12 threads 15.5  -> P-cores
    #   qwen3-30b-a3b MoE   4 threads  9.6 tok/s    8 threads 10.8  -> physical
    #
    # A dense model streams, so a few fast cores already reach the bandwidth
    # limit and extra threads only add contention. An MoE gathers scattered
    # experts, where the limit is outstanding memory requests rather than
    # bandwidth, so more cores keep more requests in flight and help.
    if spec.is_moe and hw.physical_cores > (hw.perf_cores or 0) > 0:
        threads = max(1, hw.physical_cores)
        reasons.append(
            f"{threads} threads (all physical cores): gathering scattered "
            f"experts is limited by outstanding memory requests, not "
            f"bandwidth, so E-cores do help here -- measured 1.12x over "
            f"P-cores alone")
    else:
        threads = max(1, hw.perf_cores or hw.physical_cores)
        if hw.physical_cores > (hw.perf_cores or 0) > 0:
            reasons.append(
                f"decode pinned to {threads} P-cores (streaming a dense model "
                f"already saturates the bus; E-cores only add contention)")
    threads_batch = max(threads, hw.physical_cores)

    gpu_heavy = place.vram_gb > place.ram_gb and discrete
    if hw.backend == CPU:
        batch, ubatch = 512, 128
    elif gpu_heavy:
        batch, ubatch = 2048, 512
    elif hw.apple_silicon:
        batch, ubatch = 1024, 512
    else:
        batch, ubatch = 512, 256

    total_gb = chosen.size_gb + kv_gb + _compute_overhead_gb(spec, chosen.ctx)
    mlock = (place.disk_gb < 0.01 and not hw.apple_silicon
             and place.ram_gb > 0.01 and total_gb < ram_budget_gb * 0.92)
    if mlock:
        reasons.append("mlock on: weights pinned in RAM, no page-cache eviction mid-chat")

    draft, draft_quant, draft_reason = _pick_draft(
        hw, spec, chosen, pool_gb, prefer, place)
    if draft_reason:
        reasons.append(draft_reason)

    tensor_split = ""
    if hw.n_gpus > 1:
        vrams = [g.vram_mb for g in hw.compute_gpus]
        tot = sum(vrams) or 1
        tensor_split = ",".join(f"{v/tot:.3f}" for v in vrams)
        reasons.append(f"{hw.n_gpus} GPUs: tensor-split {tensor_split}")

    p = Plan(
        model=spec, quant=chosen.quant, gguf=chosen.gguf, ctx=chosen.ctx,
        n_gpu_layers=place.n_gpu_layers, n_cpu_moe=place.n_cpu_moe,
        threads=threads, threads_batch=threads_batch, batch=batch, ubatch=ubatch,
        cache_type_k=chosen.kq, cache_type_v=chosen.vq, flash_attn=True,
        mlock=mlock, no_mmap=False, backend=hw.backend, draft=draft,
        draft_quant=draft_quant,
        weights_gb=chosen.size_gb, kv_gb=kv_gb, total_gb=total_gb,
        predicted_tps=chosen.tps, predicted_tps_max=tps_max, efficiency=chosen.eff,
        warnings=warnings, reasons=reasons,
    )
    p.placement = place
    p.tensor_split = tensor_split
    if spec.experimental:
        p.warnings.append(
            f"{spec.alias} is experimental; `revo hub info {spec.alias}` says "
            f"whether revo's engine can run it")
    return p


# ---------------------------------------------------------------------------
# speculative decoding
# ---------------------------------------------------------------------------
# The draft model proposes several tokens; the big model checks them all in one
# pass. That is a win when a drafting round costs much less than the pass it
# saves, so what matters is the ratio of bytes read per token:
#
#   verifier bytes/token   (its active weights at the chosen quant)
#   -------------------- >= DRAFT_RATIO_MIN
#   draft bytes/token
#
# Below that ratio the drafting rounds cost about as much as generating
# directly and acceptance rate decides whether it is a wash or a loss.
DRAFT_RATIO_MIN = 3.0

# See the note where this is used, in _autopick.
# Re-swept after the engine stopped running Qwen3.5/Qwen4: 1.2 no longer
# lifts the 30B MoE over a 4B on a 16 GB laptop; from about 1.52 an 80 GB GPU
# drops from 208 to 24 tok/s for a 235B.
CAPABILITY_EXPONENT = 1.6

# How many tokens are typically accepted per round. A generic small model and a
# big one agree perhaps 60-70% of the time; an MTP head is trained against this
# exact model and does considerably better. These are rules of thumb used only
# to decide whether to *try* -- `revo bench --live` measures the real thing.
DRAFT_ACCEPT_GENERIC = 0.65
DRAFT_ACCEPT_MTP = 0.85


DRAFTER_MIN_B = 16.0      # models this big and up get a small drafter by default
DRAFTER_MAX_B = 5.0       # "a 4B": the family's largest plain model up to this size


def default_drafter(spec: ModelSpec, local_only: bool = False):
    """The small model that drafts for `spec` unless another is named: the
    one the catalogue names for it, else the 4B of its own family (the same
    tokenizer), for models of 16B and up. None when there is no such model.
    local_only: nothing is looked up online; a catalogue model that is not
    on the drive comes back as its name, repo and size only."""
    if spec.params_b < DRAFTER_MIN_B or spec.kind == "embed":
        return None
    from . import catalog, hub
    named = catalog.find(getattr(catalog.find(spec.alias), "drafter", "") or "")
    if named is not None:
        if not local_only or hub.find_local(named.repo) is not None:
            try:
                return spec_from_repo(named.repo)
            except Exception:
                if not local_only:
                    return None
        import types
        return types.SimpleNamespace(alias=named.alias, repo=named.repo,
                                     params_b=named.params_b, alt_repos=())
    sib = [m for m in REGISTRY.values()
           if m.family == spec.family and m.alias != spec.alias
           and m.kind == "chat" and not m.is_moe and not m.vision
           and not m.experimental and not m.custom
           and "thinking" not in m.alias
           and m.params_b <= DRAFTER_MAX_B
           and m.arch in RUNNABLE_ARCH and m.family not in UNRUNNABLE_FAMILY]
    return max(sib, key=lambda m: m.params_b) if sib else None


def _pick_draft(hw: HW, spec: ModelSpec, chosen, pool_gb: float, prefer: str,
                place: "Placement"):
    """Choose a draft model, or explain why speculative decoding is skipped."""
    if prefer == "quality":
        return None, "q4_k_m", ""

    # bytes the verifier reads per token, at the quant actually chosen
    bpw = (chosen.size_gb * 8) / max(spec.params_b, 1e-9)
    verifier_gb = spec.active_b * bpw / 8

    if spec.draft_repo:
        # The model publishes its own MTP head: small, same tokenizer by
        # construction, and far better acceptance than a separate model.
        head_gb = 1.6                      # measured range is 0.2-1.9 GB
        if chosen.size_gb + head_gb < pool_gb:
            return (spec, "mtp",
                    f"speculative decoding with this model's own MTP head: "
                    f"it drafts tokens the full model verifies in one pass, "
                    f"typically ~{DRAFT_ACCEPT_MTP:.0%} accepted")
        return None, "q4_k_m", (
            "skipping its MTP head: no room left for it alongside the weights")

    # A draft model has to share the verifier's tokenizer exactly, or the
    # drafted token ids mean different things to the two models. Qwen3 uses a
    # 151,936-token vocabulary and Qwen3.5/Qwen4 use 248,320, so they cannot
    # be mixed -- the draft must come from the same family.
    # A draft has to be far cheaper than the model it drafts for, or the
    # drafting rounds cost as much as they save. A quarter of the parameters is
    # already generous: without this bound, twil-8b picked twil-8b-verbose --
    # the very same 8.79B weights -- as its own draft model.
    siblings = [m for m in REGISTRY.values()
                if m.family == spec.family and m.alias != spec.alias
                and m.kind in ("chat", "draft") and not m.is_moe
                and not m.experimental and not m.custom
                and m.params_b <= spec.active_b * 0.25]
    from . import catalog
    named = catalog.find(getattr(catalog.find(spec.alias), "drafter", "") or "")
    if named is not None and not siblings:
        return None, "q4_k_m", (
            f"a small model is named to draft for it: {named.alias} "
            f"(about {named.params_b * 5.1 / 8:.1f} GB at 4 bits, offered by revo pull). "
            f"It writes ahead and this model checks several of its tokens in one "
            f"pass; its memory comes out of what the experts would have")
    if not siblings:
        return None, "q4_k_m", (
            f"no draft model: nothing small enough shares {spec.family}'s "
            f"tokenizer, and a draft with a different vocabulary is unusable")
    draft = min(siblings, key=lambda m: m.params_b)

    draft_gb = max(0.35, draft.params_b * 4.5 / 8)   # ~q4 of the draft
    ratio = verifier_gb / draft_gb
    if chosen.size_gb + draft_gb + 0.3 >= pool_gb:
        return None, "q4_k_m", (
            f"no room for a draft model: {draft.alias} would need another "
            f"{draft_gb:.1f} GB")
    if ratio >= DRAFT_RATIO_MIN:
        return (draft, "q4_k_m",
                f"speculative decoding with {draft.alias}: the full model "
                f"reads {verifier_gb:.1f} GB per token against the draft's "
                f"{draft_gb:.2f} GB ({ratio:.0f}x), so verifying a batch beats "
                f"generating one token at a time")
    return None, "q4_k_m", (
        f"no draft model: this one reads only {verifier_gb:.2f} GB per token, "
        f"just {ratio:.1f}x what {draft.alias} would read, so drafting would "
        f"cost about as much as generating directly")


def _autopick(hw: HW, pool_gb: float, ram_budget_gb: float, prefer: str,
              ctx: int, offline: bool):
    """Rank every registered chat model for this machine."""
    want_vision = prefer == "vision"
    # A dedicated VL model is a poor choice for text work, so it is kept out of
    # the normal ranking. The reverse is not true: a Qwen3.5/Qwen4 model is
    # multimodal *and* a first-rate text model, so it is eligible either way.
    def eligible(s: ModelSpec) -> bool:
        if s.kind not in ("chat", "coder") or s.experimental or s.custom:
            return False
        if s.arch not in RUNNABLE_ARCH or s.family in UNRUNNABLE_FAMILY:
            return False                     # the engine has no code for it
        return (s.vision or s.vision_optional) if want_vision else not s.vision

    candidates = [s for s in REGISTRY.values() if eligible(s)]
    if not candidates:
        candidates = [s for s in REGISTRY.values() if s.kind in ("chat", "coder")]

    # Cheap arithmetic filter before any network call: a model whose smallest
    # plausible quant cannot fit is not worth an HTTP round trip to price.
    def plausible(s: ModelSpec) -> bool:
        return (s.params_b * 2.0 / 8) <= pool_gb * 1.4   # ~2 bits/weight floor

    narrowed = [s for s in candidates if plausible(s)]
    candidates = narrowed or sorted(candidates, key=lambda s: s.params_b)[:3]

    if not offline:
        try:
            from . import hub
            hub.prefetch([s.repo for s in candidates])
        except Exception:
            pass

    ranking = []
    for spec in candidates:
        cands = _candidate_quants(spec, pool_gb, "", offline, [])
        ctx_cap = min(ctx or (262144 if prefer != "speed" else 65536), spec.max_ctx)
        evals = [c for c in (_evaluate(hw, spec, q, sz, g, ram_budget_gb, ctx_cap, prefer)
                             for q, sz, g in cands) if c]
        if not evals:
            continue
        evals.sort(key=lambda c: -c.score)
        best = evals[0]
        base_cap = spec.code_capability if (prefer == "code" and spec.code_capability) \
            else spec.capability
        # Capability is raised above 1 deliberately. The inner score already
        # multiplies quant quality, context and speed, and those three compound
        # against a big model: it lands on a coarser quant, a shorter context
        # and fewer tokens per second, each a small factor, all in the same
        # direction. Capability entering linearly then loses to their product,
        # which inverts the real priority -- a larger model at a coarser quant
        # beats a smaller one at a finer quant, which is the entire reason UD
        # quants and MoE offload exist.
        #
        # 1.2 was chosen by sweeping it against all of profiles.py: below ~1.1
        # a 16 GB laptop picks a 4B over a 36B MoE that runs at a perfectly
        # readable 13 tok/s; above ~1.4 the ranking starts trading real speed
        # for capability nobody asked for (a 256 GB server dropping from 41 to
        # 29 tok/s). The band between is stable, so this is not finely tuned.
        score = (base_cap ** CAPABILITY_EXPONENT) * best.score
        ranking.append((score, spec, best))

    if not ranking:
        return REGISTRY["qwen3-1.7b"], [(0.0, REGISTRY["qwen3-1.7b"], None)]
    ranking.sort(key=lambda t: -t[0])
    # The weight above is what lifts a 30B MoE over a 4B on a laptop. Its known
    # cost is a big machine trading most of its speed for a little capability,
    # so that trade is refused outright: a pick is passed over when something
    # nearly as capable runs at least five times faster.
    top = ranking[0]
    for alt in ranking[1:]:
        if (alt[2].tps >= 5 * top[2].tps
                and alt[1].capability >= 0.85 * top[1].capability):
            ranking.remove(alt)
            ranking.insert(0, alt)
            break
    return ranking[0][1], ranking


def fast_tier(hw: HW, primary: ModelSpec, budget_gb: float) -> Optional[ModelSpec]:
    """A cheap model for routing, summarisation and trivial turns."""
    for alias in ("qwen3-1.7b", "qwen3-0.6b"):
        s = REGISTRY[alias]
        if s.alias != primary.alias and s.size_gb("q4_k_m") < budget_gb * 0.25:
            return s
    return None


# ---------------------------------------------------------------------------
# any GGUF on HuggingFace
# ---------------------------------------------------------------------------
# The registry above is the set revo has opinions about. Everything else is
# still runnable: `revo -m user/repo` reads the file's own header and builds
# a spec from what the file says about itself.

def _custom_path():
    from .config import state_dir
    return state_dir() / "custom_models.json"


def is_repo_name(name: str) -> bool:
    n = (name or "").strip()
    if n.lower().startswith("hf:"):
        n = n[3:]
    return bool(re.fullmatch(r"[\w.\-]+/[\w.\-]+", n))


def _params_from(meta: dict, arch: dict, biggest_bytes: int) -> float:
    n = meta.get("general.parameter_count")
    if n:
        return float(n) / 1e9
    m = re.search(r"(\d+(?:\.\d+)?)\s*([BM])", str(arch.get("size_label") or ""), re.I)
    if m:
        v = float(m.group(1))
        return v if m.group(2).upper() == "B" else v / 1000.0
    m = re.search(r"(\d+(?:\.\d+)?)[Bb](?![a-z])", str(arch.get("name") or ""))
    if m:
        return float(m.group(1))
    # last resort: the largest file is usually ~16 bits a weight or less
    return max(0.1, biggest_bytes * 8 / 16 / 1e9)


def spec_from_header(repo: str, meta: dict, biggest_bytes: int = 0) -> ModelSpec:
    """A ModelSpec built only from what a GGUF header states."""
    from . import gguf as gg
    a = gg.architecture(meta)
    params = _params_from(meta, a, biggest_bytes)
    if a["n_experts"] and a["n_experts_used"]:
        # experts are most of an MoE; the rest (attention, embeddings) is
        # read for every token
        active = params * (0.06 + 0.94 * a["n_experts_used"] / a["n_experts"])
    else:
        active = params
    # No benchmark exists for an arbitrary upload, so capability is a size
    # prior and nothing more: it only orders models when revo is asked to
    # choose, and a named model is never second-guessed by it.
    cap = max(20.0, min(80.0, 38.0 + 9.0 * (len(bin(int(max(1, params * 4)))) - 4)))
    name = str(a.get("name") or "").lower()
    kind = "coder" if "coder" in name or "code" in name else "chat"
    return ModelSpec(
        alias=repo.lower(), repo=repo, params_b=round(params, 2),
        active_b=round(active, 2), layers=a["layers"] or 1,
        attn_layers=a["attn_layers"] or 0, n_experts=a["n_experts"],
        n_experts_used=a["n_experts_used"], hidden=a["hidden"],
        n_head_kv=a["n_head_kv"], head_dim=a["head_dim"],
        # Capped: nothing is known about how this model behaves far out, and
        # planning for a 131k window would trade away weight precision for
        # cache it will rarely use. `--ctx` still raises it.
        max_ctx=min(a["max_ctx"] or 8192, 32768), capability=cap, kind=kind,
        family=a["arch"], arch=a["arch"], thinking="hybrid", custom=True,
        notes="read from the file's header; not one of revo's curated models")


def register_custom(spec: ModelSpec, save: bool = True) -> ModelSpec:
    REGISTRY[spec.alias] = spec
    if save:
        import json as _json
        p = _custom_path()
        try:
            data = _json.loads(p.read_text()) if p.exists() else {}
        except Exception:
            data = {}
        data[spec.alias] = {k: v for k, v in spec.__dict__.items()
                            if isinstance(v, (str, int, float, bool))}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_json.dumps(data, indent=1))
    return spec


def load_custom() -> int:
    """Put previously used repos back in the registry. Returns how many."""
    import json as _json
    p = _custom_path()
    if not p.exists():
        return 0
    try:
        data = _json.loads(p.read_text())
    except Exception:
        return 0
    n = 0
    for alias, fields in data.items():
        if alias in REGISTRY:
            continue
        try:
            fields = dict(fields, custom=True)
            REGISTRY[alias] = ModelSpec(**fields)
            n += 1
        except Exception:
            continue
    return n


def forget_custom(alias: str) -> None:
    import json as _json
    REGISTRY.pop(alias, None)
    p = _custom_path()
    try:
        data = _json.loads(p.read_text())
        if data.pop(alias, None) is not None:
            p.write_text(_json.dumps(data, indent=1))
    except Exception:
        pass


def spec_from_repo(repo: str) -> ModelSpec:
    """Read a HuggingFace GGUF repo's header (locally if downloaded)."""
    from . import catalog, gguf as gg, hub
    repo = repo.strip()
    if repo.lower().startswith("hf:"):
        repo = repo[3:]
    entry = catalog.find(repo)
    if entry is not None:
        repo = entry.repo
    local = hub.find_local(repo)
    biggest = 0
    if local is not None:
        meta = gg.read_local(local)
        biggest = Path(local).stat().st_size
    else:
        files = hub.list_ggufs(repo)
        if not files:
            raise KeyError(f"{repo} has no GGUF files (or cannot be reached)")
        biggest = max(f.size for f in files)
        smallest = min(files, key=lambda f: f.size)
        meta = gg.read_remote(gg.hf_url(repo, smallest.shards[0]))
    if not meta:
        raise KeyError(f"could not read a GGUF header from {repo}")
    spec = spec_from_header(repo, meta, biggest)
    if entry is not None:
        # the catalogue knows the published sizes; the header knows the shape
        spec.alias = entry.alias
        spec.params_b, spec.active_b = entry.params_b, entry.active_b
        spec.notes = entry.note
        spec.table_gb = entry.table_gb
    return register_custom(spec)


_resolve_curated = resolve


def resolve(name: str) -> ModelSpec:  # noqa: F811
    # a name copied out of a sentence brings its full stop or comma along
    key = (name or "").strip().rstrip(".,;:!?'\"`)")
    low = key.lower()
    if low.startswith("hf:"):
        low = low[3:]
    if low in REGISTRY:
        return REGISTRY[low]
    from . import catalog
    entry = catalog.find(low)
    if entry is not None:
        return REGISTRY.get(entry.alias) or spec_from_repo(entry.repo)
    if is_repo_name(key):
        return spec_from_repo(key)
    return _resolve_curated(name)


load_custom()
