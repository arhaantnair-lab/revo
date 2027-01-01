"""The hub's catalogue: model families beyond revo's curated Qwen list.

Each entry is a HuggingFace GGUF repo and the two published numbers that
decide whether it can run somewhere: total and active parameters. Everything
else (layers, heads, context) is read from the file's own header when the
model is first used. File sizes come from the repo listing, not from here.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Entry:
    alias: str
    repo: str
    params_b: float
    active_b: float          # == params_b for a dense model
    family: str
    note: str = ""
    drafter: str = ""        # the alias of the small model that drafts for it
    table_gb: float = 0.0    # a lookup table among its files that stays on the drive

    @property
    def is_moe(self) -> bool:
        return self.active_b < self.params_b


CATALOG: tuple[Entry, ...] = (
    Entry("gpt-oss-20b", "unsloth/gpt-oss-20b-GGUF", 20.9, 3.6, "gpt-oss",
          "OpenAI open weights; 32 experts, 4 per token"),
    Entry("gpt-oss-120b", "unsloth/gpt-oss-120b-GGUF", 116.8, 5.1, "gpt-oss",
          "128 experts, 4 per token"),
    Entry("deepseek-r1-1.5b", "unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF",
          1.78, 1.78, "DeepSeek", "R1 reasoning distilled into Qwen2.5"),
    Entry("deepseek-r1-7b", "unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF",
          7.62, 7.62, "DeepSeek", "R1 distilled into Qwen2.5"),
    Entry("deepseek-r1-8b", "unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF",
          8.03, 8.03, "DeepSeek", "R1 distilled into Llama 3.1"),
    Entry("deepseek-r1-14b", "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF",
          14.8, 14.8, "DeepSeek", "R1 distilled into Qwen2.5"),
    Entry("deepseek-r1-32b", "unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF",
          32.8, 32.8, "DeepSeek", "R1 distilled into Qwen2.5"),
    Entry("deepseek-r1-70b", "unsloth/DeepSeek-R1-Distill-Llama-70B-GGUF",
          70.6, 70.6, "DeepSeek", "R1 distilled into Llama 3.3"),
    Entry("deepseek-v3", "unsloth/DeepSeek-V3-0324-GGUF", 671.0, 37.0,
          "DeepSeek", "the full model; 256 experts, 8 per token"),
    Entry("kimi-k2", "unsloth/Kimi-K2-Instruct-GGUF", 1026.0, 32.0, "Kimi",
          "Moonshot's 1T-parameter model; 384 experts, 8 per token"),
    Entry("kimi-k2.5", "unsloth/Kimi-K2.5-GGUF", 1026.0, 32.0, "Kimi",
          "384 experts, 8 per token"),
    Entry("deepseek-v3.1", "unsloth/DeepSeek-V3.1-Terminus-GGUF", 671.0, 36.6,
          "DeepSeek", "256 experts, 8 per token"),
    Entry("deepseek-v3.2", "unsloth/DeepSeek-V3.2-GGUF", 671.0, 36.6,
          "DeepSeek", "256 experts, 8 per token"),
    Entry("deepseek-v4.1-flash", "unsloth/DeepSeek-V4.1-Flash-1214-GGUF", 552.0,
          15.0, "DeepSeek", "the 1214 release; 384 experts, 6 per token, and a "
          "197B-row-lookup table that stays on the drive (110 GB or more on "
          "top of the model's own files); text only here",
          drafter="deepseek-distill-9b", table_gb=110.6),
    Entry("deepseek-coder", "MouseWurX/CodeSmith-DeepSeek-V4.1-Flash-1214-280B-A16B",
          280.0, 15.0, "DeepSeek", "DeepSeek V4.1 Flash 1214 cut to the 192 experts "
          "a layer it uses most for code (of 384): 63.5 GB, and the same 110 GB "
          "table on the drive. Its makers measured it level with the whole model "
          "on 90 coding jobs; chat and general knowledge lose more",
          drafter="deepseek-distill-9b", table_gb=110.6),
    Entry("deepseek-coder-128", "NeXtagG/DeepSeek-V4.1-Flash-1214-E128-Code-GGUF",
          190.0, 15.0, "DeepSeek", "the same model cut to 128 experts a layer: "
          "51 GB and the table. Smaller and faster, but its maker reports "
          "general knowledge badly damaged: code only, and check its answers",
          drafter="deepseek-distill-9b", table_gb=110.6),
    Entry("deepseek-distill-9b",
          "Jackrong/DeepSeek-V4.1-Flash-1017-Distill-Qwen-9B-GGUF", 9.0, 9.0,
          "DeepSeek", "a Qwen3.5 9B taught by DeepSeek V4.1 Flash: drafts for "
          "it (its tokenizer is Qwen's, so its guesses pass through text)"),
    Entry("mistral-5-nano", "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", 95.2,
          6.7, "Mistral", "NemoChonk Nano preview; 512 experts, 10 per token"),
    Entry("glm-4.7-flash", "unsloth/GLM-4.7-Flash-GGUF", 29.9, 3.6, "GLM",
          "64 experts, 4 per token; small enough for a 16 GB laptop"),
    Entry("glm-4.5-air", "unsloth/GLM-4.5-Air-GGUF", 110.5, 14.3, "GLM",
          "128 experts, 8 per token"),
    Entry("glm-4.6", "unsloth/GLM-4.6-GGUF", 356.8, 33.3, "GLM",
          "160 experts, 8 per token"),
    Entry("glm-4.7", "unsloth/GLM-4.7-GGUF", 358.3, 34.8, "GLM",
          "160 experts, 8 per token"),
    Entry("smollm2-135m", "unsloth/SmolLM2-135M-Instruct-GGUF", 0.13, 0.13,
          "Llama", "tiny; a quick check that the engine works"),
    Entry("llama-3.2-1b", "unsloth/Llama-3.2-1B-Instruct-GGUF", 1.24, 1.24,
          "Llama", "Meta's small model"),
    Entry("llama-4-scout", "unsloth/Llama-4-Scout-17B-16E-Instruct-GGUF", 107.8,
          16.1, "Llama", "16 experts, 1 per token; text only here"),
    Entry("ministral-3-3b", "unsloth/Ministral-3-3B-Instruct-2512-GGUF", 3.43,
          3.43, "Mistral", "Mistral's small model; text only here"),
    Entry("mistral-small-3.2", "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
          23.6, 23.6, "Mistral", "text only here"),
    Entry("devstral-small-2", "unsloth/Devstral-Small-2-24B-Instruct-2512-GGUF",
          23.6, 23.6, "Mistral", "coding model"),
    Entry("devstral-2", "unsloth/Devstral-2-123B-Instruct-2512-GGUF", 125.0,
          125.0, "Mistral", "large dense coding model"),
    Entry("mistral-small-4", "unsloth/Mistral-Small-4-119B-2603-GGUF", 119.0,
          6.1, "Mistral", "128 experts, 4 per token"),
    Entry("step-3.7-flash", "unsloth/Step-3.7-Flash-GGUF", 197.0, 11.0, "Step",
          "StepFun's agent and coding model; 288 experts, 8 per token; text "
          "only here"),
    Entry("step-3.5-flash", "bartowski/stepfun-ai_Step-3.5-Flash-GGUF", 197.0,
          11.0, "Step", "288 experts, 8 per token"),
    Entry("step-3.5-flash-121b",
          "mradermacher/Step-3.5-Flash-REAP-121B-A11B-i1-GGUF", 121.0, 11.0,
          "Step", "Step 3.5 Flash with 40% of its experts removed by "
          "Cerebras: smaller, and not the full model"),
    Entry("gemma-3-270m", "unsloth/gemma-3-270m-it-GGUF", 0.27, 0.27, "Gemma",
          "Google's smallest"),
    Entry("gemma-3-4b", "unsloth/gemma-3-4b-it-GGUF", 3.88, 3.88, "Gemma",
          "text only here"),
    Entry("phi-4-mini", "unsloth/Phi-4-mini-instruct-GGUF", 3.84, 3.84, "Phi",
          "Microsoft's small model"),
    Entry("phi-4", "unsloth/phi-4-GGUF", 14.7, 14.7, "Phi", "Microsoft, 14B"),
    Entry("seed-oss-36b", "unsloth/Seed-OSS-36B-Instruct-GGUF", 36.2, 36.2,
          "Seed", "ByteDance's dense 36B"),
)

BY_ALIAS = {e.alias: e for e in CATALOG}
BY_REPO = {e.repo.lower(): e for e in CATALOG}


def find(name: str):
    key = (name or "").strip().lower()
    if key.startswith("hf:"):
        key = key[3:]
    return BY_ALIAS.get(key) or BY_REPO.get(key)


def families() -> list[str]:
    out: list[str] = []
    for e in CATALOG:
        if e.family not in out:
            out.append(e.family)
    return out


def verdict(smallest_gb: float, ram_gb: float, disk_free_gb: float,
            installed: bool = False) -> str:
    """What happens if you try this model on this machine, in a few words."""
    if smallest_gb <= 0:
        return "could not be listed"
    if smallest_gb + 0.7 <= ram_gb - 6.0:
        return "fits in RAM"
    if smallest_gb + 0.7 <= ram_gb - 2.0:
        return "fits only with other apps closed"
    if not installed and smallest_gb > disk_free_gb:
        return f"too big: needs {smallest_gb:.0f} GB of disk"
    ratio = smallest_gb / max(ram_gb, 1)
    size = f"{ratio:.0f}x your RAM" if ratio >= 1.5 else "bigger than your RAM"
    return f"{size}: runs from the SSD, about 1 tok/s or less"
