"""Configuration: paths, persisted settings, profiles."""
from __future__ import annotations

import json
import os
import secrets
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Optional


def revo_home() -> Path:
    env = os.environ.get("REVO_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".revo"


def models_dir() -> Path:
    env = os.environ.get("REVO_MODELS")
    return Path(env).expanduser() if env else revo_home() / "models"


def bin_dir() -> Path:
    return revo_home() / "bin"


def logs_dir() -> Path:
    return revo_home() / "logs"


def state_dir() -> Path:
    return revo_home() / "state"


def ensure_dirs() -> None:
    for d in (revo_home(), models_dir(), bin_dir(), logs_dir(), state_dir()):
        d.mkdir(parents=True, exist_ok=True)


CONFIG_PATH = lambda: revo_home() / "config.json"  # noqa: E731


@dataclass
class Config:
    # --- model selection -------------------------------------------------
    model: str = ""                  # primary model alias ("" = autopick)
    fast_model: str = ""             # small tier for routing/summaries
    embed_model: str = "qwen3-embed-0.6b"
    quant: str = ""                  # "" = autopick by budget

    # --- runtime ---------------------------------------------------------
    engine: str = "auto"             # auto | revo | numpy
    core_threads: int = 0            # revo engine threads; 0 = physical cores
    experts: int = 0                 # MoE experts per token; 0 = the model's own
    ram_gb: float = 0.0              # hard cap on revo's RAM (Windows); 0 = none
    temp_pause_c: float = 95.0       # rest only when it is this hot; 0 = never
    temp_resume_c: float = 85.0      # ... and carry on once back down to this
    rest_when_slow: bool = False     # also rest when the processor clock collapses (no thermometer needed)
    modulator: bool = True           # `revo claude` loads Modulator when it is installed
    modulator_review: bool = True    # ... and the model reviews its own change
    device: str = "auto"             # auto, cpu or gpu: where the model is computed
    battery_full_speed: bool = True  # on battery, run the processor as on mains
    hold_back_pct: int = 100         # after a pause for heat, limit the processor to this; 100 = no limit
    draft: bool = True               # guess tokens ahead for the model to check (never changes the reply)
    draft_model: str = ""            # a small model with the same tokenizer that drafts: a path or a name
    draft_threads: int = 0           # threads its passes use; 0 = as many as the model
    draft_ahead: int = 0             # tokens guessed per pass; 0 = found while running
    ctx: int = 0                     # 0 = autopick
    threads: int = 0
    n_gpu_layers: int = -1           # -1 = autopick
    n_cpu_moe: int = -1              # -1 = autopick; MoE experts kept on CPU
    cache_type_k: str = ""
    cache_type_v: str = ""
    flash_attn: bool = True
    mlock: bool = False
    no_mmap: bool = False
    batch: int = 0
    ubatch: int = 0
    parallel: int = 1
    extra_server_args: list[str] = field(default_factory=list)

    # --- behaviour -------------------------------------------------------
    router: bool = True             # escalate fast -> MoE automatically
    router_threshold: float = 0.55
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    repeat_penalty: float = 1.05
    max_tokens: int = 0              # tokens per reply; 0 = no limit (the context is the only bound)
    reasoning: str = "auto"         # auto | always | never  (Qwen3 /think)
    show_reasoning: bool = True     # the model's thinking, in grey above the answer

    # --- context ---------------------------------------------------------
    infinite_context: bool = True
    summarize_after_pct: float = 0.60   # of ctx used before compaction
    keep_recent_turns: int = 6
    retrieval_k: int = 6

    # --- agent / tools ---------------------------------------------------
    approval: str = "ask"           # ask | auto | readonly | deny
    sandbox_root: str = ""          # "" = cwd at launch
    tool_timeout: int = 120
    # "lean" sends terse tool definitions (about half the tokens, read before
    # every conversation); "full" sends the long-form ones.
    tool_detail: str = "lean"
    max_tool_output: int = 24000
    shell: str = ""                 # "" = platform default

    # --- networking ------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8777
    token: str = ""
    remote: str = ""                # URL of a revo server to use instead of local
    tools_run_locally: bool = True  # execute tools on the CLI machine, not the host

    # --- web -------------------------------------------------------------
    search_backend: str = "duckduckgo"
    searx_url: str = ""
    user_agent: str = "revo/0.1 (local llm cli)"

    def save(self, path: Optional[Path] = None) -> None:
        p = path or CONFIG_PATH()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "Config":
        p = path or CONFIG_PATH()
        cfg = cls()
        if p.exists():
            try:
                data = json.loads(p.read_text())
                known = {f for f in cls.__dataclass_fields__}
                for k, v in data.items():
                    if k in known:
                        setattr(cfg, k, v)
            except Exception:
                pass
        # env overrides
        for key, attr, cast in (
            ("REVO_MODEL", "model", str), ("REVO_REMOTE", "remote", str),
            ("REVO_TOKEN", "token", str), ("REVO_CTX", "ctx", int),
            ("REVO_APPROVAL", "approval", str),
            ("REVO_PORT", "port", int),
        ):
            v = os.environ.get(key)
            if v:
                try:
                    setattr(cfg, attr, cast(v))
                except Exception:
                    pass
        if not cfg.token:
            cfg.token = secrets.token_urlsafe(24)
            try:
                cfg.save(p)
            except Exception:
                pass
        return cfg

    def set(self, key: str, value: Any) -> None:
        if key not in self.__dataclass_fields__:
            raise KeyError(key)
        cur = getattr(self, key)
        if isinstance(cur, bool):
            value = str(value).lower() in ("1", "true", "yes", "on")
        elif isinstance(cur, int) and not isinstance(cur, bool):
            value = int(value)
        elif isinstance(cur, float):
            value = float(value)
        elif isinstance(cur, list):
            value = value if isinstance(value, list) else str(value).split()
        else:
            value = str(value)
        setattr(self, key, value)
