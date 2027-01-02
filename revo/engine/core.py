"""revo's own engine: a GGUF run in this process by revo's compiled core.

No server, no second process, no port. The model file is memory-mapped and
used as it is stored (see `revo/native/fast.py` and `native/core/revocore.c`),
so starting takes about a second and the engine's own memory is the KV cache
plus a few megabytes.

Things this engine does because it owns the whole loop:

  * It keeps the tokens it has already read. A new turn is compared with them
    and only the part that differs is computed, so a conversation never
    re-reads its own history.
  * The state after the system prompt and tool definitions is written to disk
    once and loaded on later launches (int8, a few tens of MB).
  * It reports progress while reading a prompt, token by token.
  * Tool calls are parsed out of the stream as the model writes them.
"""
from __future__ import annotations

import asyncio
import os
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from ..config import Config, state_dir
from ..models import Plan
from .base import ChatChunk, Engine, GenParams

KV_BUDGET_GB = 2.0
CTX_FLOOR = 2048

# DeepSeek V4 writes its calls between these, several to a block
DSML = "\uff5cDSML\uff5c"
_TAGS = {
    "text": [("<think>", "think"), ("<tool_call>", "tool"), (f"<{DSML} calls>", "dsml")],
    "think": [("</think>", "text")],
    "tool": [("</tool_call>", "text")],
    "dsml": [(f"</{DSML} calls>", "text")],
}


def kv_per_token(g, c) -> int:
    """Bytes of conversation memory a token takes (for sizing the window)."""
    if g.arch == "deepseek41":
        # compressed keys from four layers, not a key and a value per layer
        ratios = [int(r) for r in g.kv("attention.compress_ratios") or []]
        width = c.head_dim + int(g.kv("attention.indexer.key_length", 0) or 0)
        n = int(sum(width * 4 / ratios[int(s)]
                    for s in g.kv("attention.kv_source_layers") or []
                    if int(s) < len(ratios) and ratios[int(s)]))
        if n:
            return n
    return c.n_layer * c.n_head_kv * (c.head_dim + 4) * 2


class _Cancelled(Exception):
    pass


class StreamSplitter:
    """Sorts streamed text into answer, reasoning and tool-call JSON.

    Tags can arrive split across tokens, so up to a tag's length is held back
    until it is clear whether a tag is forming.
    """

    def __init__(self, thinking: bool = False, tools: Optional[list] = None):
        self.schemas = tool_schemas(tools)
        self.mode = "think" if thinking else "text"
        self.buf = ""
        self.tool_buf = ""
        self.calls: list[dict] = []

    def _emit(self, kind: str, text: str, out: list) -> None:
        if not text:
            return
        if kind in ("tool", "dsml"):
            self.tool_buf += text
        else:
            out.append((kind, text))

    def _close_tool(self, out: Optional[list] = None) -> None:
        raw = self.tool_buf
        if self.mode == "dsml" or f"<{DSML} invoke" in raw:
            self.tool_buf = ""
            calls = parse_dsml_calls(raw)
            for call in calls:
                call["id"] = f"call_{len(self.calls) + 1}"
                self.calls.append(call)
            if not calls and raw.strip() and out is not None:
                out.append(("text", f"<{DSML} calls>" + raw + f"</{DSML} calls>"))
            return
        call = parse_tool_call(raw, self.schemas)
        self.tool_buf = ""
        if call is not None:
            call["id"] = f"call_{len(self.calls) + 1}"
            self.calls.append(call)
        elif raw.strip() and out is not None:
            # a call that cannot be read is shown as it came, not dropped: an
            # empty reply tells nobody what went wrong
            out.append(("text", "<tool_call>" + raw + "</tool_call>"))

    def feed(self, piece: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self.buf += piece
        while self.buf:
            tags = _TAGS[self.mode]
            hits = [(self.buf.find(t), t, nxt) for t, nxt in tags]
            hits = [h for h in hits if h[0] >= 0]
            if hits:
                i, tag, nxt = min(hits)
                self._emit(self.mode, self.buf[:i], out)
                self.buf = self.buf[i + len(tag):]
                if self.mode in ("tool", "dsml"):
                    self._close_tool(out)
                self.mode = nxt
                continue
            # no whole tag: keep back anything that could be the start of one
            hold = 0
            for tag, _ in tags:
                for k in range(min(len(tag) - 1, len(self.buf)), 0, -1):
                    if self.buf.endswith(tag[:k]):
                        hold = max(hold, k)
                        break
            cut = len(self.buf) - hold
            self._emit(self.mode, self.buf[:cut], out)
            self.buf = self.buf[cut:]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self._emit(self.mode, self.buf, out)
        self.buf = ""
        if self.mode in ("tool", "dsml") or self.tool_buf:
            self._close_tool(out)       # the model stopped before closing it
        return out


class HarmonySplitter:
    """The same job for gpt-oss, which writes in OpenAI's "harmony" layout.

    A reply is a run of messages, each `<|channel|>NAME ...<|message|>BODY`
    closed by `<|end|>`, `<|call|>` or `<|return|>`. Channel `analysis` is
    reasoning, `final` is the answer, and a header carrying
    `to=functions.NAME` makes the body the JSON arguments of a tool call.
    """

    _ENDS = ("<|end|>", "<|call|>", "<|return|>", "<|start|>")
    _MSG = "<|message|>"

    def __init__(self, thinking: bool = False):
        self.in_header = True          # the prompt ends at "<|start|>assistant"
        self.kind = "text"
        self.name = ""
        self.buf = ""
        self.tool_buf = ""
        self.calls: list[dict] = []

    def _open(self, header: str) -> None:
        m = re.search(r"to=(?:functions\.)?([\w.\-]+)", header)
        if m:
            self.kind, self.name = "tool", m.group(1)
        elif "analysis" in header:
            self.kind = "think"
        else:
            self.kind = "text"         # final, or a note before a tool call

    def _close(self) -> None:
        if self.kind == "tool":
            raw = self.tool_buf.strip()
            self.tool_buf = ""
            try:
                json.loads(raw)
            except Exception:
                a, b = raw.find("{"), raw.rfind("}")
                raw = raw[a:b + 1] if 0 <= a < b else json.dumps({"input": raw})
                try:
                    json.loads(raw)
                except Exception:
                    raw = json.dumps({"input": raw})
            self.calls.append({"id": f"call_{len(self.calls) + 1}",
                               "name": self.name, "arguments": raw})
        self.in_header, self.kind = True, "text"

    def _emit(self, text: str, out: list) -> None:
        if not text:
            return
        if self.kind == "tool":
            self.tool_buf += text
        else:
            out.append((self.kind, text))

    def feed(self, piece: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self.buf += piece
        while self.buf:
            if self.in_header:
                i = self.buf.find(self._MSG)
                if i < 0:
                    break                       # header still arriving
                self._open(self.buf[:i])
                self.buf = self.buf[i + len(self._MSG):]
                self.in_header = False
                continue
            hits = [(self.buf.find(t), t) for t in self._ENDS]
            hits = [h for h in hits if h[0] >= 0]
            if hits:
                i, tag = min(hits)
                self._emit(self.buf[:i], out)
                self.buf = self.buf[i + len(tag):]
                self._close()
                continue
            hold = 0
            for tag in self._ENDS:
                for k in range(min(len(tag) - 1, len(self.buf)), 0, -1):
                    if self.buf.endswith(tag[:k]):
                        hold = max(hold, k)
                        break
            cut = len(self.buf) - hold
            self._emit(self.buf[:cut], out)
            self.buf = self.buf[cut:]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        if not self.in_header:
            self._emit(self.buf, out)
            self._close()                # the stop token is not in the text
        self.buf = ""
        return out


def tool_schemas(tools: Optional[list]) -> dict:
    """{tool name: {parameter: its JSON-schema type}} from a tools list."""
    out: dict = {}
    for t in tools or []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        props = (f.get("parameters") or {}).get("properties") or {}
        if f.get("name"):
            out[f["name"]] = {k: (v or {}).get("type") for k, v in props.items()
                              if isinstance(v, dict)}
    return out


def _call_so_far(buf: str, tokens: int) -> dict:
    """What can be said of a tool call while it is still being written."""
    last = buf[buf.rfind(f"<{DSML} invoke"):] if f"<{DSML} invoke" in buf else buf
    m = re.search(r"<function=([^>\s]+)", buf) or re.search(r'invoke name="([^"]+)"', last) \
        or re.search(r'"name"\s*:\s*"([^"]+)"', buf)
    p = re.search(r"<parameter=(?:path|file_path|file|command|query)>\s*([^\n<]+)", buf) \
        or re.search(r'parameter name="(?:path|file_path|file|command|query)"[^>]*>\s*([^\n<]+)',
                     last) \
        or re.search(r'"(?:path|file_path|file|command|query)"\s*:\s*"([^"]+)"', buf)
    return {"name": m.group(1) if m else "", "about": p.group(1).strip() if p else "",
            "tokens": tokens, "lines": buf.count("\n")}


_FN_CALL = re.compile(r"<function=([^>\s]+)\s*>(.*)", re.S)
_FN_PARAM = re.compile(
    r"<parameter=([^>\s]+)\s*>(.*?)(?:</parameter>|(?=<parameter=)|</function>|\Z)", re.S)
_PLAIN_NUMBER = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?\Z")


def _parse_function_call(s: str, schemas: Optional[dict]) -> Optional[dict]:
    """The call format Qwen3-Coder, Qwen3.5 and later are taught:

        <function=name>
        <parameter=key>
        value, possibly many lines
        </parameter>
        </function>

    Values are text. One is turned into a number, a truth value, a list or
    an object only when the tool's own description says the parameter is one
    (or, for a tool not in the list, when it plainly is)."""
    m = _FN_CALL.search(s)
    if not m:
        return None
    name, body = m.group(1), m.group(2)
    types = (schemas or {}).get(name)
    args: dict = {}
    for pm in _FN_PARAM.finditer(body):
        key, val = pm.group(1), pm.group(2)
        if val.startswith("\n"):
            val = val[1:]
        if val.endswith("\n"):
            val = val[:-1]
        want = types.get(key) if types is not None else None
        v = val.strip()
        loose = types is None and (v in ("true", "false", "null")
                                   or _PLAIN_NUMBER.match(v) or v[:1] in "{[")
        if (want not in (None, "string") and want is not None) or loose:
            try:
                args[key] = json.loads(v)
                continue
            except Exception:
                pass
        args[key] = val
    return {"id": "", "name": name, "arguments": json.dumps(args, ensure_ascii=False)}


_DS_INVOKE = re.compile(
    rf'<{DSML} invoke name="([^"]*)"\s*>(.*?)(?:</{DSML} invoke>|(?=<{DSML} invoke)|\Z)', re.S)
_DS_PARAM = re.compile(
    rf'<{DSML} parameter name="([^"]*)"(?:\s+string="(true|false)")?\s*>'
    rf'(.*?)(?:</{DSML} parameter>|(?=<{DSML} parameter)|\Z)', re.S)


def parse_dsml_calls(raw: str) -> list[dict]:
    """DeepSeek V4's calls: any number of

        <|DSML| invoke name="tool">
        <|DSML| parameter name="key" string="true">text as it is</|DSML| parameter>
        <|DSML| parameter name="n" string="false">3</|DSML| parameter>
        </|DSML| invoke>

    (the bars are the full-width ones). string="false" marks a value written
    as JSON."""
    calls = []
    for m in _DS_INVOKE.finditer(raw):
        name, args = m.group(1).strip(), {}
        if not name:
            continue
        for pm in _DS_PARAM.finditer(m.group(2)):
            key, is_text, val = pm.group(1), pm.group(2) != "false", pm.group(3)
            if not is_text:
                try:
                    args[key] = json.loads(val.strip())
                    continue
                except Exception:
                    pass
            args[key] = val
        calls.append({"id": "", "name": name,
                      "arguments": json.dumps(args, ensure_ascii=False)})
    return calls


def parse_tool_call(raw: str, schemas: Optional[dict] = None) -> Optional[dict]:
    """`{"name": ..., "arguments": {...}}`, or the `<function=...>` form ->
    a call, or None if unusable."""
    s = raw.strip()
    if not s:
        return None
    if "<function=" in s:
        return _parse_function_call(s, schemas)
    a, b = s.find("{"), s.rfind("}")
    if a < 0:
        return None
    body = s[a:b + 1] if b > a else s[a:]
    obj = None
    for cand in (body, body + "}", body + "}}"):
        try:
            obj = json.loads(cand)
            break
        except Exception:
            continue
    if not isinstance(obj, dict):
        return None
    name = obj.get("name") or obj.get("function") or obj.get("tool")
    if not isinstance(name, str) or not name:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            json.loads(args)
        except Exception:
            args = json.dumps({"input": args})
    else:
        args = json.dumps(args if args is not None else {}, ensure_ascii=False)
    return {"id": "", "name": name, "arguments": args}


class _Word(str):
    """true / false / null in a tool call's arguments. A template that writes
    a value as text gets the word the model wrote (Python's own would be
    "False", which the model never wrote: it then read its own call back
    changed, and the cache parted from the prompt there); one that writes the
    arguments as JSON gets the value."""
    value: Any = None

    def __new__(cls, value):
        s = super().__new__(cls, "null" if value is None else "true" if value else "false")
        s.value = value
        return s

    def __bool__(self) -> bool:
        return bool(self.value)


def _json_default(x):
    if isinstance(x, _Word):
        return x.value
    raise TypeError(f"{type(x).__name__} is not JSON")


def _json_words(x):
    """_Word is text to json.dumps, which would quote it: put the values back."""
    if isinstance(x, _Word):
        return x.value
    if isinstance(x, dict):
        return {k: _json_words(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_words(v) for v in x]
    return x


def _same_turn(msg: dict, text: str, calls: list) -> bool:
    """Is this message the reply the engine itself gave (text and calls)?"""
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        return False
    content = msg.get("content")
    if not isinstance(content, str):
        content = "" if content is None else None
    if content is None or " ".join(content.split()) != " ".join((text or "").split()):
        return False
    theirs = msg.get("tool_calls") or []
    if len(theirs) != len(calls or []):
        return False

    def norm(c):
        fn = c.get("function") or c
        a = fn.get("arguments")
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except Exception:
                pass
        return fn.get("name"), a
    return all(norm(a) == norm(b) for a, b in zip(theirs, calls or []))


def splice_own_turn(cached: list[int], ids: list[int], prompt_len: int,
                    stops) -> Optional[list[int]]:
    """The prompt with the engine's last reply as it was generated.

    `cached` is the last prompt (its first prompt_len tokens) and the reply
    the model then gave; `ids` is the next prompt, in which that reply has
    been written out again from the conversation. The two seldom agree to
    the token (a number, a blank line, a word the template writes its own
    way), and the cache holds the first. So the first stays: what follows
    the reply in `ids` is put after `cached`. None when `ids` does not go on
    from that reply."""
    if prompt_len <= 0 or len(cached) <= prompt_len or len(ids) <= prompt_len \
            or cached[:prompt_len] != ids[:prompt_len]:
        return None
    if any(t in stops for t in cached[prompt_len:]):
        return None
    for j in range(prompt_len, len(ids)):
        if ids[j] in stops:               # where the reply ends in the new prompt
            return list(cached) + list(ids[j:])
    return None


def kv_budget_gb(ram_gb: float = 0.0) -> float:
    """How much memory the conversation cache may take on this machine:
    an eighth of the RAM, between 1 and 16 GB. A 64 GB Mac gets 8 GB of
    cache (a 150k-token window on a 30B); a 16 GB laptop gets 2."""
    if ram_gb <= 0:
        try:
            import psutil
            ram_gb = psutil.virtual_memory().total / 1e9
        except Exception:
            return KV_BUDGET_GB
    return max(1.0, min(16.0, ram_gb / 8.0))


def capped_ctx(want: int, per_token_bytes: int, budget_gb: float = KV_BUDGET_GB) -> int:
    """Largest context whose KV cache stays inside the budget."""
    if per_token_bytes <= 0:
        return max(CTX_FLOOR, min(want, 8192))
    afford = int(budget_gb * 1e9 // per_token_bytes)
    afford = max(CTX_FLOOR, afford - afford % 256)
    return max(CTX_FLOOR, min(want, afford))


def _common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class CoreEngine(Engine):
    """In-process inference on revo's compiled core."""

    name = "revo"

    def __init__(self, plan: Plan, model_path: Path, cfg: Config,
                 n_ctx: int = 0, threads: int = 0, experts: int = 0,
                 ram_cap_gb: float = 0.0):
        self.ram_cap_gb = float(ram_cap_gb or 0.0)
        from ..thermal import ThermalGuard
        from .. import power
        from ..thermal import _on_mains
        self.guard = ThermalGuard(
            pause_c=float(getattr(cfg, "temp_pause_c", 95.0) or 0.0),
            resume_c=float(getattr(cfg, "temp_resume_c", 85.0) or 0.0),
            rest_when_slow=bool(getattr(cfg, "rest_when_slow", False)),
            # with the battery settings lifted, a slow clock on battery
            # means what it means on mains
            on_mains=lambda: _on_mains() or power.lifted())
        pct = int(getattr(cfg, "hold_back_pct", 100) or 0)
        if 0 < pct < 100:
            def hold() -> None:
                if power.hold_back(pct):
                    # the clock's best is now the limit, not the old bursts
                    self.guard.best_speed = min(self.guard.best_speed, float(pct))
                    self._held_at = time.monotonic()
            self.guard.after_pause = hold
        self.plan = plan
        self.model_path = Path(model_path)
        self.cfg = cfg
        self.want_ctx = int(n_ctx or plan.ctx)
        self.threads = int(threads or getattr(cfg, "core_threads", 0) or 0)
        self.experts = int(experts or getattr(cfg, "experts", 0) or 0)
        self.model = None                 # revo.native.fast.FastModel
        self._template = None
        self._lock = asyncio.Lock()
        self._cached: list[int] = []      # tokens whose state is in the cache
        self._own: Optional[dict] = None  # the last reply given: see splice_own_turn
        self._load_seconds = 0.0
        self.n_ctx = self.want_ctx
        self.drafter = None               # revo.native.draft: guesses tokens ahead
        self.draft_notes: list[str] = []
        self.draft_stats = {"passes": 0, "plain": 0, "proposed": 0, "accepted": 0}

    # -- lifecycle ---------------------------------------------------------
    async def start(self, timeout: float = 900.0, on_log=None) -> None:
        from ..native.fast import load_model
        from ..native.gguf_file import GGUFFile
        from ..native.model import ModelConfig

        def load():
            g = GGUFFile(self.model_path)
            try:
                c = ModelConfig(g)
                per_token = kv_per_token(g, c)
                train = c.n_ctx_train
            finally:
                g.close()
            self.n_ctx = min(capped_ctx(self.want_ctx, per_token,
                                        kv_budget_gb()), train)
            return load_model(self.model_path, n_ctx=self.n_ctx,
                             n_threads=self.threads,
                             experts_used=self.experts,
                             ram_cap_gb=self.ram_cap_gb,
                             device=(os.environ.get("REVO_DEVICE", "")
                                     or str(getattr(self.cfg, "device", "auto") or "auto")))

        t0 = time.time()
        if getattr(self.cfg, "battery_full_speed", True):
            from .. import power
            await asyncio.to_thread(power.full_speed)
        await asyncio.to_thread(self.sweep_file_ctx)
        self.model = await asyncio.to_thread(load)
        if hasattr(self.model, "head_build"):
            await asyncio.to_thread(self.model.head_build)
        self._load_seconds = time.time() - t0
        self._template = self._build_template()
        await asyncio.to_thread(self._warm_experts)
        await asyncio.to_thread(self._start_drafter)
        if on_log:
            m = self.model
            kind = (f"{m.n_used} of {m.n_expert} experts per token"
                    if m.is_moe else "dense")
            on_log(f"revo engine ready in {self._load_seconds:.1f}s: "
                   f"{m.cfg.n_layer} layers, {kind}, "
                   f"{m.blas_threads} threads, context {m.n_ctx:,}")
            if m.on_gpu:
                on_log(f"running on the GPU: {m._gpu.describe()}")
            elif self._gpu_worth_a_line(m):
                on_log(f"running on the processor: {m.gpu_note}")
            if self.drafter is not None:
                from ..native import draft
                n = draft.ahead(self.cfg)
                on_log(f"drafting with {self.drafter.describe()}: "
                       + (f"{n} token{'s' if n != 1 else ''} ahead" if n
                          else "as many tokens ahead as pays, found while running")
                       + f", {self.drafter.ram_bytes / (1 << 20):.0f} MB more memory; "
                       f"every token is still the model's own choice")
            for note in self.draft_notes:
                on_log(f"drafting: {note}")

    def _start_drafter(self) -> None:
        """Use the model's drafter when it has one and can check several
        tokens in one pass. Any failure leaves plain decoding."""
        from ..native import draft
        self.drafter = None
        self.draft_notes = []
        m = self.model
        if m is None or not draft.enabled(self.cfg) or not hasattr(m, "make_drafter"):
            return
        small, why = draft.find_draft_model(
            self.cfg, spec=getattr(getattr(self, "plan", None), "model", None))
        try:
            self.drafter = m.make_drafter(draft_model=small, lookup=draft.lookup_enabled(),
                                          threads=draft.draft_threads(self.cfg))
        except Exception as e:
            self.drafter = None
            why = why or f"no drafter could be set up ({e})"
        # worth a line: a drafter that was asked for and is not there
        self.draft_notes = ([why] if why else []) + [
            n for n in getattr(m, "draft_notes", []) if "no draft head" not in n]

    def _speculator(self):
        """A Speculator for one reply, or None for plain decoding."""
        from ..native import draft
        m = self.model
        if self.drafter is None or not draft.enabled(self.cfg) or not m.can_multi():
            return None
        n = draft.ahead(self.cfg)
        spec = getattr(self, "_spec", None)
        if spec is None or spec.m is not m or spec.d is not self.drafter or self._spec_n != n:
            spec = self._spec = draft.Speculator(m, self.drafter, n)
            self._spec_n = n
        spec.begin()
        return spec

    @staticmethod
    def _gpu_worth_a_line(m) -> bool:
        """Say why the processor is running the model when there is a GPU
        that could have, or one was asked for. A machine with no GPU (or
        without the wgpu package) runs as it always has, without a remark."""
        note = getattr(m, "gpu_note", "")
        if not note:
            return False
        if getattr(m, "device_wanted", "") == "gpu":
            return True
        return not note.startswith(("no graphics processor", "the wgpu package"))

    # -- which experts were in memory, kept between runs -------------------
    def _hot_path(self) -> Path:
        import hashlib
        p = Path(self.model_path)
        key = f"{p.resolve()}|{p.stat().st_size}"
        d = state_dir() / "hot"
        d.mkdir(parents=True, exist_ok=True)
        return d / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")

    def _warm_experts(self) -> None:
        """Start reading back the experts that were in memory last time."""
        m = self.model
        try:
            if m is None or not getattr(m, "xc_slots", 0):
                return
            f = self._hot_path()
            if f.exists():
                m.warm(json.loads(f.read_text()))
        except Exception:
            pass                          # only a head start; never an error

    def _save_hot_experts(self) -> None:
        m = self.model
        try:
            if m is None or not getattr(m, "xc_slots", 0):
                return
            hot = m.hot_experts()
            if sum(len(h) for h in hot) >= 8 * len(hot):
                self._hot_path().write_text(json.dumps(hot))
        except Exception:
            pass

    async def stop(self) -> None:
        await asyncio.to_thread(self._park_file_ctx)
        await asyncio.to_thread(self._save_hot_experts)
        m, self.model = self.model, None
        self._cached = []
        self.drafter = self._spec = None  # closed with the model
        if m is not None:
            await asyncio.to_thread(m.close)
        from .. import power
        await asyncio.to_thread(power.restore)   # the system's settings, as they were
        home = getattr(self, "_fctx_home", None)
        if home is not None:
            import shutil
            if getattr(self, "_fctx_small", False):
                # the tokens in use are saved small; the full-size files go
                for d in list(home.iterdir()):
                    if d.is_dir():
                        shutil.rmtree(d, ignore_errors=True)
            elif not (home / "meta.json").is_file():
                shutil.rmtree(home, ignore_errors=True)    # nothing to resume
            try:
                (home / "owner.pid").unlink(missing_ok=True)
            except Exception:
                pass
        self._fctx_home = self._fctx_dir = None

    def _park_file_ctx(self) -> None:
        """On a clean quit, leave the session's window as a small file with
        only the tokens in use, instead of the full-size one."""
        self._fctx_small = False
        m = self.model
        home = getattr(self, "_fctx_home", None)
        if m is None or home is None or not m.cache_in_file \
                or not getattr(m, "keep_cache_files", False):
            return
        n = min(m.pos, len(self._cached))
        if n <= 0:
            return
        try:
            m.save_state(home / "state.kv", self._cached[:n])
            meta = dict(self._file_ctx_ident(), tokens=self._cached[:n],
                        n_ctx=m.n_ctx, form="small", saved=time.time())
            tmp = home / "meta.json.tmp"
            tmp.write_text(json.dumps(meta))
            os.replace(tmp, home / "meta.json")
            self._fctx_small = True
            m.keep_cache_files = False       # the full-size files may go
        except Exception:
            self.checkpoint_file_ctx()       # could not shrink: keep them as they are

    async def health(self) -> bool:
        return self.model is not None

    # A window file belongs to a session, so that the session can be taken
    # up again: it is kept when revo quits and when revo dies. What bounds
    # the disk it takes: quitting shrinks it to the tokens actually used,
    # `/filectx off` deletes it, and only the newest few are kept.
    FILE_CTX_KEEP = 6               # sessions whose window is kept
    FILE_CTX_DAYS = 30              # ... and for how long

    @classmethod
    def sweep_file_ctx(cls) -> int:
        """Delete window files nobody will come back for: those of sessions
        beyond the newest FILE_CTX_KEEP or older than FILE_CTX_DAYS, and
        nameless ones (made outside a session) whose process is gone.
        Returns how many folders were removed. One in use is never touched."""
        import shutil
        from ..config import revo_home
        root = revo_home() / "state" / "filectx"
        if not root.is_dir():
            return 0
        try:
            import psutil
            alive = psutil.pid_exists
        except Exception:
            return 0                       # cannot tell what is in use: leave all
        n = 0
        kept = []
        for d in root.iterdir():
            if not d.is_dir():
                continue
            owner = cls._file_ctx_owner(d)
            if owner and owner != os.getpid() and alive(owner):
                continue                   # another revo is using it
            if d.name.startswith("pid-"):
                if owner != os.getpid():
                    shutil.rmtree(d, ignore_errors=True)
                    n += not d.exists()
                continue
            if (d / "meta.json").is_file():
                kept.append(d)
            elif owner != os.getpid():     # no record of what is in it: useless
                shutil.rmtree(d, ignore_errors=True)
                n += not d.exists()
        kept.sort(key=lambda q: (q / "meta.json").stat().st_mtime, reverse=True)
        cutoff = time.time() - cls.FILE_CTX_DAYS * 86400
        for i, d in enumerate(kept):
            if cls._file_ctx_owner(d) == os.getpid():
                continue
            if i >= cls.FILE_CTX_KEEP or (d / "meta.json").stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
                n += not d.exists()
        return n

    @staticmethod
    def _file_ctx_owner(folder: Path) -> int:
        try:
            return int((folder / "owner.pid").read_text().strip())
        except Exception:
            return 0

    def _file_ctx_dir(self, session: str = "") -> Path:
        from ..config import revo_home
        import re as _re
        name = _re.sub(r"[^A-Za-z0-9_.-]", "_", session)[:80] if session \
            else f"pid-{os.getpid()}-{id(self):x}"
        return revo_home() / "state" / "filectx" / name

    def _file_ctx_ident(self) -> dict:
        st = self.model_path.stat()
        return {"model": self.model_path.name, "size": st.st_size,
                "experts": int(self.model.n_used)}

    def checkpoint_file_ctx(self) -> None:
        """Record which tokens the window file holds, so that a later run
        (after a quit, or after a crash) can take it up. Cheap; done after
        every reply."""
        m = self.model
        home = getattr(self, "_fctx_home", None)
        sub = getattr(self, "_fctx_dir", None)
        if m is None or home is None or sub is None or not m.cache_in_file \
                or not getattr(m, "keep_cache_files", False):
            return
        try:
            m.flush_cache()
            n = min(m.pos, len(self._cached))
            meta = dict(self._file_ctx_ident(), tokens=self._cached[:n],
                        n_ctx=m.n_ctx, form="maps", dir=sub.name,
                        saved=time.time())
            tmp = home / "meta.json.tmp"
            tmp.write_text(json.dumps(meta))
            os.replace(tmp, home / "meta.json")
            (home / "state.kv").unlink(missing_ok=True)   # the maps are newer
        except Exception:
            pass

    async def resume_file_ctx(self, session: str) -> dict:
        """Take up the window file a session left behind. Returns
        {"tokens": n, "window": n_ctx} when it did, {} when there is none or
        it does not belong to this model (it is then left alone)."""
        if self.model is None or not session or self.model.on_gpu:
            return {}
        folder = self._file_ctx_dir(session)
        try:
            meta = json.loads((folder / "meta.json").read_text())
        except Exception:
            return {}
        ident = self._file_ctx_ident()
        if any(meta.get(k) != v for k, v in ident.items()):
            return {}
        owner = self._file_ctx_owner(folder)
        if owner and owner != os.getpid():
            try:
                import psutil
                if psutil.pid_exists(owner):
                    return {}              # open in another revo
            except Exception:
                return {}
        tokens = [int(t) for t in meta.get("tokens") or []]
        async with self._lock:
            m = self.model
            if m.pos != 0 and self._cached:
                m.reset()
                self._cached = []
            ok = False
            sub = None
            if meta.get("form") == "small":
                # a clean quit left only the tokens in use: make the window
                # file again and fill it from them
                plan = self.file_ctx_plan(int(meta.get("n_ctx") or 0))
                if plan["ok"] and plan["tokens"] > len(tokens):
                    sub = folder / f"w{int(time.time() * 1000):x}"
                    await asyncio.to_thread(m.recache, plan["tokens"], sub)
                    got = await asyncio.to_thread(m.load_state, folder / "state.kv")
                    ok = bool(got) and got == tokens
            elif tokens and meta.get("dir"):
                sub = folder / str(meta["dir"])
                ok = await asyncio.to_thread(m.attach_cache, sub, len(tokens))
            if ok:
                self._fctx_dir = sub
            if not ok:
                if m.cache_in_file:
                    await asyncio.to_thread(m.recache, self.n_ctx, None)
                m.reset()
                self._cached = []
                self._fctx_dir = None
                return {}
            self._fctx_home = folder
            m.keep_cache_files = True
            (folder / "owner.pid").write_text(str(os.getpid()))
            self._cached = list(tokens)
            self.n_ctx = m.n_ctx
            return {"tokens": len(tokens), "window": m.n_ctx}

    # -- the conversation cache in a file ------------------------------------
    def file_ctx_plan(self, want: int = 0) -> dict:
        """What a file-held window of `want` tokens (0 = as large as allowed)
        would be: its size in tokens and on disk, and why it was limited."""
        import shutil
        from ..config import revo_home
        m = self.model
        per = m.cache_bytes_per_token()
        top = m.max_window()
        state = revo_home() / "state"
        state.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(state).free
        # leave 10 GB, and never take more than a quarter of what is free
        room = max(0, min(free - (10 << 30), free // 4))
        by_disk = int(room // per)
        n = min(want or top, top, by_disk)
        if n >= 1024:
            n -= n % 256
        why = ""
        if n < (want or top):
            why = ("the model's own limit" if top <= by_disk
                   else "free disk space")
        return {"tokens": n, "gb": n * per / 1e9, "limit": why,
                "model_max": top, "free_gb": free / 1e9,
                "ok": n >= max(min(CTX_FLOOR, top), m.pos + 1)}

    async def set_file_ctx(self, on: bool, want: int = 0, session: str = "") -> dict:
        """Hold the conversation cache in a file (on) or in memory (off).
        Nothing read so far is lost. With a session name the file is kept
        for that session to be resumed. Returns what was set."""
        if self.model is None:
            raise RuntimeError("engine not started")
        import shutil
        async with self._lock:
            m = self.model
            if on:
                plan = self.file_ctx_plan(want)
                if not plan["ok"]:
                    raise RuntimeError(
                        f"not enough free disk for a file-held context "
                        f"({plan['free_gb']:.0f} GB free)")
                home = self._file_ctx_dir(session)
                old_home = getattr(self, "_fctx_home", None)
                # a fresh folder inside the session's, so that a window being
                # replaced is never written over while it is still in use
                folder = home / f"w{int(time.time() * 1000):x}"
                n = await asyncio.to_thread(m.recache, plan["tokens"], folder)
                for d in list(home.iterdir()):
                    if d != folder and d.name not in ("owner.pid",):
                        shutil.rmtree(d, ignore_errors=True) if d.is_dir() \
                            else d.unlink(missing_ok=True)
                if old_home is not None and old_home != home:
                    shutil.rmtree(old_home, ignore_errors=True)
                (home / "owner.pid").write_text(str(os.getpid()))
                self._fctx_home, self._fctx_dir = home, folder
                m.keep_cache_files = bool(session)
                if session:
                    self.checkpoint_file_ctx()
            else:
                c = m.cfg
                per_token = kv_per_token(m.file, c)
                fit = min(capped_ctx(want or self.want_ctx, per_token,
                                     kv_budget_gb()), m.max_window())
                if m.pos + 1 > fit:
                    raise RuntimeError(
                        f"the conversation holds {m.pos:,} tokens and memory "
                        f"has room for {fit:,}: /compact or /clear first")
                n = await asyncio.to_thread(m.recache, fit, None)
                home = getattr(self, "_fctx_home", None)
                if home is not None:       # asked to leave the file: delete it
                    shutil.rmtree(home, ignore_errors=True)
                self._fctx_home = self._fctx_dir = None
                m.keep_cache_files = False
            self.n_ctx = n
            return {"tokens": n, "in_file": m.cache_in_file,
                    "gb": n * m.cache_bytes_per_token() / 1e9}

    async def props(self) -> dict:
        if self.model is None:
            return {}
        m = self.model
        c = m.cfg
        return {
            "engine": "revo", "arch": c.arch, "n_ctx": m.n_ctx,
            "n_layer": c.n_layer, "n_head": c.n_head,
            "n_head_kv": c.n_head_kv, "head_dim": c.head_dim,
            "n_vocab": c.n_vocab, "moe": m.is_moe,
            "experts": m.n_expert, "experts_used": m.n_used,
            "threads": m.blas_threads,
            "kv_bytes_per_token": m.kv_bytes_per_token,
            "cached_tokens": len(self._cached),
            "load_seconds": round(self._load_seconds, 2),
        }

    # -- prompt formatting -------------------------------------------------
    def _build_template(self):
        raw = self.model.file.meta.get("tokenizer.chat_template")
        if not raw:
            return None
        self._tmpl_words = DSML not in raw
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
            env: Any = ImmutableSandboxedEnvironment(
                trim_blocks=True, lstrip_blocks=True)

            # As the templates' authors have it (Hugging Face's): jinja's own
            # writes < > & ' as \u003c and so on, and refuses the arguments
            # Step's template passes, which lost it its tool format
            def tojson(x, ensure_ascii=False, indent=None, separators=None,
                       sort_keys=False):
                return json.dumps(_json_words(x), ensure_ascii=ensure_ascii,
                                  indent=indent, separators=separators,
                                  sort_keys=sort_keys, default=_json_default)
            env.filters["tojson"] = tojson

            def raise_exception(msg):
                raise ValueError(msg)
            env.globals["raise_exception"] = raise_exception
            env.globals["strftime_now"] = lambda f: time.strftime(f)
            return env.from_string(raw)
        except Exception:
            return None

    @staticmethod
    def _for_template(messages: list[dict], words: bool = True) -> list[dict]:
        """Tool-call arguments arrive as JSON text; templates want objects.
        words=False: true/false/null stay values (DeepSeek's template asks
        each argument whether it is text)."""
        out = []
        for m in messages:
            tcs = m.get("tool_calls")
            if not tcs:
                out.append(m)
                continue
            fixed = []
            for tc in tcs:
                fn = dict(tc.get("function") or
                          {"name": tc.get("name"), "arguments": tc.get("arguments")})
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        fn["arguments"] = json.loads(a)
                    except Exception:
                        fn["arguments"] = {"input": a}
                if words and isinstance(fn.get("arguments"), dict):
                    fn["arguments"] = {
                        k: _Word(v) if v is None or isinstance(v, bool) else v
                        for k, v in fn["arguments"].items()}
                fixed.append({"type": "function", "id": tc.get("id", ""),
                              "function": fn})
            mm = dict(m)
            mm["tool_calls"] = fixed
            out.append(mm)
        return out

    @staticmethod
    def _encode_prompt(tok, prompt: str) -> list[int]:
        """The prompt as tokens, with one start token: many templates (Llama,
        DeepSeek, Step) write it themselves, and the tokenizer adds it too."""
        ids = tok.encode(prompt)
        bos = tok.bos_id
        if tok.add_bos and bos is not None and ids[:2] == [int(bos)] * 2:
            del ids[0]
        return ids

    def _render(self, messages: list[dict], params: GenParams,
                tools: Optional[list]) -> str:
        msgs = self._for_template(messages, words=getattr(self, "_tmpl_words", True))
        if self._template is not None:
            try:
                kw: dict = dict(messages=msgs, tools=tools or None,
                                add_generation_prompt=True)
                tok = self.model.tok if self.model is not None else None
                if tok is not None:
                    # DeepSeek and Llama templates write these themselves
                    for key, tid in (("bos_token", tok.bos_id),
                                     ("eos_token", tok.eos_id)):
                        kw[key] = (tok.tokens[int(tid)] if tid is not None
                                   and 0 <= int(tid) < len(tok.tokens) else "")
                if params.thinking is not None:
                    kw["enable_thinking"] = bool(params.thinking)
                if self.model is not None and getattr(self.model, "gpt_oss", False):
                    # gpt-oss always reasons; the dial is how much
                    kw["reasoning_effort"] = ("medium" if params.thinking
                                              else "low")
                return self._template.render(**kw)
            except Exception:
                pass
        return self._render_chatml(msgs, params, tools)

    @staticmethod
    def _render_chatml(messages, params, tools) -> str:
        """Qwen's own format written out by hand, for files with no template."""
        parts = []
        msgs = list(messages)
        system = ""
        if msgs and msgs[0].get("role") == "system":
            system = msgs.pop(0).get("content") or ""
        if tools:
            system += ("\n\n# Tools\n\nYou may call one or more functions to "
                       "assist with the user query.\n\nYou are provided with "
                       "function signatures within <tools></tools> XML tags:\n"
                       "<tools>\n"
                       + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
                       + "\n</tools>\n\nFor each function call, return a json "
                       "object with function name and arguments within "
                       "<tool_call></tool_call> XML tags:\n<tool_call>\n"
                       '{"name": <function-name>, "arguments": <args-json-object>}'
                       "\n</tool_call>")
        if system:
            parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
        for m in msgs:
            role = m.get("role", "user")
            content = m.get("content") or ""
            if role == "tool":
                parts.append("<|im_start|>user\n<tool_response>\n"
                             f"{content}\n</tool_response><|im_end|>\n")
                continue
            body = content
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                body += ("\n<tool_call>\n" + json.dumps(
                    {"name": fn.get("name"), "arguments": _json_words(fn.get("arguments"))},
                    ensure_ascii=False) + "\n</tool_call>")
            parts.append(f"<|im_start|>{role}\n{body}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        if params.thinking is False:
            parts.append("<think>\n\n</think>\n\n")
        return "".join(parts)

    # -- generation --------------------------------------------------------
    HOLD_SECONDS = 600.0      # a heat limit comes off after this long without a pause

    def _keep_power(self) -> None:
        """Every few seconds while generating: put the full-speed settings
        back if the system's own power manager has moved them, and take the
        heat limit off once the machine has stayed cool for ten minutes."""
        now = time.monotonic()
        if now < getattr(self, "_power_next", 0.0):
            return
        self._power_next = now + 5.0
        try:
            from .. import power
            if getattr(self.cfg, "battery_full_speed", True):
                power.full_speed()
            if power.held() and now - getattr(self, "_held_at", now) > self.HOLD_SECONDS:
                power.release_hold()
        except Exception:
            pass

    def _cool_down(self, report=None, cancel=None) -> float:
        """Wait here while the machine is too hot. Returns the seconds waited."""
        self._keep_power()
        if not self.guard.on:
            return 0.0
        from ..thermal import pause_label

        def tell(p: dict) -> None:
            if report:
                report({"thermal": dict(p, label=pause_label(p))})
        return self.guard.check(cancel=cancel, notify=tell)

    def _read(self, ids: list[int], report=None, cancel=None):
        """Bring the cache to `ids`, computing only what it does not hold.

        Returns (logits for the last token, tokens reused).
        """
        m = self.model
        keep = _common_prefix(self._cached, ids)
        keep = min(keep, len(ids) - 1, m.pos)      # always evaluate one token
        keep = m.truncate(keep)     # may land earlier for a model with running state
        self._cached = self._cached[:keep]
        todo = ids[keep:]
        total = len(ids)

        def on_progress(done: int, n: int) -> None:
            self._cached = ids[:keep + done]
            self._cool_down(report, cancel)
            if cancel is not None and cancel.is_set():
                raise _Cancelled()
            if report:
                report({"processed": keep + done, "total": total, "cache": keep})

        if report:
            report({"processed": keep, "total": total, "cache": keep})
        # A long prompt is read 512 tokens at a time and reports only between
        # those, a minute apart on a slow day; the system's power manager
        # rewrites the full-speed settings more often than that. So they are
        # looked after from the side while the reading goes on.
        reading = threading.Event()

        def keep_power() -> None:
            while not reading.wait(5.0):
                self._power_next = 0.0
                self._keep_power()

        if len(todo) >= 64:
            self._power_next = 0.0
            self._keep_power()
            threading.Thread(target=keep_power, daemon=True).start()
        try:
            logits = m.forward(todo, on_progress=on_progress)
        finally:
            reading.set()
        self._cached = list(ids)
        return logits, keep

    async def chat(self, messages: list[dict], params: GenParams,
                   tools: Optional[list] = None) -> AsyncIterator[ChatChunk]:
        if self.model is None:
            raise RuntimeError("engine not started")
        from ..native.sampling import Sampler

        async with self._lock:
            prompt = self._render(messages, params, tools)
            tok = self.model.tok
            ids = await asyncio.to_thread(self._encode_prompt, tok, prompt)
            own, self._own = self._own, None
            if own and len(self._cached) == own["end"] and len(messages) > own["n"] \
                    and _same_turn(messages[own["n"]], own["text"], own["calls"]):
                kept = splice_own_turn(self._cached, ids, own["prompt_len"], tok.stop_ids())
                if kept is not None:
                    ids = kept
            budget = self.model.n_ctx - len(ids) - 1
            if budget <= 0:
                raise RuntimeError(
                    f"prompt is {len(ids):,} tokens but the context is "
                    f"{self.model.n_ctx:,}")
            # no limit of its own (0): a reply ends when the model ends it
            n_max = max(1, min(params.max_tokens, budget) if params.max_tokens > 0 else budget)
            sampler = Sampler(
                temperature=params.temperature, top_p=params.top_p,
                top_k=params.top_k, min_p=params.min_p,
                repeat_penalty=params.repeat_penalty,
                presence_penalty=params.presence_penalty, seed=params.seed)
            stops = tok.stop_ids()
            stop_strings = [s for s in (params.stop or []) if s]

            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()
            cancel = threading.Event()

            def put(kind: str, payload) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

            def work() -> None:
                produced: list[int] = []
                spec = None
                try:
                    spec = self._speculator()
                    t0 = time.perf_counter()
                    hot0 = self.guard.paused_seconds
                    logits, reused = self._read(
                        ids, report=lambda p: put("progress", p), cancel=cancel)
                    if spec is not None and len(self._cached) == self.model.pos:
                        # a drafter that works from the conversation (looking
                        # back in it, or a small model reading along) is told
                        # all of it; a small model reads the prompt here
                        spec.sync(self._cached)
                    # time spent waiting to cool is not reading time
                    t_read = max(0.0, time.perf_counter() - t0
                                 - (self.guard.paused_seconds - hot0))
                    hot0 = self.guard.paused_seconds
                    put("read", {"seconds": t_read, "reused": reused})

                    # from here on only the sampler looks at the scores
                    if hasattr(self.model, "head_for"):
                        self.model.head_for(sampler)
                    t0 = time.perf_counter()
                    shown = 0
                    raw = bytearray()       # the reply's bytes so far
                    tail = max((len(s) for s in stop_strings), default=0)
                    reason = "length"
                    for _ in range(n_max):
                        if cancel.is_set():
                            reason = "cancelled"
                            break
                        nxt = int(sampler(logits[-1], recent=produced))
                        if nxt in stops:
                            reason = "stop"
                            break
                        produced.append(nxt)
                        # A character can span tokens, and decoding token by
                        # token would turn its halves into replacement marks:
                        # so the bytes are kept and decoded together. Adding
                        # one token's bytes costs the same at token 10 and at
                        # token 5,000; decoding the id list again did not.
                        raw += tok.decode_bytes(nxt)
                        text = raw.decode("utf-8", "replace")
                        if not text.endswith("�"):
                            piece = text[shown:]
                            if piece:
                                put("token", piece)
                            # a stop string can only be new if it ends in this piece
                            seen = text[max(0, shown - tail):] if tail else ""
                            shown = len(text)
                            if stop_strings and any(s in seen for s in stop_strings):
                                reason = "stop"
                                break
                        # with a drafter the scores may already be there:
                        # the token was guessed and checked a pass ago
                        logits = spec.step(nxt) if spec else self.model.forward([nxt])
                        self._cached.append(nxt)
                        self._cool_down(lambda p: put("progress", p), cancel)
                    drafted = spec.stats() if spec else None
                    put("done", {"n": len(produced), "draft": drafted,
                                 "seconds": max(0.0, time.perf_counter() - t0
                                                - (self.guard.paused_seconds - hot0)),
                                 "paused_seconds": self.guard.paused_seconds - hot0,
                                 "prompt_n": len(ids), "read_seconds": t_read,
                                 "reused": reused, "stop_reason": reason})
                except _Cancelled:
                    put("done", {"n": 0, "seconds": 0.0, "prompt_n": len(ids),
                                 "read_seconds": 0.0, "reused": 0,
                                 "stop_reason": "cancelled"})
                except Exception as e:
                    put("error", e)
                finally:
                    if hasattr(self.model, "head_for"):
                        self.model.head_for(None)
                    if spec is not None:
                        spec.finish()
                        for k, v in spec.stats().items():
                            if k in self.draft_stats:
                                self.draft_stats[k] += v
                    # whatever happened, the record must match the cache
                    self._cached = self._cached[:self.model.pos]
                    self.checkpoint_file_ctx()

            task = asyncio.create_task(asyncio.to_thread(work))
            starts_thinking = prompt.rstrip().endswith("<think>")
            split = (HarmonySplitter() if getattr(self.model, "gpt_oss", False)
                     else StreamSplitter(thinking=starts_thinking, tools=tools))
            said: list = []
            n_call = 0
            try:
                while True:
                    kind, payload = await queue.get()
                    if kind == "progress":
                        yield ChatChunk(progress=dict(payload))
                    elif kind == "read":
                        yield ChatChunk(progress={"read": True})
                    elif kind == "error":
                        raise payload
                    elif kind == "token":
                        for k, text in split.feed(payload):
                            yield (ChatChunk(reasoning=text) if k == "think"
                                   else ChatChunk(text=text))
                            said.append((k, text))
                        if getattr(split, "tool_buf", ""):
                            # a call is being written and none of it shows:
                            # a file of 3,000 tokens is ten minutes of that
                            n_call += 1
                            yield ChatChunk(progress={"tool_call": _call_so_far(
                                split.tool_buf, n_call)})
                        else:
                            n_call = 0
                    elif kind == "done":
                        for k, text in split.flush():
                            yield (ChatChunk(reasoning=text) if k == "think"
                                   else ChatChunk(text=text))
                            said.append((k, text))
                        d = dict(payload)
                        if d["stop_reason"] == "stop" and d["n"] > 0 \
                                and len(self._cached) == len(ids) + d["n"]:
                            self._own = {
                                "n": len(messages), "prompt_len": len(ids),
                                "end": len(self._cached), "calls": list(split.calls),
                                "text": "".join(t for k, t in said if k != "think")}
                        secs = max(d["seconds"], 1e-9)
                        new = d["prompt_n"] - d["reused"]
                        reason = d["stop_reason"]
                        if split.calls and reason != "cancelled":
                            reason = "tool_calls"
                        yield ChatChunk(
                            done=True, stop_reason=reason,
                            tool_calls=list(split.calls),
                            usage={"prompt_tokens": d["prompt_n"],
                                   "completion_tokens": d["n"],
                                   "total_tokens": d["prompt_n"] + d["n"]},
                            timings={
                                **({"draft_proposed": d["draft"]["proposed"],
                                    "draft_accepted": d["draft"]["accepted"],
                                    "draft_passes": d["draft"]["passes"]}
                                   if d.get("draft") else {}),
                                "predicted_per_second": d["n"] / secs,
                                "predicted_n": d["n"],
                                "prompt_n": new,
                                "cache_n": d["reused"],
                                "prompt_per_second": (
                                    new / d["read_seconds"]
                                    if d["read_seconds"] > 0 else 0.0),
                            })
                        return
            finally:
                cancel.set()
                if not task.done():
                    try:
                        await asyncio.wait_for(asyncio.shield(task), 30)
                    except Exception:
                        pass

    # -- the prompt prefix, kept on disk -----------------------------------
    def _slots_dir(self) -> Path:
        d = state_dir() / "slots"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _prefix_tokens(self, system: str, tools: Optional[list]) -> list[int]:
        """The tokens every conversation with this system prompt starts with."""
        # worked out once per system prompt: a server asks on every request
        memo = self.__dict__.setdefault("_prefix_memo", {})
        key = self.prefix_key(system, tools)
        if key in memo:
            return list(memo[key])
        got = self._prefix_tokens_now(system, tools)
        if len(memo) >= 4:
            memo.pop(next(iter(memo)))
        memo[key] = got
        return list(got)

    def _prefix_tokens_now(self, system: str, tools: Optional[list]) -> list[int]:
        params = GenParams(thinking=False)
        tok = self.model.tok
        a = self._encode_prompt(tok, self._render(
            [{"role": "system", "content": system},
             {"role": "user", "content": "alpha"}], params, tools))
        b = self._encode_prompt(tok, self._render(
            [{"role": "system", "content": system},
             {"role": "user", "content": "<context>\nzulu"}], params, tools))
        return a[:_common_prefix(a, b)]

    def prefix_key(self, system: str, tools: Optional[list]) -> str:
        h = hashlib.sha1()
        try:
            st = self.model_path.stat()
            h.update(f"{self.model_path.name}:{st.st_size}:{int(st.st_mtime)}".encode())
        except Exception:
            h.update(str(self.model_path).encode())
        h.update(f"|core|{self.model.n_used if self.model else 0}|".encode())
        h.update(system.encode("utf-8", "replace"))
        h.update(json.dumps(tools or [], sort_keys=True).encode())
        return h.hexdigest()[:20]

    async def warm_prefix(self, system: str, tools: Optional[list],
                          on_progress=None) -> dict:
        """Load the state after the system prompt from disk, or compute and
        save it. Returns {"source": "disk"|"computed"|"none", "seconds",
        "tokens"}."""
        if self.model is None:
            return {"source": "none", "seconds": 0.0, "tokens": 0}
        t0 = time.perf_counter()
        f = self._slots_dir() / f"prefix-{self.prefix_key(system, tools)}.kv"
        async with self._lock:
            want = await asyncio.to_thread(self._prefix_tokens, system, tools)
            if not want:
                return {"source": "none", "seconds": 0.0, "tokens": 0}
            if len(want) >= self.model.n_ctx:
                return {"source": "none", "seconds": 0.0, "tokens": len(want)}
            if self._cached[:len(want)] == want:
                # already there, e.g. a resumed session's window
                return {"source": "resumed", "seconds": 0.0, "tokens": len(want)}
            if f.is_file():
                got = await asyncio.to_thread(self.model.load_state, f)
                if got == want:
                    self._cached = list(got)
                    try:
                        f.touch()
                    except Exception:
                        pass
                    return {"source": "disk", "tokens": len(want),
                            "seconds": time.perf_counter() - t0}
                self.model.reset()
                self._cached = []
            loop = asyncio.get_running_loop()

            def report(p: dict) -> None:
                if on_progress:
                    loop.call_soon_threadsafe(on_progress, dict(p))
            try:
                await asyncio.to_thread(self._read, want, report, None)
                await asyncio.to_thread(self.model.save_state, f, want)
            except Exception:
                return {"source": "none", "tokens": len(want),
                        "seconds": time.perf_counter() - t0}
            try:
                old = sorted(self._slots_dir().glob("prefix-*.kv"),
                             key=lambda q: q.stat().st_mtime, reverse=True)[6:]
                for q in old:
                    q.unlink()
            except Exception:
                pass
            return {"source": "computed", "tokens": len(want),
                    "seconds": time.perf_counter() - t0}

    async def save_slot(self, slot: int, name: str) -> bool:
        if self.model is None:
            return False
        try:
            async with self._lock:
                await asyncio.to_thread(
                    self.model.save_state, self._slots_dir() / (name + ".kv"),
                    list(self._cached))
            return True
        except Exception:
            return False

    async def restore_slot(self, slot: int, name: str) -> bool:
        if self.model is None:
            return False
        f = self._slots_dir() / (name + ".kv")
        if not f.is_file():
            return False
        async with self._lock:
            got = await asyncio.to_thread(self.model.load_state, f)
            self._cached = list(got)
        return bool(got)

    # -- odds and ends -----------------------------------------------------
    async def tokenize(self, text: str) -> list[int]:
        if self.model is None:
            raise RuntimeError("engine not started")
        return await asyncio.to_thread(self.model.tok.encode, text)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """One unit-length vector per text: the last token's final state.

        Meant for an embedding model (Qwen3-Embedding pools this way and
        expects its end-of-text token last). It clears the conversation
        cache, so use a separate engine for chat.
        """
        if self.model is None:
            raise RuntimeError("engine not started")
        tok = self.model.tok
        end = tok.eos_id if tok.eos_id is not None else tok.eot_id
        out: list[list[float]] = []
        async with self._lock:
            self._cached = []
            for text in texts:
                ids = await asyncio.to_thread(tok.encode, text or " ")
                ids = ids[:self.model.n_ctx - 1]
                if end is not None and (not ids or ids[-1] != int(end)):
                    ids.append(int(end))
                vec = await asyncio.to_thread(self.model.hidden_last, ids)
                out.append([float(x) for x in vec])
        return out
