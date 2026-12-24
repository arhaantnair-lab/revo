"""Unbounded conversation length over a finite KV cache.

Four layers, cheapest first:

1. **Live window** - recent turns verbatim. The engine keeps the state of the
   tokens it has already read, so an unchanged prefix is never re-processed and prefill
   cost is proportional to what is *new*, not to history length.
2. **Spill** - tool output above a threshold goes to the artifact store and is
   replaced by a preview plus an id. Agentic sessions die of giant tool output
   far more often than of long chat.
3. **Chronicle** - when the window fills, the oldest turns are summarised by
   the small fast model into a running digest and the originals go to memory.
4. **Retrieval** - the full text stays searchable; `recall` pulls any of it
   back on demand.

The constraint that shapes all of this: **the prompt prefix must stay stable**.
Re-ranking or re-injecting retrieved passages each turn would change the prefix
and throw away the KV cache, costing a full re-prefill -- on a 30 GB/s machine
with 40K tokens of history that is tens of seconds per turn. So retrieved
context is *appended once, permanently*, and only compaction (rare) rewrites
the prefix.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .memory import ArtifactStore, Memory


@dataclass
class Turn:
    role: str                       # system | user | assistant | tool
    content: str = ""
    tool_calls: list = field(default_factory=list)
    tool_call_id: str = ""
    name: str = ""
    tokens: int = 0
    ts: float = field(default_factory=time.time)
    pinned: bool = False
    artifact: str = ""
    kind: str = "turn"              # turn | chronicle | retrieval | tool
    # what the model reasoned before this reply. A chat format shows it back
    # to the model for the steps of the task in hand and drops it afterwards;
    # without it the prompt differs from what the model wrote, and everything
    # the engine had already read has to be read again.
    reasoning: str = ""

    def to_message(self) -> dict:
        m: dict = {"role": self.role}
        if self.role == "tool":
            m["content"] = self.content
            if self.tool_call_id:
                m["tool_call_id"] = self.tool_call_id
            if self.name:
                m["name"] = self.name
            return m
        m["content"] = self.content
        if self.role == "assistant" and self.reasoning:
            m["reasoning_content"] = self.reasoning
        if self.tool_calls:
            m["tool_calls"] = [
                {"id": tc.get("id") or f"call_{i}", "type": "function",
                 "function": {"name": tc.get("name", ""),
                              "arguments": tc.get("arguments", "") or "{}"}}
                for i, tc in enumerate(self.tool_calls)]
        return m


def estimate_tokens(text: str) -> int:
    """Cheap token estimate used before the engine is reachable.

    Qwen's BPE averages ~3.6 chars/token on English prose and ~3.0 on code.
    We take 3.3 and add a per-line cost, which tracks real counts within ~10%
    -- close enough to decide when to compact.
    """
    if not text:
        return 0
    return int(len(text) / 3.3) + text.count("\n") // 2 + 2


class ContextManager:
    def __init__(self, ctx_size: int, memory: Optional[Memory] = None,
                 artifacts: Optional[ArtifactStore] = None,
                 summarizer: Optional[Callable] = None,
                 token_counter: Optional[Callable] = None,
                 keep_recent: int = 6, compact_at: float = 0.60,
                 max_tool_output: int = 0, reserve_output: int = 4096):
        self.full_ctx = max(2048, ctx_size)   # what the engine can hold
        self.memory = memory
        self.artifacts = artifacts or ArtifactStore()
        self.summarizer = summarizer      # async (text, target_tokens) -> str
        self.token_counter = token_counter  # async (text) -> int
        self.keep_recent = keep_recent
        self.compact_at = compact_at
        self._want_reserve = reserve_output
        self._want_tool_output = max_tool_output
        self.resize(self.full_ctx)

        self.system: str = ""
        # Everything that varies between launches -- folder, date, remembered
        # facts, project instructions. Kept out of `system` on purpose; see
        # `messages`.
        self.preamble: str = ""
        self.turns: list[Turn] = []
        self.chronicle: str = ""
        self.compactions = 0
        self.spilled = 0
        self.total_turns = 0

    def resize(self, ctx_size: int) -> int:
        """Set the working window, in tokens, and return what was set.

        The conversation has no length limit either way: what does not fit
        the window is summarised and kept in memory, and brought back when a
        later question needs it. A smaller window only means that happens
        sooner -- and that every reply is faster, because the model reads
        and attends over less. 0 means the whole of what the engine holds.
        """
        n = int(ctx_size or 0)
        self.ctx_size = self.full_ctx if n <= 0 else max(2048, min(n, self.full_ctx))
        self.reserve_output = min(self._want_reserve,
                                  max(512, int(self.ctx_size * 0.35)))
        # A single tool result must never be able to blow the whole window. Cap
        # it at a share of the budget rather than a fixed character count --
        # 24K chars is nothing on a 256K context and catastrophic on an 8K one.
        budget_chars = int(self.budget * 3.3)
        auto_cap = max(2000, int(budget_chars * 0.25))
        self.max_tool_output = min(self._want_tool_output or auto_cap, auto_cap)
        return self.ctx_size

    # -- budget --------------------------------------------------------
    @property
    def budget(self) -> int:
        """Tokens available for history, leaving room for the reply."""
        return max(1024, int(self.ctx_size - self.reserve_output))

    @property
    def threshold(self) -> int:
        return int(self.budget * self.compact_at)

    async def _count(self, text: str) -> int:
        if self.token_counter is not None:
            try:
                return await self.token_counter(text)
            except Exception:
                pass
        return estimate_tokens(text)

    def used(self) -> int:
        n = (estimate_tokens(self.system) + estimate_tokens(self.chronicle)
             + estimate_tokens(self.preamble))
        for t in self.turns:
            n += t.tokens or estimate_tokens(t.content)
            n += 24 * len(t.tool_calls)
        return n

    def pressure(self) -> float:
        return self.used() / max(1, self.budget)

    # -- adding --------------------------------------------------------
    def set_system(self, text: str) -> None:
        self.system = text

    def set_preamble(self, text: str) -> None:
        self.preamble = text

    async def add_user(self, text: str) -> Turn:
        return await self._add(Turn("user", text))

    async def add_assistant(self, text: str, tool_calls: Optional[list] = None,
                            reasoning: str = "") -> Turn:
        return await self._add(Turn("assistant", text, tool_calls=tool_calls or [],
                                    reasoning=reasoning))

    async def add_tool_result(self, name: str, call_id: str, content: str,
                              artifact: str = "") -> Turn:
        """Tool output, spilled to the artifact store when oversized."""
        aid = artifact
        if len(content) > self.max_tool_output:
            content, aid = self.artifacts.spill(
                content, keep_head=int(self.max_tool_output * 0.75),
                keep_tail=int(self.max_tool_output * 0.2), label=name)
            self.spilled += 1
        return await self._add(Turn("tool", content, tool_call_id=call_id,
                                    name=name, artifact=aid, kind="tool"))

    async def add_retrieval(self, passages: list, query: str = "") -> Optional[Turn]:
        """Append retrieved history *once*, so the prefix stays cacheable."""
        if not passages:
            return None
        body = ["Earlier context recovered from this conversation's history "
                "(it was summarised out of the live window):"]
        for p in passages:
            body.append(f"- [{p.when}] {p.text.strip()[:1200]}")
        return await self._add(Turn("system", "\n".join(body), kind="retrieval"))

    async def restore(self, pairs: list[tuple[str, str]]) -> int:
        """Seed the live window from a previous session's turns.

        Deliberately not routed through `_add`: that persists every turn to
        memory, which would duplicate the whole conversation on each resume.
        Compaction is left to run normally afterwards, so a long history is
        summarised on the first turn rather than overflowing the context.
        """
        n = 0
        for role, text in pairs:
            if role not in ("user", "assistant") or not text:
                continue
            t = Turn(role, text)
            t.tokens = await self._count(text)
            self.turns.append(t)
            self.total_turns += 1
            n += 1
        return n

    async def _add(self, turn: Turn) -> Turn:
        turn.tokens = await self._count(turn.content)
        self.turns.append(turn)
        self.total_turns += 1
        if self.memory is not None and turn.kind in ("turn", "tool"):
            try:
                await self.memory.add(
                    turn.content if turn.role != "tool"
                    else f"[tool {turn.name}] {turn.content}",
                    kind=turn.kind, role=turn.role, tokens=turn.tokens,
                    artifact=turn.artifact)
            except Exception:
                pass
        return turn

    # -- building the prompt -------------------------------------------
    def context_block(self) -> str:
        """The varying context: preamble, then the running chronicle."""
        parts = []
        if self.preamble:
            parts.append(self.preamble)
        if self.chronicle:
            parts.append(
                "## Earlier in this session\n"
                "A condensed record of what happened before the live window. "
                "Treat it as fact; use `recall` for anything it omits.\n\n"
                + self.chronicle)
        if not parts:
            return ""
        return "<context>\n" + "\n\n".join(parts) + "\n</context>"

    def messages(self) -> list[dict]:
        """The prompt, ordered so the expensive part never changes.

        The chat template writes the system message and then the tool
        definitions, and the engine can only reuse work up to the first byte
        that differs. The date, the folder, remembered facts and the running
        chronicle all used to sit *inside* the system message -- ahead of
        ~1,300 tokens of tool definitions -- so a new day, a `cd`, or one
        compaction threw all of it away. They now ride at the front of the
        first user message instead: the system message is byte-identical on
        every launch, which is what lets one saved copy of the model's state
        serve all of them.
        """
        out: list[dict] = []
        if self.system:
            out.append({"role": "system", "content": self.system})
        block = self.context_block()
        turns = [t.to_message() for t in self.turns]
        if block:
            if turns and turns[0].get("role") == "user" \
                    and isinstance(turns[0].get("content"), str):
                turns[0] = {**turns[0],
                            "content": block + "\n\n" + turns[0]["content"]}
            else:
                out.append({"role": "user", "content": block})
        out.extend(turns)
        return out

    # -- compaction ----------------------------------------------------
    def _split_point(self, keep_recent: int = 0) -> int:
        """Index of the first turn to keep verbatim.

        Never splits an assistant tool-call away from its tool results: an
        orphaned `tool` message with no matching call makes the chat template
        fail, and an assistant turn whose results vanished makes the model
        repeat the call.
        """
        keep_recent = keep_recent or self.keep_recent
        if len(self.turns) <= keep_recent:
            return 0
        idx = len(self.turns) - keep_recent
        # walk back to a turn boundary that is safe to cut at
        while idx > 0:
            t = self.turns[idx]
            if t.role == "user":
                return idx
            if t.role == "assistant" and not t.tool_calls:
                return idx
            idx -= 1
        return 0

    async def maybe_compact(self, force: bool = False) -> bool:
        """Compact until we are under threshold, or there is nothing left to cut.

        One pass is not always enough: if the turns we chose to keep are
        themselves bigger than the budget (one huge tool result, say), a single
        compaction leaves us still over. We shrink the keep-window and go again.
        """
        if not force and self.used() <= self.threshold:
            return False
        did = False
        keep_recent = self.keep_recent
        for _ in range(6):
            if await self._compact_once(keep_recent):
                did = True
            else:
                break
            if self.used() <= self.threshold:
                break
            if keep_recent > 2:
                keep_recent = max(2, keep_recent // 2)
            else:
                break
        if did and self.used() > self.budget:
            # Still over: the live tail alone exceeds the window. Re-spill the
            # biggest live message so the conversation can continue at all.
            did = self._emergency_spill() or did
        return did

    def _emergency_spill(self) -> bool:
        """Last resort: shrink the largest live message in place."""
        changed = False
        while self.used() > self.budget and self.turns:
            biggest = max(self.turns, key=lambda t: t.tokens or 0)
            if (biggest.tokens or 0) < 256:
                break
            cap = max(600, int(self.budget * 0.15 * 3.3))
            short, aid = self.artifacts.spill(
                biggest.content, keep_head=int(cap * 0.7),
                keep_tail=int(cap * 0.2), label=biggest.name or biggest.role)
            if len(short) >= len(biggest.content):
                break
            biggest.content = short
            biggest.artifact = aid
            biggest.tokens = estimate_tokens(short)
            self.spilled += 1
            changed = True
        return changed

    async def _compact_once(self, keep_recent: int) -> bool:
        cut = self._split_point(keep_recent)
        if cut <= 0:
            return False
        old = self.turns[:cut]
        keep = self.turns[cut:]
        if not old:
            return False

        transcript = []
        for t in old:
            if t.pinned:
                keep.insert(0, t)
                continue
            label = t.name or t.role
            transcript.append(f"{label}: {t.content[:4000]}")
        raw = "\n\n".join(transcript)
        if not raw.strip():
            self.turns = keep
            return False

        aid = self.artifacts.put(raw, label=f"compacted-{self.compactions}")
        summary = await self._summarize(raw)
        stamp = time.strftime("%H:%M")
        block = f"({stamp}, {len(old)} messages, full text in {aid})\n{summary}"
        self.chronicle = (self.chronicle + "\n\n" + block).strip() \
            if self.chronicle else block

        # keep the chronicle itself bounded
        max_chron = int(self.budget * 0.18)
        if estimate_tokens(self.chronicle) > max_chron:
            self.chronicle = await self._summarize(
                self.chronicle, target=int(max_chron * 0.7),
                prompt="Condense this running log, keeping decisions, file paths, "
                       "identifiers and unresolved problems. Drop pleasantries.")

        if self.memory is not None:
            try:
                await self.memory.add(summary, kind="chronicle", artifact=aid)
            except Exception:
                pass

        self.turns = keep
        self.compactions += 1
        return True

    async def _summarize(self, text: str, target: int = 0,
                         prompt: str = "") -> str:
        target = target or max(256, int(self.budget * 0.08))
        if self.summarizer is None:
            return self._extractive(text, target)
        try:
            out = await self.summarizer(text, target, prompt)
            if out and out.strip():
                return out.strip()
        except Exception:
            pass
        return self._extractive(text, target)

    def _extractive(self, text: str, target: int) -> str:
        """Fallback when no model is available to summarise.

        Keeps the lines most likely to matter later -- decisions, errors, paths,
        commands, identifiers -- rather than the first N characters.
        """
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        keyish = re.compile(
            r"(error|fail|exception|traceback|decide|chose|because|TODO|FIXME|"
            r"warning|refused|/|\\|\.py|\.ts|\.js|\.rs|\.go|\.json|\.md|"
            r"def |class |function |import |\$ |exit \d)", re.IGNORECASE)
        scored = []
        for i, l in enumerate(lines):
            s = 1.0
            if keyish.search(l):
                s += 2.0
            if i < 5 or i > len(lines) - 6:
                s += 1.0
            if len(l) < 12:
                s -= 0.5
            scored.append((s, i, l))
        scored.sort(key=lambda t: (-t[0], t[1]))
        out, used = [], 0
        for _, i, l in scored:
            c = estimate_tokens(l)
            if used + c > target:
                continue
            out.append((i, l))
            used += c
        out.sort(key=lambda t: t[0])
        return "\n".join(l for _, l in out) or text[:target * 3]

    def close(self) -> None:
        if self.memory is not None:
            self.memory.close()

    def __enter__(self) -> "ContextManager":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- reporting -----------------------------------------------------
    def stats(self) -> dict:
        return {
            "ctx_size": self.ctx_size,
            "used": self.used(),
            "budget": self.budget,
            "pressure": round(self.pressure(), 3),
            "turns_live": len(self.turns),
            "turns_total": self.total_turns,
            "compactions": self.compactions,
            "spilled": self.spilled,
            "chronicle_tokens": estimate_tokens(self.chronicle),
        }
