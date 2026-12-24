"""Terminal rendering: streaming markdown, tool lines, approval prompts."""
from __future__ import annotations

import os
import sys
import time
from collections import deque
from typing import Optional

from rich.cells import cell_len
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.spinner import Spinner
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

console = Console(highlight=False, soft_wrap=False)

C_DIM = "grey50"
C_TOOL = "cyan"
C_OK = "green"
C_BAD = "red"
C_WARN = "yellow"
C_THINK = "grey42"
C_USER = "bold white"
C_BRAND = "bold magenta"


def banner(model: str, ctx: int, backend: str, tps: float = 0.0,
           remote: str = "") -> None:
    bits = [f"[{C_BRAND}]revo[/]", f"[white]{model}[/]"]
    if ctx:
        bits.append(f"[{C_DIM}]{ctx//1024}K ctx[/]")
    if backend:
        bits.append(f"[{C_DIM}]{backend}[/]")
    if tps:
        bits.append(f"[{C_DIM}]~{tps:.0f} tok/s[/]")
    if remote:
        bits.append(f"[{C_WARN}]via {remote}[/]")
    console.print("  ".join(bits))
    console.print(f"[{C_DIM}]/help for commands, Ctrl-C to interrupt, "
                  f"Ctrl-D to exit[/]")


def rule(label: str = "") -> None:
    console.print(Rule(label, style=C_DIM))


def info(msg: str) -> None:
    console.print(f"[{C_DIM}]{msg}[/]")


def warn(msg: str) -> None:
    console.print(f"[{C_WARN}]! {msg}[/]")


def error(msg: str) -> None:
    console.print(f"[{C_BAD}]x {msg}[/]")


def ok(msg: str) -> None:
    console.print(f"[{C_OK}]. {msg}[/]")


def tool_call(name: str, args: dict) -> None:
    summary = _args_summary(name, args)
    console.print(f"[{C_TOOL}]-> {name}[/][{C_DIM}] {summary}[/]")


def _args_summary(name: str, args: dict) -> str:
    if not isinstance(args, dict):
        return str(args)[:90]
    for key in ("path", "command", "url", "query", "pattern", "id", "code"):
        if key in args:
            v = str(args[key]).replace("\n", " ")
            extra = ""
            if name == "edit_file":
                extra = ""
            return (v[:100] + "...") if len(v) > 100 else v
    if "items" in args:
        return f"{len(args['items'])} items"
    if "text" in args:
        return str(args["text"])[:80]
    return ", ".join(f"{k}={str(v)[:28]}" for k, v in list(args.items())[:3])


def tool_result(name: str, res) -> None:
    if res.error:
        console.print(f"   [{C_BAD}]{res.error}[/]")
        return
    line = res.display or (res.content or "").splitlines()[:1]
    if isinstance(line, list):
        line = line[0] if line else ""
    secs = res.meta.get("seconds")
    tail = f" [{C_DIM}]({secs}s)[/]" if secs and secs > 1.0 else ""
    console.print(f"   [{C_DIM}]{str(line)[:110]}[/]{tail}")
    diff = res.meta.get("diff")
    if diff:
        _print_diff(diff)
    if res.artifact_id:
        console.print(f"   [{C_DIM}]stored as {res.artifact_id}[/]")


def diff(text: str) -> None:
    """Public entry point; `/diff` re-shows the last change with it."""
    _print_diff(text)


def _print_diff(diff: str) -> None:
    """Show a unified diff, coloured by line kind.

    Printed indented under the tool line rather than in a panel, so a long
    edit does not push the conversation off the screen.
    """
    for raw in diff.splitlines():
        if raw.startswith(("+++", "---")):
            continue                     # the filename is already on the line above
        if raw.startswith("@@"):
            console.print(f"   [{C_DIM}]{raw}[/]")
        elif raw.startswith("+"):
            console.print(f"   [green]{raw}[/]")
        elif raw.startswith("-"):
            console.print(f"   [red]{raw}[/]")
        else:
            console.print(f"   [{C_DIM}]{raw}[/]")


def todos(items: list) -> None:
    if not items:
        return
    glyph = {"pending": f"[{C_DIM}]o[/]", "in_progress": f"[{C_WARN}]>[/]",
             "done": f"[{C_OK}]x[/]", "blocked": f"[{C_BAD}]![/]"}
    for i in items:
        style = C_DIM if i["status"] == "done" else "white"
        console.print(f"  {glyph.get(i['status'],'o')} [{style}]{i['task']}[/]")


class Meter:
    """Tokens per second, measured over the last few seconds.

    A recent window rather than an average since the start: speed on a laptop
    moves (heat, other programs, the SSD), and the number on screen should be
    the speed now. It decays to zero by itself when tokens stop arriving.
    """

    WINDOW = 3.0

    def __init__(self, clock=time.perf_counter) -> None:
        self._clock = clock
        self._stamps: deque = deque()
        self.n = 0

    def tick(self, k: int = 1) -> None:
        now = self._clock()
        for _ in range(k):
            self._stamps.append(now)
        self.n += k
        self._trim(now)

    def _trim(self, now: float) -> None:
        while self._stamps and now - self._stamps[0] > self.WINDOW:
            self._stamps.popleft()

    def rate(self) -> float:
        now = self._clock()
        self._trim(now)
        if len(self._stamps) < 2:
            return 0.0
        span = now - self._stamps[0]
        # two tokens a millisecond apart say nothing about the speed
        return (len(self._stamps) - 1) / span if span >= 0.25 else 0.0

    def label(self) -> str:
        r = self.rate()
        speed = f"{r:.1f} tok/s" if r else "-- tok/s"
        return f"{speed} · {self.n:,} tokens"


class StreamRenderer:
    """Streams assistant text with a live tokens-per-second line under it.

    Rendering markdown live on every token looks impressive and costs more CPU
    than the model uses on a small machine, so we print raw while streaming and
    format once at the end.

    The speed line sits below the text, which a terminal can only do if the
    line being written is redrawn with it. So finished lines are printed for
    good, and the unfinished one lives in a two-line region with the counter,
    repainted a few times a second. Without a terminal (a pipe, a file) there
    is no region and text goes straight out as before.
    """

    def __init__(self, show_reasoning: bool = False, meter: Optional[Meter] = None):
        self.show_reasoning = show_reasoning
        self.meter = meter
        self.note = ""                  # extra words for the speed line
        self.buf: list[str] = []
        self.reasoning: list[str] = []
        self._in_reasoning = False
        self._started = False
        self._seen_text = False
        self._t0 = 0.0
        self._chars = 0
        self._live = None
        self._line = ""                 # the unfinished line, shown in the region
        self._style = ""
        self._use_live = (meter is not None and console.is_terminal
                          and not os.environ.get("REVO_NO_METER"))

    @property
    def live(self) -> bool:
        return self._live is not None

    # -- the live region ----------------------------------------------------
    def _region(self):
        bits = [self.meter.label()]
        if self.note:
            bits.append(self.note)
        status = Text(" · ".join(bits), style=C_DIM, no_wrap=True,
                      overflow="ellipsis")
        return Group(Text(self._line, style=self._style), status)

    def _open(self) -> bool:
        if self._live is not None:
            return True
        if not self._use_live:
            return False
        try:
            self._live = Live(get_renderable=self._region, console=console,
                              refresh_per_second=10, transient=True)
            self._live.start()
        except Exception:
            self._live = None
            self._use_live = False
        return self._live is not None

    def _close(self) -> None:
        live, self._live = self._live, None
        if live is not None:
            try:
                live.stop()
            except Exception:
                pass

    def _out(self, line: str) -> None:
        console.print(Text(line, style=self._style))

    def _feed(self, s: str, style: str) -> None:
        if style != self._style:
            self._flush()
            self._style = style
        self._line += s
        while "\n" in self._line:
            head, self._line = self._line.split("\n", 1)
            self._out(head)
        # a line longer than the window is cut at a space, as wrapping would,
        # so the region never grows past two lines
        width = max(20, console.width - 1)
        while cell_len(self._line) > width:
            cut = min(len(self._line), width)
            while cell_len(self._line[:cut]) > width:
                cut -= 1
            sp = self._line.rfind(" ", 0, cut + 1)
            if sp > 0:
                head, self._line = self._line[:sp], self._line[sp + 1:]
            else:
                head, self._line = self._line[:cut], self._line[cut:]
            self._out(head)

    def _flush(self) -> None:
        if self._line:
            self._out(self._line)
            self._line = ""

    # -- the stream ----------------------------------------------------------
    def text(self, s: str) -> None:
        if not s:
            return
        if not self._started:
            self._started = True
            self._t0 = time.perf_counter()
        self.buf.append(s)
        self._chars += len(s)
        if not self._seen_text:
            # the blank lines a reply opens with, after its thinking, are
            # not shown: they would sit as a gap under the grey text
            if not s.strip():
                return
            self._seen_text = True
            s = s.lstrip("\n")
        if self._open():
            self._in_reasoning = False
            self._feed(s, "")
            return
        if self._in_reasoning:
            console.print()
            self._in_reasoning = False
        console.print(s, end="", markup=False, highlight=False)

    def reason(self, s: str) -> None:
        if not s:
            return
        self.reasoning.append(s)
        if not self.show_reasoning:
            return
        if self._open():
            if not self._in_reasoning:
                if not s.strip():
                    return
                self._in_reasoning = True
                self._feed("thinking ", C_THINK)
                s = s.lstrip("\n")
            self._feed(s, C_THINK)
            return
        if not self._in_reasoning:
            console.print(f"[{C_THINK}]thinking[/] ", end="")
            self._in_reasoning = True
        console.print(s, end="", markup=False, highlight=False, style=C_THINK)

    def finish(self, render_markdown: bool = True) -> str:
        body = "".join(self.buf)
        if self._live is not None:
            self._close()               # the region goes; its line is printed
            self._flush()
            self._in_reasoning = False
            if body and render_markdown and _looks_markdown(body):
                console.print(Markdown(body))
            return body
        if self._in_reasoning:
            console.print()
        if body and render_markdown and _looks_markdown(body):
            # repaint as formatted markdown
            console.print()
            console.print(Markdown(body))
        elif body:
            console.print()
        return body


def _looks_markdown(s: str) -> bool:
    return any(k in s for k in ("```", "\n- ", "\n* ", "\n#", "|---", "**", "\n1. "))


async def ask_approval(tool, args: dict) -> str:
    """Blocking approval prompt. Returns 'yes' | 'no' | 'always'."""
    import asyncio
    console.print()
    body = _args_summary(tool.name, args)
    detail = ""
    if tool.name in ("write_file", "edit_file") and "content" in args:
        detail = f"\n{len(str(args['content']))} bytes"
    if tool.name == "edit_file":
        old = str(args.get("old_text", ""))[:200]
        new = str(args.get("new_text", ""))[:200]
        detail = f"\n- {old}\n+ {new}"
    console.print(Panel(f"[bold]{tool.name}[/]\n{body}{detail}",
                        title="approve?", border_style=C_WARN, expand=False))
    loop = asyncio.get_running_loop()

    def _read() -> str:
        try:
            return input("  [y]es / [n]o / [a]lways: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "n"
    ans = await loop.run_in_executor(None, _read)
    if ans.startswith("a"):
        return "always"
    if ans.startswith("y") or ans == "":
        return "yes"
    return "no"


def table(title: str, columns: list[str], rows: list[list]) -> None:
    t = Table(title=title, title_style="bold", header_style=C_DIM,
              border_style=C_DIM, expand=False)
    for i, c in enumerate(columns):
        # the first column is the name: the one thing that must stay whole
        t.add_column(c, no_wrap=(i == 0), overflow="fold" if i == 0 else "ellipsis")
    for r in rows:
        t.add_row(*[str(x) for x in r])
    console.print(t)


def kv(pairs: dict, title: str = "") -> None:
    if title:
        console.print(f"[bold]{title}[/]")
    width = max((len(k) for k in pairs), default=0)
    for k, v in pairs.items():
        console.print(f"  [{C_DIM}]{k.ljust(width)}[/]  {v}")


def plan_panel(plan) -> None:
    console.print(Panel(plan.describe(), title=f"plan: {plan.model.alias}",
                        border_style=C_DIM, expand=False))


def progress_bar(done: int, total: int, label: str = "", width: int = 30) -> None:
    if total <= 0:
        console.print(f"\r{label} {done/1e6:.0f} MB", end="")
        return
    frac = min(1.0, done / total)
    filled = int(frac * width)
    bar = "#" * filled + "-" * (width - filled)
    console.print(f"\r{label} [{bar}] {frac*100:5.1f}%  "
                  f"{done/1e9:.2f}/{total/1e9:.2f} GB", end="")


class Waiting:
    """A live status line for the stretches where nothing is being printed.

    Loading a model, reading a long prompt and hidden reasoning all produce no
    text, and on a laptop any of them can last a minute. Left blank, that is
    indistinguishable from a hang -- which is exactly how it was reported --
    so there is always a line saying what is happening and for how long.
    """

    def __init__(self) -> None:
        self._status = None
        self._label = ""
        self._t0 = 0.0
        self._ticker = None

    def _text(self) -> str:
        secs = time.perf_counter() - self._t0
        tail = f" [{C_DIM}]{secs:.0f}s[/]" if secs >= 2 else ""
        return f"[{C_DIM}]{self._label}[/]{tail}"

    def start(self, label: str) -> None:
        self._label = label
        if self._status is not None:
            self._status.update(self._text())
            return
        self._t0 = time.perf_counter()
        try:
            self._status = console.status(self._text(), spinner="dots")
            self._status.start()
        except Exception:
            self._status = None
            return
        try:
            import asyncio
            loop = asyncio.get_running_loop()
            self._ticker = loop.create_task(self._tick())
        except Exception:
            self._ticker = None

    async def _tick(self) -> None:
        import asyncio
        try:
            while self._status is not None:
                await asyncio.sleep(0.5)
                if self._status is not None:
                    self._status.update(self._text())
        except asyncio.CancelledError:
            pass

    def update(self, label: str) -> None:
        if self._status is None:
            self.start(label)
            return
        self._label = label
        self._status.update(self._text())

    @property
    def active(self) -> bool:
        return self._status is not None

    def stop(self) -> None:
        if self._ticker is not None:
            self._ticker.cancel()
            self._ticker = None
        if self._status is not None:
            try:
                self._status.stop()
            except Exception:
                pass
            self._status = None


def progress_label(p: dict, what: str = "reading the prompt") -> str:
    """'reading the prompt 39% (1,024 of 2,610 tokens)' from a progress dict."""
    if p.get("thermal"):
        return str(p["thermal"].get("label") or "cooling down")
    total = int(p.get("total") or 0)
    cache = int(p.get("cache") or 0)
    done = int(p.get("processed") or 0)
    todo = max(1, total - cache)
    got = max(0, min(todo, done - cache))
    return f"{what} {100 * got // todo}% ({got:,} of {todo:,} tokens)"


def turn_footer(timings: dict, ctx_stats: dict) -> None:
    """One dim line after each reply: speed, and where the context stands."""
    parts = []
    tps = (timings or {}).get("predicted_per_second") or 0
    n = (timings or {}).get("predicted_n") or 0
    if tps and n:
        parts.append(f"{tps:.1f} tok/s")
        parts.append(f"{int(n):,} tokens")
    dp = (timings or {}).get("draft_proposed") or 0
    if dp:
        da = (timings or {}).get("draft_accepted") or 0
        parts.append(f"drafts {100 * da // dp}% right ({int(da):,} of {int(dp):,})")
    used = ctx_stats.get("used"); budget = ctx_stats.get("budget")
    if used is not None and budget:
        parts.append(f"context {100 * used // max(1, budget)}%")
    comp = ctx_stats.get("compactions") or 0
    if comp:
        parts.append(f"{comp} compaction{'s' if comp != 1 else ''}, "
                     f"nothing lost (/recall)")
    if parts:
        console.print(f"[{C_DIM}]{' · '.join(parts)}[/]")
