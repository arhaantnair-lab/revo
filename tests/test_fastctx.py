"""/fastctx: a smaller working window on request; the conversation stays unlimited."""
import asyncio
from types import SimpleNamespace

from revo import cli, ui
from revo.config import Config
from revo.context import ContextManager


async def _summ(text, target):
    return "SUMMARY of earlier turns"


def _ctx(full=32768):
    return ContextManager(full, summarizer=_summ)


def test_resize_clamps_and_restores():
    c = _ctx()
    assert c.ctx_size == c.full_ctx == 32768
    big_budget, big_tool = c.budget, c.max_tool_output
    assert c.resize(8192) == 8192
    assert c.budget < big_budget and c.max_tool_output < big_tool
    assert c.reserve_output <= int(8192 * 0.35)
    assert c.resize(100) == 2048                 # never below the smallest
    assert c.resize(10**9) == 32768              # never above what the engine holds
    assert c.resize(0) == 32768
    assert (c.budget, c.max_tool_output) == (big_budget, big_tool)


def _run(c, line):
    out = []
    old = (ui.ok, ui.info, ui.error)
    ui.ok = ui.info = ui.error = lambda m, *a, **k: out.append(str(m))
    try:
        agent = SimpleNamespace(ctx=c)
        quit_ = asyncio.run(cli._slash(agent, None, Config(), line, None))
    finally:
        ui.ok, ui.info, ui.error = old
    assert quit_ is False
    return " | ".join(out)


def test_the_command_sets_shows_and_removes_the_window():
    c = _ctx()
    assert "full window" in _run(c, "/fastctx")
    assert "8,192" in _run(c, "/fastctx 8k") and c.ctx_size == 8192
    assert "fast window of 8,192" in _run(c, "/fastctx")
    _run(c, "/fastctx 4,096")
    assert c.ctx_size == 4096
    assert "smallest" in _run(c, "/fastctx 500") and c.ctx_size == 2048
    assert "at most" in _run(c, "/fastctx 900k") and c.ctx_size == 32768
    _run(c, "/fastctx 8k")
    assert "full window: 32,768" in _run(c, "/fastctx off") and c.ctx_size == 32768
    assert "usage" in _run(c, "/fastctx lots") and c.ctx_size == 32768
    assert "usage" in _run(c, "/fastctx -5")


def test_shrinking_summarises_what_no_longer_fits_and_nothing_is_dropped():
    c = _ctx()

    async def fill():
        for i in range(40):
            await c.add_user(f"question {i} " + "word " * 150)
            await c.add_assistant(f"answer {i} " + "word " * 150)
    asyncio.run(fill())
    before, turns = c.used(), c.total_turns
    assert before > 8192 and c.compactions == 0          # fits the full window
    said = _run(c, "/fastctx 4k")
    assert "summarised older turns" in said
    assert c.compactions >= 1 and c.used() <= c.budget < before
    # the old turns live on: a digest in the window, the full text stored
    assert "question 0" in c.chronicle and "full text in art_" in c.chronicle
    assert c.total_turns == turns
    # the newest exchange is still there word for word
    assert any("answer 39" in t.content for t in c.turns)
