"""Tools exercised for real: files written, commands run, pages fetched.

Separate from test_revo.py because these touch the filesystem, spawn
subprocesses and (where marked) use the network.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revo.agent import ToolContext                  # noqa: E402
from revo.memory import ArtifactStore, Memory       # noqa: E402
from revo.tools import load_all                     # noqa: E402

REG = load_all()


@pytest.fixture
def ctx(tmp_path):
    mem = Memory("tools-test", path=tmp_path / "m.db")
    c = ToolContext(cwd=str(tmp_path), sandbox_root=str(tmp_path),
                    scratch=str(tmp_path), artifacts=ArtifactStore(tmp_path / "art"),
                    memory=mem)
    yield c
    mem.close()


async def call(ctx, name: str, **kw):
    tool = REG.get(name)
    assert tool is not None, f"no tool named {name}"
    return await tool.run(kw, ctx)


# ---------------------------------------------------------------------------
# filesystem round trip
# ---------------------------------------------------------------------------
async def test_write_read_edit_cycle(ctx):
    src = "def add(a, b):\n    return a+b\n\nprint(add(2, 3))\n"
    r = await call(ctx, "write_file", path="app.py", content=src)
    assert r.ok and "created" in r.content

    r = await call(ctx, "read_file", path="app.py")
    assert r.ok
    assert "def add" in r.content
    assert r.content.lstrip().startswith("1\t"), "lines should be numbered"

    r = await call(ctx, "edit_file", path="app.py", old_text="a+b",
                   new_text="a + b")
    assert r.ok
    assert "return a + b" in (Path(ctx.cwd) / "app.py").read_text()


async def test_read_file_paging(ctx):
    body = "\n".join(f"line {i}" for i in range(5000))
    await call(ctx, "write_file", path="big.txt", content=body)
    r = await call(ctx, "read_file", path="big.txt", offset=1, limit=50)
    assert r.ok and r.truncated
    assert "line 0" in r.content and "line 49" in r.content
    assert "line 60" not in r.content
    r2 = await call(ctx, "read_file", path="big.txt", offset=4990, limit=50)
    assert "line 4995" in r2.content


async def test_read_file_rejects_binary(ctx):
    (Path(ctx.cwd) / "blob.bin").write_bytes(b"\x00\x01\x02binary\x00")
    r = await call(ctx, "read_file", path="blob.bin")
    assert not r.ok and "binary" in r.error


async def test_read_directory_is_an_error_not_a_crash(ctx):
    (Path(ctx.cwd) / "sub").mkdir()
    r = await call(ctx, "read_file", path="sub")
    assert not r.ok and "directory" in r.error


async def test_glob_and_grep(ctx):
    for name, body in (("a.py", "def alpha():\n    pass\n"),
                       ("b.py", "def beta():\n    return 1\n"),
                       ("notes.md", "nothing here")):
        await call(ctx, "write_file", path=name, content=body)

    r = await call(ctx, "glob", pattern="*.py")
    assert r.ok and "a.py" in r.content and "notes.md" not in r.content

    r = await call(ctx, "grep", pattern=r"def (\w+)", path=".")
    assert r.ok
    assert "a.py:1" in r.content and "b.py:1" in r.content

    r = await call(ctx, "grep", pattern="beta", path=".", glob="*.py",
                   context=1)
    assert r.ok and "b.py" in r.content

    r = await call(ctx, "grep", pattern="(unclosed", path=".")
    assert not r.ok and "regex" in r.error


async def test_list_dir(ctx):
    (Path(ctx.cwd) / "pkg").mkdir()
    (Path(ctx.cwd) / "pkg" / "mod.py").write_text("x = 1")
    (Path(ctx.cwd) / "__pycache__").mkdir()
    r = await call(ctx, "list_dir", path=".")
    assert r.ok and "pkg/" in r.content
    assert "__pycache__" not in r.content, "noise directories should be hidden"
    r = await call(ctx, "list_dir", path=".", recursive=True)
    assert "mod.py" in r.content


# ---------------------------------------------------------------------------
# shell + python
# ---------------------------------------------------------------------------
async def test_run_command_captures_output_and_exit_code(ctx):
    await call(ctx, "write_file", path="app.py",
               content="print('hello from the subprocess')\n")
    r = await call(ctx, "run_command", command=f"{sys.executable} app.py")
    assert r.ok
    assert "hello from the subprocess" in r.content
    assert "exit 0" in r.content
    assert r.meta["exit_code"] == 0


async def test_run_command_reports_failure_without_raising(ctx):
    # via a file, not -c: nested quoting does not survive every shell
    await call(ctx, "write_file", path="fail.py", content="import sys\nsys.exit(3)\n")
    r = await call(ctx, "run_command", command=f"{sys.executable} fail.py")
    assert r.meta["exit_code"] == 3
    assert "exit 3" in r.content


async def test_run_command_timeout_is_graceful(ctx):
    r = await call(ctx, "run_command",
                   command=f"{sys.executable} -c \"import time; time.sleep(30)\"",
                   timeout=2)
    assert not r.ok
    assert "timed out" in r.error


async def test_python_tool_runs_isolated(ctx):
    r = await call(ctx, "python", code="print(sum(range(10)))")
    assert r.ok and "45" in r.content

    # -I means the working directory is not on sys.path, so a planted module
    # with a stdlib name cannot hijack an import
    (Path(ctx.cwd) / "json.py").write_text("raise RuntimeError('hijacked')\n")
    r = await call(ctx, "python",
                   code="import json; print(json.dumps({'ok': True}))")
    assert r.ok, f"import was hijacked: {r.content}{r.error}"
    assert '"ok": true' in r.content


async def test_python_tool_surfaces_tracebacks(ctx):
    r = await call(ctx, "python", code="raise ValueError('boom')")
    assert "ValueError" in r.content and "boom" in r.content


# ---------------------------------------------------------------------------
# memory tools
# ---------------------------------------------------------------------------
async def test_remember_then_recall(ctx):
    r = await call(ctx, "remember",
                   text="this project indents with tabs, not spaces",
                   kind="project")
    assert r.ok
    r = await call(ctx, "recall", query="indentation tabs")
    assert r.ok and "tabs" in r.content


async def test_recall_with_no_match_is_not_an_error(ctx):
    r = await call(ctx, "recall", query="quantum basket weaving")
    assert r.ok
    assert "nothing recorded" in r.content


async def test_artifact_roundtrip_through_the_tool(ctx):
    body = "\n".join(f"row {i}" for i in range(3000))
    aid = ctx.artifacts.put(body, label="test")
    r = await call(ctx, "read_artifact", id=aid, offset=1, limit=10)
    assert r.ok and "row 0" in r.content and "more lines" in r.content
    r = await call(ctx, "read_artifact", id="art_deadbeef")
    assert not r.ok


async def test_todo_normalises_input(ctx):
    r = await call(ctx, "todo", items=[
        "plain string becomes pending",
        {"task": "real one", "status": "in_progress"},
        {"task": "bad status", "status": "nonsense"},
    ])
    assert r.ok
    statuses = [i["status"] for i in ctx.todos]
    assert statuses == ["pending", "in_progress", "pending"]


# ---------------------------------------------------------------------------
# guards
# ---------------------------------------------------------------------------
async def test_filesystem_tools_cannot_escape_the_sandbox(ctx):
    for path in ("../outside.txt", "../../etc/passwd"):
        r = await call(ctx, "read_file", path=path)
        assert not r.ok, f"{path} was readable"
        assert "sandbox" in r.error or "exist" in r.error
    r = await call(ctx, "write_file", path="../escaped.txt", content="x")
    assert not r.ok and "sandbox" in r.error


async def test_oversized_command_output_is_returned_whole_to_the_caller(ctx):
    """Trimming belongs to the context manager, not the tool."""
    r = await call(ctx, "run_command",
                   command=f"{sys.executable} -c \"print('x'*200000)\"")
    assert r.ok
    assert len(r.content) > 150_000


# ---------------------------------------------------------------------------
# network (skipped when offline)
# ---------------------------------------------------------------------------
def _online() -> bool:
    import httpx
    try:
        httpx.get("https://example.com", timeout=6)
        return True
    except Exception:
        return False


ONLINE = _online()
needs_net = pytest.mark.skipif(not ONLINE, reason="no network")


@needs_net
async def test_web_fetch_strips_markup(ctx):
    r = await call(ctx, "web_fetch", url="https://example.com", max_chars=2000)
    assert r.ok
    assert "<html" not in r.content.lower()
    assert "example" in r.content.lower()
    assert r.meta["status"] == 200


@needs_net
async def test_web_fetch_reports_http_errors(ctx):
    r = await call(ctx, "web_fetch",
                   url="https://example.com/definitely-not-a-real-page-xyz")
    assert not r.ok and "HTTP" in r.error


async def test_web_fetch_validates_the_url(ctx):
    r = await call(ctx, "web_fetch", url="file:///etc/passwd")
    assert not r.ok and "http" in r.error


@needs_net
async def test_web_search_returns_results(ctx):
    r = await call(ctx, "web_search", query="GGUF file format specification", limit=4)
    assert r.ok, r.error
    assert "http" in r.content
    assert r.meta.get("count", 0) >= 1
