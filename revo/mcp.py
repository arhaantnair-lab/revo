"""A minimal MCP (Model Context Protocol) client over stdio.

Lets revo use the existing ecosystem of MCP servers as tools, rather than
every integration having to be written here. Configuration lives in
`.revo/mcp.json` in the project, or `~/.revo/mcp.json` for every project:

    {"servers": {
        "sqlite": {"command": "uvx",
                   "args": ["mcp-server-sqlite", "--db-path", "./app.db"]},
        "github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"],
                   "env": {"GITHUB_TOKEN": "..."}}}}

Only stdio servers are supported, which is what nearly all of them are. The
transport is newline-delimited JSON-RPC 2.0; a server that speaks the HTTP/SSE
transport needs a proxy.

Scope, deliberately: tools only. Prompts and resources are part of MCP but
revo has no use for them yet, and discovering capabilities it then ignores
would be worse than not asking.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

PROTOCOL_VERSION = "2024-11-05"
START_TIMEOUT = 30
CALL_TIMEOUT = 120


def mcp_files(cwd: str, home: Path) -> list[Path]:
    return [Path(cwd) / ".revo" / "mcp.json", home / "mcp.json"]


def load_server_specs(cwd: str, home: Path) -> tuple[dict, list[str]]:
    """name -> spec. Project entries shadow personal ones."""
    out: dict = {}
    problems: list[str] = []
    for f in reversed(mcp_files(cwd, home)):      # personal first, project wins
        if not f.is_file():
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            problems.append(f"{f}: {e}")
            continue
        servers = (data or {}).get("servers")
        if not isinstance(servers, dict):
            problems.append(f"{f}: expected a 'servers' object")
            continue
        for name, spec in servers.items():
            if not isinstance(spec, dict) or not spec.get("command"):
                problems.append(f"{f}: server {name!r} needs a command")
                continue
            out[str(name)] = {"command": str(spec["command"]),
                              "args": [str(a) for a in spec.get("args") or []],
                              "env": dict(spec.get("env") or {}),
                              "source": str(f)}
    return out, problems


@dataclass
class MCPServer:
    """One running server process, speaking JSON-RPC over its stdin/stdout."""
    name: str
    command: str
    args: list = field(default_factory=list)
    env: dict = field(default_factory=dict)
    proc: Optional[asyncio.subprocess.Process] = None
    tools: list = field(default_factory=list)
    _next_id: int = 1
    _lock: Optional[asyncio.Lock] = None

    async def start(self, cwd: str) -> str:
        """Launch and handshake. Returns "" on success, else the reason."""
        exe = shutil.which(self.command)
        if exe is None:
            return (f"{self.command!r} is not on PATH. MCP servers are usually "
                    f"run with uvx or npx -- install the one you need first.")
        self._lock = asyncio.Lock()
        merged = {**os.environ, **{str(k): str(v) for k, v in self.env.items()}}
        try:
            self.proc = await asyncio.create_subprocess_exec(
                exe, *self.args, cwd=cwd, env=merged,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL)
        except Exception as e:
            return f"could not start: {e}"

        try:
            await asyncio.wait_for(self._handshake(), timeout=START_TIMEOUT)
        except asyncio.TimeoutError:
            await self.stop()
            return f"no response within {START_TIMEOUT}s"
        except Exception as e:
            await self.stop()
            return f"handshake failed: {type(e).__name__}: {e}"
        return ""

    async def _handshake(self) -> None:
        await self._request("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "revo", "version": "0.1.0"}})
        await self._notify("notifications/initialized", {})
        listed = await self._request("tools/list", {})
        self.tools = list((listed or {}).get("tools") or [])

    async def _send(self, obj: dict) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        await self.proc.stdin.drain()

    async def _notify(self, method: str, params: dict) -> None:
        await self._send({"jsonrpc": "2.0", "method": method, "params": params})

    async def _request(self, method: str, params: dict) -> Any:
        assert self.proc is not None and self.proc.stdout is not None
        rid = self._next_id
        self._next_id += 1
        await self._send({"jsonrpc": "2.0", "id": rid,
                          "method": method, "params": params})
        # Read until the matching id. A server may interleave notifications
        # and log lines, and an id we did not ask for is not ours to answer.
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                raise RuntimeError("server closed the connection")
            try:
                msg = json.loads(line)
            except Exception:
                continue                       # not JSON: a stray log line
            if msg.get("id") != rid:
                continue
            if "error" in msg:
                err = msg["error"] or {}
                raise RuntimeError(err.get("message") or str(err))
            return msg.get("result")

    async def call(self, tool: str, args: dict) -> tuple[str, str]:
        """Returns (text, error). One call at a time: the transport is a pipe
        with request ids, and two coroutines reading it would steal each
        other's replies."""
        if self.proc is None or self._lock is None:
            return "", "server is not running"
        async with self._lock:
            try:
                res = await asyncio.wait_for(
                    self._request("tools/call",
                                  {"name": tool, "arguments": args}),
                    timeout=CALL_TIMEOUT)
            except asyncio.TimeoutError:
                return "", f"{tool} exceeded {CALL_TIMEOUT}s"
            except Exception as e:
                return "", f"{type(e).__name__}: {e}"
        return _render_content(res)

    async def stop(self) -> None:
        p, self.proc = self.proc, None
        if p is None:
            return
        try:
            if p.stdin is not None:
                p.stdin.close()
        except Exception:
            pass
        try:
            p.terminate()
            await asyncio.wait_for(p.wait(), timeout=5)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass


def _render_content(res: Any) -> tuple[str, str]:
    """Flatten an MCP tool result into text."""
    if not isinstance(res, dict):
        return (str(res) if res is not None else ""), ""
    parts: list[str] = []
    for item in res.get("content") or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text":
            parts.append(str(item.get("text", "")))
        elif kind == "resource":
            r = item.get("resource") or {}
            parts.append(str(r.get("text") or r.get("uri") or ""))
        else:
            # images and other blobs: say what was dropped rather than
            # pretending the call returned nothing
            parts.append(f"[{kind} content omitted]")
    text = "\n".join(p for p in parts if p).strip()
    if res.get("isError"):
        return "", text or "the server reported an error"
    return text, ""


# ---------------------------------------------------------------------------
# bridging MCP tools into revo's registry
# ---------------------------------------------------------------------------
def _sanitise(name: str) -> str:
    keep = [c if (c.isalnum() or c in "_-") else "_" for c in name]
    return "".join(keep)[:48]


async def attach(registry, cwd: str, home: Path,
                 on_status=None) -> tuple[list, list[str]]:
    """Start every configured MCP server and register its tools.

    Returns (servers, problems). Tools are named `<server>.<tool>` so two
    servers offering `search` do not collide, and so it is obvious in the
    transcript where a tool came from.
    """
    from .tools import Tool, ToolResult

    specs, problems = load_server_specs(cwd, home)
    servers: list = []
    for name, spec in specs.items():
        srv = MCPServer(name=name, command=spec["command"],
                        args=spec["args"], env=spec["env"])
        why = await srv.start(cwd)
        if why:
            problems.append(f"mcp server {name!r}: {why}")
            if on_status:
                on_status(f"mcp {name}: {why}")
            continue
        servers.append(srv)
        for t in srv.tools:
            tname = str(t.get("name") or "").strip()
            if not tname:
                continue
            full = f"{_sanitise(name)}.{_sanitise(tname)}"
            schema = t.get("inputSchema") or {"type": "object", "properties": {}}

            def make(srv=srv, tname=tname):
                async def call(ctx, **kwargs) -> ToolResult:
                    text, err = await srv.call(tname, kwargs)
                    if err:
                        return ToolResult(error=err)
                    return ToolResult(
                        content=text or "(no output)",
                        display=f"{srv.name}.{tname}: {len(text)} chars")
                return call

            registry.add(Tool(
                name=full,
                description=(str(t.get("description") or "").strip()
                             or f"{tname}, provided by the {name} MCP server"),
                parameters=schema,
                fn=make(),
                # An MCP server is an arbitrary program: assume it can change
                # things, so it passes through approval like any other write.
                # Claiming otherwise would route it around the one check the
                # user has.
                writes=True,
                network=True,
                group=f"mcp:{name}"))
        if on_status:
            on_status(f"mcp {name}: {len(srv.tools)} tool(s)")
    return servers, problems


async def detach(servers: list) -> None:
    for s in servers:
        try:
            await s.stop()
        except Exception:
            pass
