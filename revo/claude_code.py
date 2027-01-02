"""`revo claude` -- Claude Code, with a revo model on this machine answering.

Claude Code is the program that reads the files, runs the commands and asks
before it writes. It talks to whatever server ANTHROPIC_BASE_URL names, in the
Messages API shape. revo's server speaks that shape (see messages_api.py), so
this starts the server on the loopback address, points Claude Code at it and
runs it in this terminal. When Claude Code exits, so does the server.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from typing import Optional

from .config import Config, ensure_dirs

# Requests that are not the conversation itself, and request fields a local
# model has no use for. Each is left alone if the person has set it already.
QUIET = {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    # a line in the system prompt that changes with every request
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    "DISABLE_PROMPT_CACHING": "1",
    # a local model can take minutes to read a first prompt
    "API_TIMEOUT_MS": "3600000",
}


def claude_env(url: str, token: str, model: str, ctx: int = 0,
               base: Optional[dict] = None) -> dict:
    """The environment Claude Code needs to use the revo server at `url`."""
    env = dict(os.environ if base is None else base)
    env["ANTHROPIC_BASE_URL"] = url
    env["ANTHROPIC_AUTH_TOKEN"] = token or "revo"
    # a real key must not travel to a local server, nor win over the token
    env.pop("ANTHROPIC_API_KEY", None)
    name = model or "revo"
    for key in ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                "ANTHROPIC_DEFAULT_SONNET_MODEL",
                "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL"):
        env[key] = name
    for key, value in QUIET.items():
        env.setdefault(key, value)
    for key, value in window_env(ctx).items():
        env.setdefault(key, value)
    return env


def window_env(ctx: int) -> dict:
    """Settings that tell Claude Code how much the model can hold, so that it
    shortens a long conversation before the model runs out of room."""
    if ctx <= 0:
        return {}
    return {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(int(ctx)),
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max(1024, min(32000, ctx // 4)))}


def split_args(argv: list[str]) -> tuple[list[str], list[str]]:
    """revo's own options, and everything after them, which is Claude
    Code's: `revo claude -m qwen -p "fix the test"` gives claude `-p ...`."""
    takes_value = {"-m", "--model", "-c", "--ctx", "--port"}
    own, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a in takes_value and i + 1 < len(argv):
            own += [a, argv[i + 1]]
            i += 2
        elif a in ("--print-env", "--no-modulator", "--no-review") or a.split("=")[0] in takes_value and "=" in a:
            own.append(a)
            i += 1
        else:
            break
    rest = argv[i:]
    return own, (rest[1:] if rest[:1] == ["--"] else rest)


def find_claude() -> str:
    return shutil.which("claude") or ""


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def running_server(port: int) -> bool:
    """Is a revo server already answering on this machine at `port`?"""
    try:
        import httpx
        r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.5)
        return r.status_code == 200 and r.json().get("status") == "ok"
    except Exception:
        return False


def shell_lines(env: dict, shell: str = "") -> list[str]:
    """The lines someone types to set the same thing up by hand."""
    keys = ["ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_MODEL",
            "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL", "CLAUDE_CODE_SUBAGENT_MODEL"]
    keys += [k for k in list(QUIET) + list(window_env(1)) if k in env]
    shell = shell or ("powershell" if sys.platform == "win32" else "sh")
    out = []
    for k in keys:
        v = env.get(k, "")
        out.append(f'$env:{k} = "{v}"' if shell == "powershell"
                   else f"export {k}='{v}'")
    return out


def run(cfg: Config, args) -> int:
    from . import ui
    ensure_dirs()
    if getattr(args, "model", ""):
        cfg.model = args.model
    if getattr(args, "ctx", 0):
        cfg.ctx = args.ctx
    rest = list(getattr(args, "claude_args", []) or [])
    if rest[:1] == ["--"]:
        rest = rest[1:]

    exe = find_claude()
    printing = bool(getattr(args, "print_env", False))
    if not exe and not printing:
        ui.error("Claude Code is not installed (no `claude` on the PATH). "
                 "Install it from https://claude.com/claude-code and run this "
                 "again, or use `revo claude --print-env` to see the settings.")
        return 1

    server = None
    port = int(getattr(args, "port", 0) or 0) or cfg.port
    if running_server(port):
        ui.info(f"using the revo server already running on port {port}")
        url = f"http://127.0.0.1:{port}"
        ctx = 0
    elif printing:
        url = f"http://127.0.0.1:{port}"
        ctx = int(cfg.ctx or 0)
    else:
        try:
            import uvicorn
            from .server import create_app
        except ImportError:
            ui.error("this needs fastapi and uvicorn: pip install 'revo[serve]'")
            return 1
        if getattr(args, "port", 0) == 0:
            port = _free_port()
        cfg.host = "127.0.0.1"
        app = create_app(cfg)
        mgr = app.state.mgr
        url = f"http://127.0.0.1:{port}"
        # load the model before Claude Code takes the terminal: what goes
        # wrong here has to be readable, and the first prompt should not
        # also wait for a load
        import asyncio
        loop = asyncio.new_event_loop()
        try:
            with ui.console.status("loading the model"):
                loaded = loop.run_until_complete(mgr.get(""))
        except Exception as e:
            ui.error(str(e))
            return 1
        ctx = int(getattr(loaded.engine, "n_ctx", 0) or loaded.plan.ctx or 0)
        cfg.model = loaded.alias
        ui.ok(f"{loaded.alias} is loaded ({ctx:,} tokens of context)")

        # the engine was started on `loop`; the server must run on the same one
        config = uvicorn.Config(app, host="127.0.0.1", port=port,
                                log_level="error", access_log=False)
        server = uvicorn.Server(config)
        server.install_signal_handlers = lambda: None      # type: ignore

        def serve() -> None:
            asyncio.set_event_loop(loop)
            loop.run_until_complete(server.serve())
        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        deadline = time.time() + 30
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        if not server.started:
            ui.error(f"the server did not start on port {port}")
            return 1

    env = claude_env(url, cfg.token, cfg.model, ctx)
    if printing:
        for line in shell_lines(env):
            print(line)
        return 0
    ui.info(f"Claude Code is using revo at {url}; the model is slower than "
            "the one it was written for, so give its first reply time")
    from . import modulator
    exe = modulator.real_claude(exe)
    if getattr(args, "no_modulator", False) or not cfg.modulator:
        pass
    elif modulator.installed():
        review = cfg.modulator_review and not getattr(args, "no_review", False)
        extra = modulator.session(env, exe, env["ANTHROPIC_MODEL"], review, rest)
        if extra:
            rest = extra + rest
            ui.info("Modulator is on: a finish waits for the project's checks"
                    + (", then this model reviews its own change" if review else ""))
    else:
        ui.info("`revo modulator install` adds checks that catch a model's mistakes")
    try:
        code = subprocess.call([exe] + rest, env=env)
    except KeyboardInterrupt:
        code = 130
    finally:
        if server is not None:
            server.should_exit = True
            thread.join(timeout=30)      # the model is unloaded on the way out
    return int(code)
