"""Shell hooks around tool calls.

Two events: `pre_tool`, which can refuse the call, and `post_tool`, which
reacts to it. The use that justifies the feature is a formatter: edit a Python
file, have `ruff format` run on it, without the model having to remember. The
second use is a guard -- refuse any write under `migrations/` -- which is
worth more than a prompt instruction because it holds even when the model
ignores the instruction.

Configuration lives in `.revo/hooks.json` in the project, or
`~/.revo/hooks.json` for every project:

    {"pre_tool": [{"match": "write_file|edit_file",
                   "command": "python scripts/guard.py",
                   "blocking": true}],
     "post_tool": [{"match": "edit_file", "command": "ruff format"}]}

`match` is a regular expression over the tool name. The hook receives a JSON
object on stdin: event, tool, args, and for post_tool the result summary. A
blocking pre_tool hook that exits non-zero refuses the call and its stderr
becomes the reason the model is told.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

HOOK_TIMEOUT = 30


@dataclass
class Hook:
    event: str
    match: str
    command: str
    blocking: bool = False
    source: str = ""

    def applies_to(self, tool: str) -> bool:
        try:
            return re.search(self.match, tool) is not None
        except re.error:
            # A broken regex must not silently match everything, nor crash the
            # session: treat it as matching nothing and let `revo doctor` say so.
            return False


def hooks_files(cwd: str, home: Path) -> list[Path]:
    return [Path(cwd) / ".revo" / "hooks.json", home / "hooks.json"]


def load_hooks(cwd: str, home: Path) -> tuple[list[Hook], list[str]]:
    """Returns (hooks, problems). Project hooks run before personal ones."""
    hooks: list[Hook] = []
    problems: list[str] = []
    for f in hooks_files(cwd, home):
        if not f.is_file():
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            problems.append(f"{f}: {e}")
            continue
        if not isinstance(data, dict):
            problems.append(f"{f}: expected an object at the top level")
            continue
        for event in ("pre_tool", "post_tool"):
            entries = data.get(event) or []
            if not isinstance(entries, list):
                problems.append(f"{f}: {event} must be a list")
                continue
            for e in entries:
                if not isinstance(e, dict) or not e.get("command"):
                    problems.append(f"{f}: {event} entry needs a command")
                    continue
                m = e.get("match", ".*")
                try:
                    re.compile(m)
                except re.error as err:
                    problems.append(f"{f}: bad match {m!r}: {err}")
                    continue
                hooks.append(Hook(event=event, match=m,
                                  command=str(e["command"]),
                                  blocking=bool(e.get("blocking")),
                                  source=str(f)))
    return hooks, problems


async def run_hooks(hooks: list[Hook], event: str, tool: str, payload: dict,
                    cwd: str) -> tuple[bool, str]:
    """Run the hooks for one event. Returns (allowed, reason_if_refused)."""
    for h in hooks:
        if h.event != event or not h.applies_to(tool):
            continue
        body = json.dumps({"event": event, "tool": tool, **payload})
        try:
            proc = await asyncio.create_subprocess_shell(
                h.command, cwd=cwd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE)
            out, err = await asyncio.wait_for(
                proc.communicate(body.encode()), timeout=HOOK_TIMEOUT)
            code = proc.returncode
        except asyncio.TimeoutError:
            # A hung hook must not hang the session. A blocking one that times
            # out refuses, because "I could not check" is not "it is fine".
            if h.blocking and event == "pre_tool":
                return False, (f"hook {h.command!r} timed out after "
                               f"{HOOK_TIMEOUT}s, so {tool} was not allowed")
            continue
        except Exception as e:
            if h.blocking and event == "pre_tool":
                return False, f"hook {h.command!r} could not run: {e}"
            continue
        if code != 0 and h.blocking and event == "pre_tool":
            why = (err or out or b"").decode("utf-8", "replace").strip()
            return False, (f"refused by hook {h.command!r}"
                           + (f": {why[:400]}" if why else ""))
    return True, ""
