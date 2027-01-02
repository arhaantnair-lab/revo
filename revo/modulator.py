"""Modulator (https://github.com/PathGuided/modulator, Apache-2.0) in `revo claude`.

Modulator is a set of Claude Code hooks: it reminds a model of checks it has
skipped, does not let it finish while tests or type checks are open, and has
a fresh session review the change. `revo modulator install` fetches one
fixed commit, builds its Claude Code plugin and keeps it under ~/.revo;
`revo claude` then loads it for that session only. The person's own Claude
Code settings are not touched, and its settings and records are kept in
~/.revo as well.

Changed in the copy, each because a local model on a PC needs it:

* time: a review may take 4 minutes and a finish 10 as published, which a
  model at a few tokens a second does not meet. Both come from the
  environment here, and are long.
* Windows: a review could not start when Claude Code came from npm (only a
  `claude.cmd` is on the PATH). The program behind it is named directly.

Added: revo's own check of each written file (syntax, and imports of
packages that do not exist), see tools/check.py.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

from .config import revo_home

REPO = "https://github.com/PathGuided/modulator.git"
COMMIT = "80b2b6f9fece6f405a2f0c5a069dfae5305831cb"
BUILD = 1                       # of the changes below: a new number builds anew
NODE = (22, 19)
REVIEW_S, FINISH_S = 6000, 7200
NEEDED = ["/package.json", "/LICENSE", "/NOTICE", "/src/", "/packs/", "/schema/", "/scripts/",
          "/pi-skills/", "/extensions/"]

_HOOK = "src/adapters/claude-code/hook.mjs"
_REVIEW = "src/adapters/claude-code/spawn-review.mjs"
PATCHES = [
    (_REVIEW, "export const REVIEW_TIMEOUT_MS = 240_000;",
     "export const REVIEW_TIMEOUT_MS = Number(process.env.REVO_REVIEW_MS) || 240_000; // changed by revo"),
    (_REVIEW, "      child = spawnPi(program, args, {",
     "      // changed by revo: npm on Windows puts only a claude.cmd on the PATH\n"
     "      child = spawnPi(program === 'claude' && process.env.REVO_CLAUDE_EXE || program, args, {"),
    (_HOOK, "const STOP_TIMEOUT_MS = 600_000;",
     "const STOP_TIMEOUT_MS = Number(process.env.REVO_FINISH_MS) || 600_000; // changed by revo"),
]
# these run another command of Claude Code, not a session
SUBCOMMANDS = {"mcp", "plugin", "plugins", "config", "update", "upgrade", "doctor",
               "auth", "install", "setup-token", "agents"}


class Problem(Exception):
    pass


def home() -> Path:
    return revo_home() / "modulator"


def plugin_dir() -> Path:
    return home() / f"{COMMIT[:12]}-{BUILD}"


def installed() -> bool:
    return (plugin_dir() / _HOOK).is_file()


def node_problem() -> str:
    node = shutil.which("node")
    if not node:
        return "Node.js is not installed"
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=20).stdout
        have = tuple(int(x) for x in out.strip().lstrip("v").split(".")[:2])
    except (OSError, ValueError, subprocess.SubprocessError):
        return "`node --version` gave no answer"
    return "" if have >= NODE else f"Node.js {out.strip()} is too old"


def patch(root: Path) -> None:
    """Make the changes. Text that is not there exactly once means this is not
    the code they were written for, and nothing is installed."""
    for name, old, new in PATCHES:
        p = root / name
        s = p.read_bytes().decode("utf-8").replace("\r\n", "\n")
        if s.count(old) != 1:
            raise Problem(f"{name} is not as expected")
        p.write_bytes(s.replace(old, new).encode("utf-8"))
    p = root / "hooks" / "hooks.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for entry in d["hooks"]["Stop"]:
        for h in entry["hooks"]:
            h["timeout"] = FINISH_S
    check = Path(__file__).with_name("tools") / "check.py"
    d["hooks"]["PostToolUse"].append({
        "matcher": "Edit|MultiEdit|Write",
        "hooks": [{"type": "command", "command": sys.executable,
                   "args": ["-I", str(check), "--hook"], "timeout": 60}]})
    p.write_text(json.dumps(d, indent=2), encoding="utf-8")


def _rmtree(path: Path) -> None:
    def writable(fn, p, _):             # git marks its objects read-only
        os.chmod(p, stat.S_IWRITE)
        fn(p)
    shutil.rmtree(path, onerror=writable)


def _run(argv: list[str], cwd: Path) -> None:
    r = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    if r.returncode:
        raise Problem(f"{Path(argv[0]).stem} {argv[1]}: {(r.stderr or r.stdout).strip()[-400:]}")


def install(source: str = REPO) -> Path:
    """Fetch the fixed commit, build the plugin and put it in place."""
    if installed():
        return plugin_dir()
    why = node_problem()
    if why:
        raise Problem(f"{why}; Modulator needs {NODE[0]}.{NODE[1]} or later (https://nodejs.org)")
    git = shutil.which("git")
    if not git:
        raise Problem("git is not installed")
    home().mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="build-", dir=home()))
    try:
        src = tmp / "src"
        src.mkdir()
        _run([git, "init", "-q"], src)
        # the documents, trials and tests are thousands of files nobody needs here
        _run([git, "sparse-checkout", "set", "--no-cone", *NEEDED], src)
        _run([git, "fetch", "-q", "--depth", "1", source, COMMIT], src)
        _run([git, "-c", "core.autocrlf=false", "checkout", "-q", COMMIT], src)
        _run([shutil.which("node"), "scripts/build-plugin.mjs", str(tmp / "out")], src)
        built = tmp / "out" / "claude-code"
        patch(built)
        if plugin_dir().exists():
            _rmtree(plugin_dir())
        built.replace(plugin_dir())
    finally:
        _rmtree(tmp)
    return plugin_dir()


def real_claude(exe: str) -> str:
    """The program behind npm's claude.cmd, or `exe` itself."""
    if Path(exe).suffix.lower() in (".cmd", ".bat", ""):
        p = Path(exe).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
        if p.is_file():
            return str(p)
    return exe


def session(env: dict, exe: str, model: str, review: bool, rest: list[str]) -> list[str]:
    """Set `env` up and return the arguments that load the plugin."""
    if not installed() or (rest and rest[0] in SUBCOMMANDS):
        return []
    settings = home() / "settings.json"
    # in the shape Modulator reads: the reviewer is this model, by way of `claude`
    settings.write_text(json.dumps({"review_model": f"anthropic/{model}"} if review else {}),
                        encoding="utf-8")
    env.setdefault("MODULATOR_ROLE", "build")
    env["MODULATOR_USER_CONFIG"] = str(settings)
    env["MODULATOR_STATE_DIR"] = str(home() / "state")
    env["REVO_REVIEW_MS"] = str(REVIEW_S * 1000)
    env["REVO_FINISH_MS"] = str(FINISH_S * 1000)
    env["REVO_CLAUDE_EXE"] = real_claude(exe)
    return ["--plugin-dir", str(plugin_dir())]
