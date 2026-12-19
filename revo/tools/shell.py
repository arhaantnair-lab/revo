"""Command execution. The sharpest tool in the box, so it has the most guards."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import REGISTRY, ToolResult, obj, _str, _int, _bool

# Patterns that are almost never what the user wanted and are unrecoverable.
# These are refused outright rather than sent for approval, because an approval
# prompt for `rm -rf /` is a trap, not a safeguard.
HARD_DENY = [
    (r":\(\)\s*\{\s*:\|:\s*&\s*\}\s*;?\s*:", "fork bomb"),
    (r"\bmkfs(\.|\s)", "filesystem format"),
    (r"\bdd\b[^|]*\bof=/dev/(sd|nvme|disk|hd)", "raw write to a block device"),
    (r">\s*/dev/(sd|nvme|disk|hd)[a-z0-9]*\s*$", "raw write to a block device"),
    (r"\b(shutdown|reboot|halt|poweroff)\b", "power state change"),
    (r"Remove-Item[^|]*-Recurse[^|]*\b[A-Za-z]:\\?\s*$", "recursive delete of a drive"),
    (r"\bformat\s+[a-zA-Z]:", "drive format"),
    (r"\bcipher\s+/w", "free-space wipe"),
    (r"\bdiskpart\b", "partition editor"),
    (r"\bchmod\s+(-[a-zA-Z]+\s+)*777\s+/(\s|$)", "world-writable root"),
    (r"\bchown\s+(-[a-zA-Z]+\s+)*\S+\s+/(\s|$)", "recursive chown of /"),
    (r"\bgit\s+push\b[^|]*--force", "force push"),
    (r"\bcurl\b[^|]*\|\s*(sudo\s+)?(ba)?sh", "piping a download straight into a shell"),
    (r"\bwget\b[^|]*\|\s*(sudo\s+)?(ba)?sh", "piping a download straight into a shell"),
    (r"\biwr\b[^|]*\|\s*iex", "piping a download straight into PowerShell"),
]

# Commands that only read. In `readonly` approval mode only these run.
READ_ONLY_PREFIXES = {
    "ls", "dir", "cat", "type", "head", "tail", "less", "more", "wc", "file",
    "stat", "find", "grep", "rg", "ag", "which", "where", "whoami", "pwd",
    "echo", "date", "env", "printenv", "uname", "hostname", "df", "du", "ps",
    "top", "tree", "diff", "sort", "uniq", "cut", "awk", "sed", "jq", "python",
    "python3", "node", "git", "gh", "docker", "kubectl", "npm", "pip", "cargo",
    "go", "make", "pytest", "curl", "wget", "ping", "nslookup", "dig",
    "Get-ChildItem", "Get-Content", "Get-Item", "Select-String", "Measure-Object",
}
_GIT_WRITE = {"push", "commit", "reset", "rebase", "merge", "clean", "checkout",
              "cherry-pick", "revert", "tag", "branch", "stash", "am", "apply"}


# Targets that must never be the subject of a recursive delete.
_ROOT_TARGETS = re.compile(
    r"(^|\s)(/|/\*|~|~/|\$HOME|%USERPROFILE%|[A-Za-z]:[\\/]?|"
    r"/(bin|boot|dev|etc|home|lib|lib64|opt|proc|root|sbin|srv|sys|usr|var)/?)"
    r"(\s|$)")


def _is_destructive_rm(cmd: str) -> bool:
    """Recursive/forced delete aimed at a root-ish target.

    Parsing the flags rather than pattern-matching the whole line matters:
    `rm -rf /` and `rm -rf --no-preserve-root /` and `rm --recursive --force /`
    are the same command, and a single regex over the literal text misses the
    variants. We tokenise, collect the flags, and look at the operands.
    """
    toks = cmd.strip().split()
    if not toks:
        return False
    # find an `rm` invocation (possibly behind sudo/env)
    i = 0
    while i < len(toks) and Path(toks[i]).name in ("sudo", "doas", "env", "time"):
        i += 1
    if i >= len(toks) or Path(toks[i]).name not in ("rm", "rm.exe"):
        return False

    recursive = force = False
    operands = []
    for t in toks[i + 1:]:
        if t.startswith("--"):
            name = t[2:].split("=")[0].lower()
            if name in ("recursive", "dir"):
                recursive = True
            elif name == "force":
                force = True
            # --no-preserve-root and friends are flags, never operands
        elif t.startswith("-") and len(t) > 1:
            letters = t[1:]
            if "r" in letters or "R" in letters:
                recursive = True
            if "f" in letters:
                force = True
        else:
            operands.append(t)

    if not (recursive or force):
        return False
    for op in operands:
        if _ROOT_TARGETS.search(f" {op} "):
            return True
    return False


def check_denied(cmd: str) -> str | None:
    if _is_destructive_rm(cmd):
        return "a recursive delete of a system or home directory"
    for pat, why in HARD_DENY:
        if re.search(pat, cmd, re.IGNORECASE):
            return why
    return None


def is_read_only(cmd: str) -> bool:
    """Conservative: any shell metacharacter means we cannot reason about it."""
    if re.search(r"[>;&|`$]|\n", cmd):
        return False
    parts = cmd.strip().split()
    if not parts:
        return False
    head = Path(parts[0]).name
    if head not in READ_ONLY_PREFIXES:
        return False
    if head == "git" and len(parts) > 1 and parts[1] in _GIT_WRITE:
        return False
    if head in ("pip", "npm", "cargo", "go") and len(parts) > 1 and \
            parts[1] in ("install", "uninstall", "add", "remove", "publish", "i"):
        return False
    if head in ("python", "python3", "node") and "-c" in parts:
        return False
    if head == "docker" and len(parts) > 1 and parts[1] not in ("ps", "images",
                                                                "version", "info",
                                                                "logs", "inspect"):
        return False
    return True


def default_shell() -> tuple[list[str], str]:
    """(argv prefix, label) for running a command string."""
    if os.name == "nt":
        pwsh = shutil.which("pwsh") or shutil.which("powershell")
        if pwsh:
            return ([pwsh, "-NoProfile", "-NonInteractive", "-Command"], "powershell")
        return (["cmd", "/c"], "cmd")
    sh = shutil.which("bash") or shutil.which("sh") or "/bin/sh"
    return ([sh, "-lc"], Path(sh).name)


@REGISTRY.tool(
    "run_command",
    "Run a shell command in the working directory and return its output. "
    "Use for builds, tests, git, package managers and any CLI. Avoid "
    "interactive commands - there is no stdin.",
    obj({"command": _str("The command line to run."),
         "cwd": _str("Directory to run in. Defaults to the working directory.",
                     default=""),
         "timeout": _int("Seconds before the command is killed.", default=120),
         "shell": _str("Override the shell: bash, sh, powershell, cmd.", default="")},
        ["command"]),
    writes=True, dangerous=True, group="shell")
def run_command(ctx, command: str, cwd: str = "", timeout: int = 120,
                shell: str = "") -> ToolResult:
    cmd = (command or "").strip()
    if not cmd:
        return ToolResult(error="empty command")
    why = check_denied(cmd)
    if why:
        return ToolResult(error=f"refused: this looks like {why}. If you really "
                                f"mean it, run it yourself outside revo.")

    if shell:
        s = shell.lower()
        if s in ("powershell", "pwsh"):
            exe = shutil.which("pwsh") or shutil.which("powershell")
            prefix = [exe, "-NoProfile", "-NonInteractive", "-Command"] if exe else None
        elif s == "cmd":
            prefix = ["cmd", "/c"]
        else:
            exe = shutil.which(s) or shutil.which("bash") or shutil.which("sh")
            prefix = [exe, "-lc"] if exe else None
        if not prefix:
            return ToolResult(error=f"shell {shell!r} not available")
        label = s
    else:
        prefix, label = default_shell()

    workdir = Path(cwd).expanduser() if cwd else Path(ctx.cwd)
    if not workdir.is_absolute():
        workdir = Path(ctx.cwd) / workdir
    if not workdir.exists():
        return ToolResult(error=f"cwd {workdir} does not exist")

    timeout = max(1, min(int(timeout or 120), ctx.max_timeout))
    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env["REVO"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["NO_COLOR"] = "1"
    env.pop("PYTHONSTARTUP", None)

    # PowerShell's -Command returns its own success/failure, not the exit code
    # of the program it ran, so `python fail.py` exiting 3 would surface as 1.
    # Re-exporting $LASTEXITCODE is the only way to see the real code.
    run_cmd = cmd
    if label in ("powershell", "pwsh"):
        run_cmd = (f"{cmd}\n"
                   f"if ($LASTEXITCODE -ne $null) {{ exit $LASTEXITCODE }}")

    try:
        p = subprocess.run(prefix + [run_cmd], capture_output=True, text=True,
                           timeout=timeout, cwd=str(workdir), env=env,
                           encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        partial = (e.stdout or "") + (e.stderr or "")
        return ToolResult(error=f"timed out after {timeout}s",
                          content=partial[-4000:] if partial else "",
                          meta={"timeout": True})
    except FileNotFoundError as e:
        return ToolResult(error=f"shell not found: {e}")

    out = (p.stdout or "")
    err = (p.stderr or "")
    body = out
    if err.strip():
        body += ("\n--- stderr ---\n" if out.strip() else "") + err
    body = body.strip() or "(no output)"
    head = f"exit {p.returncode} [{label}]"
    return ToolResult(
        content=f"{head}\n{body}",
        display=f"$ {cmd[:70]}{'...' if len(cmd) > 70 else ''}  -> exit {p.returncode}",
        error="" if p.returncode == 0 else "",
        meta={"exit_code": p.returncode, "cwd": str(workdir)})


@REGISTRY.tool(
    "python",
    "Run a Python snippet in a fresh interpreter and return stdout. Good for "
    "calculation, data munging and quick checks. State is not kept between calls.",
    obj({"code": _str("Python source to execute."),
         "timeout": _int("Seconds before it is killed.", default=60)},
        ["code"]),
    writes=True, dangerous=True, group="shell")
def python_tool(ctx, code: str, timeout: int = 60) -> ToolResult:
    if not (code or "").strip():
        return ToolResult(error="empty code")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False,
                                     encoding="utf-8", dir=ctx.scratch) as f:
        f.write(code)
        path = f.name
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env.pop("PYTHONSTARTUP", None)
    try:
        # -I isolates: no cwd on sys.path, no user site-packages, so a stray
        # json.py in the working directory cannot hijack an import.
        p = subprocess.run([sys.executable, "-I", path], capture_output=True,
                           text=True, timeout=max(1, min(int(timeout or 60),
                                                         ctx.max_timeout)),
                           cwd=str(ctx.cwd), env=env, encoding="utf-8",
                           errors="replace", stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return ToolResult(error=f"timed out after {timeout}s")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    body = (p.stdout or "").strip()
    if (p.stderr or "").strip():
        body += ("\n--- stderr ---\n" if body else "") + p.stderr.strip()
    return ToolResult(content=body or "(no output)",
                      display=f"python ({len(code)} chars) -> exit {p.returncode}",
                      meta={"exit_code": p.returncode})
