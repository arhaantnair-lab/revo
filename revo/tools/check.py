"""Checking what the model just wrote, so a mistake is caught by the machine
and not believed.

A model that invents a package name or leaves a bracket open will say the
file is done. After every write or edit of a code file revo checks it and
puts the result in what the model reads back: the syntax (Python, JSON,
TOML, JavaScript when node is installed) and, for Python, every import: a
module that is neither installed nor a file in the project is named as not
found. The model then fixes a real error instead of building on an imagined
one. `REVO_CHECK=0` turns it off.

It checks that code is well-formed and that what it imports exists. It
does not check that the code does what was asked; running it does that.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

MAX_BYTES = 2 << 20


def _python(path: Path, text: str, root: Path) -> list[str]:
    try:
        tree = ast.parse(text, filename=path.name)
    except SyntaxError as e:
        return [f"syntax error at line {e.lineno}: {e.msg}"]
    out, seen = [], set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [(a.name, node.lineno) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            names = [(node.module, node.lineno)]
        else:
            continue
        for name, line in names:
            top = name.split(".")[0]
            if top in seen:
                continue
            seen.add(top)
            if not _module_exists(top, path, root):
                out.append(f"line {line}: import '{top}' was not found: it is not "
                           f"installed and there is no {top}.py or {top}/ in the project")
    return out


def _module_exists(top: str, path: Path, root: Path) -> bool:
    if top in sys.builtin_module_names or top in getattr(sys, "stdlib_module_names", ()):
        return True
    for base in {path.parent, root, root / "src"}:
        if (base / f"{top}.py").is_file() or (base / top).is_dir():
            return True
    for env in (root / ".venv", root / "venv", Path(os.environ.get("VIRTUAL_ENV") or root / ".venv")):
        for site in (env / "Lib" / "site-packages", *env.glob("lib/python*/site-packages")):
            if (site / top).is_dir() or any(site.glob(f"{top}.*")):
                return True               # the project's own environment
    try:
        return importlib.util.find_spec(top) is not None
    except Exception:
        return True                       # could not tell: do not accuse


def _node(path: Path) -> list[str]:
    node = shutil.which("node")
    if not node:
        return []
    try:
        r = subprocess.run([node, "--check", str(path)], capture_output=True, text=True,
                           timeout=15)
    except Exception:
        return []
    if r.returncode == 0:
        return []
    lines = [x for x in (r.stderr or "").splitlines() if x.strip()]
    msg = next((x for x in lines if "Error" in x), lines[-1] if lines else "syntax error")
    where = next((x for x in lines if str(path.name) in x), "")
    return [f"{msg.strip()} ({where.strip()})" if where else msg.strip()]


def check_code(path, text: str, root=None) -> tuple[bool, list[str]]:
    """(checked, problems). checked is False for a kind of file there is no
    check for, and then problems is empty."""
    if os.environ.get("REVO_CHECK", "1") == "0" or len(text) > MAX_BYTES:
        return False, []
    path = Path(path)
    root = Path(root) if root else path.parent
    ext = path.suffix.lower()
    try:
        if ext in (".py", ".pyw"):
            return True, _python(path, text, root)
        if ext == ".json":
            try:
                json.loads(text)
            except json.JSONDecodeError as e:
                return True, [f"not valid JSON at line {e.lineno}, column {e.colno}: {e.msg}"]
            return True, []
        if ext == ".toml":
            import tomllib
            try:
                tomllib.loads(text)
            except tomllib.TOMLDecodeError as e:
                return True, [f"not valid TOML: {e}"]
            return True, []
        if ext in (".js", ".mjs", ".cjs"):
            if not shutil.which("node"):
                return False, []
            return True, _node(path)
    except Exception:
        return False, []
    return False, []


def hook() -> None:
    """Claude Code's PostToolUse: its JSON on stdin; an answer only if there is
    something wrong with the file."""
    try:
        d = json.loads(sys.stdin.buffer.read().decode("utf-8"))
        path = Path(d["cwd"]) / d["tool_input"]["file_path"]
        root = os.environ.get("CLAUDE_PROJECT_DIR") or d["cwd"]
        said, problems = note(path, path.read_text(encoding="utf-8-sig"), root)
    except Exception:
        return
    if problems:
        print(json.dumps({"decision": "block", "reason": f"{path.name}: {said.strip()}"}))


def note(path, text: str, root=None) -> tuple[str, list[str]]:
    """The line to add to a write tool's answer, and the problems found."""
    checked, problems = check_code(path, text, root)
    if not checked:
        return "", []
    if not problems:
        return "\nchecked: no syntax errors, imports found", []
    return ("\nCHECK FAILED - fix this before going on, and do not report the file as done:\n"
            + "\n".join(f"  - {p}" for p in problems[:12])), problems


if __name__ == "__main__" and sys.argv[1:] == ["--hook"]:
    hook()
