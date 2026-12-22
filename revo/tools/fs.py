"""Filesystem tools, confined to a sandbox root."""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from pathlib import Path

from . import REGISTRY, ToolResult, obj, _str, _int, _bool

MAX_READ = 400_000
BINARY_SNIFF = 8192


def _check(ctx, p, text: str):
    """What the machine found wrong with a file just written (see check.py)."""
    from .check import note
    try:
        root = getattr(ctx, "cwd", None) or getattr(ctx, "root", None) or p.parent
        return note(p, text, root)
    except Exception:
        return "", []


def resolve(ctx, path: str, must_exist: bool = False) -> Path:
    """Resolve a path inside the sandbox, refusing escapes."""
    root = Path(ctx.sandbox_root).resolve()
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = (Path(ctx.cwd) / p)
    try:
        p = p.resolve()
    except Exception:
        p = p.absolute()
    if ctx.sandbox_enforced:
        try:
            p.relative_to(root)
        except ValueError:
            raise PermissionError(
                f"{p} is outside the sandbox root {root}. "
                f"Start revo in that directory, or set sandbox_root.")
    if must_exist and not p.exists():
        raise FileNotFoundError(f"{p} does not exist")
    return p


def unified_diff(before: str, after: str, path: str, *,
                 context: int = 3, max_lines: int = 60) -> str:
    """A unified diff of one file's change, for the user to read.

    An agent that edits files has to show its work. Reporting "edited app.py"
    asks the reader to trust a change they cannot see; a diff lets them catch
    a wrong edit in the second it takes to glance at it.
    """
    import difflib
    a = before.splitlines(keepends=False)
    b = after.splitlines(keepends=False)
    lines = list(difflib.unified_diff(a, b, lineterm="", n=context,
                                      fromfile=path, tofile=path))
    if len(lines) > max_lines:
        kept = lines[:max_lines]
        kept.append(f"... {len(lines) - max_lines} more diff lines")
        lines = kept
    return "\n".join(lines)


def _is_binary(p: Path) -> bool:
    try:
        with p.open("rb") as f:
            chunk = f.read(BINARY_SNIFF)
        return b"\x00" in chunk
    except Exception:
        return False


def rel(ctx, p: Path) -> str:
    try:
        return str(p.relative_to(Path(ctx.cwd)))
    except ValueError:
        return str(p)


@REGISTRY.tool(
    "read_file",
    "Read a text file. Returns numbered lines. Use offset/limit for big files "
    "instead of reading everything.",
    obj({"path": _str("File path, absolute or relative to the working directory."),
         "offset": _int("1-based first line to read.", default=1),
         "limit": _int("How many lines to read. Default 2000.", default=2000)},
        ["path"]),
    group="fs")
def read_file(ctx, path: str, offset: int = 1, limit: int = 2000) -> ToolResult:
    p = resolve(ctx, path, must_exist=True)
    if p.is_dir():
        return ToolResult(error=f"{rel(ctx,p)} is a directory; use list_dir")
    if _is_binary(p):
        return ToolResult(error=f"{rel(ctx,p)} looks binary ({p.stat().st_size} bytes)")
    offset = max(1, int(offset or 1))
    limit = max(1, min(int(limit or 2000), 20000))
    out, total = [], 0
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            total = i
            if i < offset:
                continue
            if len(out) >= limit:
                continue
            out.append(f"{i:6d}\t{line.rstrip(chr(10))}")
    body = "\n".join(out)
    trunc = total > offset + len(out) - 1
    if trunc:
        body += f"\n... [{total - (offset + len(out) - 1)} more lines; " \
                f"read with offset={offset + len(out)}]"
    return ToolResult(content=body or "(empty file)",
                      display=f"read {rel(ctx,p)} ({len(out)} lines)",
                      truncated=trunc, meta={"lines": total, "path": str(p)})


@REGISTRY.tool(
    "write_file",
    "Create or overwrite a file with exact content. Parent directories are "
    "created. Prefer edit_file for changes to an existing file.",
    obj({"path": _str("File to write."),
         "content": _str("Full file content.")},
        ["path", "content"]),
    writes=True, group="fs")
def write_file(ctx, path: str, content: str) -> ToolResult:
    p = resolve(ctx, path)
    existed = p.exists()
    old_len = p.stat().st_size if existed else 0
    # Read the old text before clobbering it, so overwriting a file can show
    # what it replaced. This is the destructive one of the two write tools,
    # so it is the one that most needs to be visible.
    before = ""
    if existed and not _is_binary(p):
        try:
            before = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            before = ""
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    verb = "overwrote" if existed else "created"
    name = rel(ctx, p)
    meta = {"path": str(p), "existed": existed, "old_size": old_len}
    if existed and before and before != content:
        meta["diff"] = unified_diff(before, content, name)
    said, problems = _check(ctx, p, content)
    if problems:
        meta["check"] = problems
    return ToolResult(
        content=f"{verb} {name} ({len(content)} bytes, "
                f"{content.count(chr(10))+1} lines)" + said,
        display=f"{verb} {name}" + (f" ({len(problems)} problem(s) found)" if problems else ""),
        meta=meta)


@REGISTRY.tool(
    "edit_file",
    "Replace an exact string in a file. old_text must appear exactly once "
    "unless replace_all is true. This is the safe way to change code.",
    obj({"path": _str("File to edit."),
         "old_text": _str("Exact text to replace, including indentation."),
         "new_text": _str("Replacement text. Empty string deletes."),
         "replace_all": _bool("Replace every occurrence.", default=False)},
        ["path", "old_text", "new_text"]),
    writes=True, group="fs")
def edit_file(ctx, path: str, old_text: str, new_text: str,
              replace_all: bool = False) -> ToolResult:
    p = resolve(ctx, path, must_exist=True)
    src = p.read_text(encoding="utf-8", errors="replace")
    n = src.count(old_text)
    if n == 0:
        hint = ""
        stripped = old_text.strip()
        if stripped and stripped in src:
            hint = " (found it ignoring surrounding whitespace - match exactly)"
        return ToolResult(error=f"old_text not found in {rel(ctx,p)}{hint}")
    if n > 1 and not replace_all:
        return ToolResult(
            error=f"old_text appears {n} times in {rel(ctx,p)}; include more "
                  f"surrounding context to make it unique, or set replace_all")
    out = src.replace(old_text, new_text) if replace_all \
        else src.replace(old_text, new_text, 1)
    p.write_text(out, encoding="utf-8")
    # report the changed region so the model can see what it did
    idx = src.find(old_text)
    line_no = src[:idx].count("\n") + 1
    name = rel(ctx, p)
    said, problems = _check(ctx, p, out)
    return ToolResult(
        content=f"edited {name} at line {line_no} "
                f"({n if replace_all else 1} replacement(s), "
                f"{len(src)} -> {len(out)} bytes)" + said,
        display=f"edited {name}:{line_no}" + (f" ({len(problems)} problem(s) found)" if problems else ""),
        meta={"path": str(p), "line": line_no,
              "count": n if replace_all else 1,
              "diff": unified_diff(src, out, name),
              **({"check": problems} if problems else {})})


@REGISTRY.tool(
    "list_dir",
    "List a directory. Shows type and size. Not recursive by default.",
    obj({"path": _str("Directory. Defaults to the working directory.", default="."),
         "recursive": _bool("Walk subdirectories.", default=False),
         "limit": _int("Max entries.", default=300)}),
    group="fs")
def list_dir(ctx, path: str = ".", recursive: bool = False,
             limit: int = 300) -> ToolResult:
    p = resolve(ctx, path, must_exist=True)
    if not p.is_dir():
        return ToolResult(error=f"{rel(ctx,p)} is not a directory")
    skip = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache",
            ".pytest_cache", "dist", "build", ".next", "target", ".tox"}
    rows, n = [], 0
    if recursive:
        for root, dirs, files in os.walk(p):
            dirs[:] = [d for d in dirs if d not in skip and not d.startswith(".")]
            for f in sorted(files):
                if n >= limit:
                    break
                fp = Path(root) / f
                try:
                    rows.append(f"{fp.stat().st_size:>10}  {rel(ctx, fp)}")
                except OSError:
                    continue
                n += 1
            if n >= limit:
                break
    else:
        for e in sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
            if n >= limit:
                break
            if e.name in skip:
                continue
            try:
                rows.append(f"{'     <dir>' if e.is_dir() else f'{e.stat().st_size:>10}'}"
                            f"  {e.name}{'/' if e.is_dir() else ''}")
            except OSError:
                continue
            n += 1
    body = "\n".join(rows) or "(empty)"
    if n >= limit:
        body += f"\n... [truncated at {limit} entries]"
    return ToolResult(content=f"{p}\n{body}", display=f"listed {rel(ctx,p)} ({n})",
                      truncated=n >= limit)


@REGISTRY.tool(
    "glob",
    "Find files by glob pattern, newest first. Example: '**/*.py'.",
    obj({"pattern": _str("Glob pattern, e.g. src/**/*.ts"),
         "path": _str("Directory to search from.", default="."),
         "limit": _int("Max results.", default=200)},
        ["pattern"]),
    group="fs")
def glob_tool(ctx, pattern: str, path: str = ".", limit: int = 200) -> ToolResult:
    p = resolve(ctx, path, must_exist=True)
    skip = ("/.git/", "/node_modules/", "/__pycache__/", "/.venv/", "/dist/", "/build/")
    hits = []
    try:
        for m in p.glob(pattern):
            s = str(m).replace("\\", "/")
            if any(k in s + "/" for k in skip):
                continue
            if m.is_file():
                hits.append(m)
    except (NotImplementedError, ValueError) as e:
        return ToolResult(error=f"bad pattern {pattern!r}: {e}")
    hits.sort(key=lambda f: -f.stat().st_mtime)
    hits = hits[:max(1, limit)]
    if not hits:
        return ToolResult(content=f"no files match {pattern!r} under {rel(ctx,p)}",
                          display=f"glob {pattern}: 0")
    return ToolResult(content="\n".join(rel(ctx, h) for h in hits),
                      display=f"glob {pattern}: {len(hits)} files")


@REGISTRY.tool(
    "grep",
    "Search file contents with a regular expression. Returns matching lines "
    "with file:line prefixes.",
    obj({"pattern": _str("Python regular expression."),
         "path": _str("File or directory to search.", default="."),
         "glob": _str("Only search files matching this glob, e.g. '*.py'.", default=""),
         "ignore_case": _bool("Case-insensitive.", default=False),
         "context": _int("Lines of context around each match.", default=0),
         "limit": _int("Max matching lines.", default=120)},
        ["pattern"]),
    group="fs")
def grep(ctx, pattern: str, path: str = ".", glob: str = "",
         ignore_case: bool = False, context: int = 0,
         limit: int = 120) -> ToolResult:
    p = resolve(ctx, path, must_exist=True)
    try:
        rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as e:
        return ToolResult(error=f"bad regex {pattern!r}: {e}")
    skip = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist",
            "build", ".next", "target"}
    files: list[Path] = []
    if p.is_file():
        files = [p]
    else:
        for root, dirs, names in os.walk(p):
            dirs[:] = [d for d in dirs if d not in skip]
            for n in names:
                if glob and not fnmatch.fnmatch(n, glob):
                    continue
                files.append(Path(root) / n)
    out, count, scanned = [], 0, 0
    for f in files:
        if count >= limit:
            break
        try:
            if f.stat().st_size > 4_000_000 or _is_binary(f):
                continue
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        scanned += 1
        for i, line in enumerate(lines):
            if count >= limit:
                break
            if rx.search(line):
                count += 1
                if context > 0:
                    lo, hi = max(0, i - context), min(len(lines), i + context + 1)
                    for j in range(lo, hi):
                        mark = ":" if j == i else "-"
                        out.append(f"{rel(ctx,f)}{mark}{j+1}{mark}{lines[j][:400]}")
                    out.append("--")
                else:
                    out.append(f"{rel(ctx,f)}:{i+1}:{line[:400]}")
    if not out:
        return ToolResult(content=f"no matches for {pattern!r} in {scanned} files",
                          display=f"grep {pattern}: 0")
    body = "\n".join(out)
    if count >= limit:
        body += f"\n... [stopped at {limit} matches]"
    return ToolResult(content=body, display=f"grep {pattern}: {count} matches",
                      truncated=count >= limit)
