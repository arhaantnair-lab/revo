"""Tools that act on revo's own memory and plan state.

`recall` is what makes unbounded context work in practice: when the live window
is compacted, the full text does not vanish -- it goes to the artifact store and
the model can pull any part of it back on demand.
"""
from __future__ import annotations

from . import REGISTRY, ToolResult, obj, _str, _int, _bool


@REGISTRY.tool(
    "recall",
    "Search everything said earlier in this conversation and in past sessions, "
    "including text that has since been summarised out of the live window. Use "
    "it whenever you half-remember something instead of guessing.",
    obj({"query": _str("What you are looking for, in your own words."),
         "limit": _int("How many passages to return.", default=5),
         "scope": _str("'session' for this conversation, 'all' to include "
                       "earlier ones.", default="all")},
        ["query"]),
    group="memory")
async def recall(ctx, query: str, limit: int = 5, scope: str = "all") -> ToolResult:
    mem = getattr(ctx, "memory", None)
    if mem is None:
        return ToolResult(error="memory is not available in this session")
    hits = await mem.search(query, limit=max(1, min(int(limit or 5), 20)),
                            session_only=(scope == "session"))
    if not hits:
        return ToolResult(content=f"nothing recorded matches {query!r}",
                          display=f"recall {query!r}: 0")
    rows = []
    for h in hits:
        rows.append(f"[{h.kind} {h.when}] (relevance {h.score:.2f})\n{h.text}")
    return ToolResult(content="\n\n---\n\n".join(rows),
                      display=f"recall {query!r}: {len(hits)} passages")


@REGISTRY.tool(
    "read_artifact",
    "Read a stored artifact by id. Tool output too large for the conversation "
    "is spilled to the store and replaced by an id; this reads it back, in "
    "slices if needed.",
    obj({"id": _str("Artifact id, like art_7f3a."),
         "offset": _int("First line.", default=1),
         "limit": _int("Lines to return.", default=400)},
        ["id"]),
    group="memory")
def read_artifact(ctx, id: str, offset: int = 1, limit: int = 400) -> ToolResult:
    store = getattr(ctx, "artifacts", None)
    if store is None:
        return ToolResult(error="artifact store unavailable")
    text = store.read(id)
    if text is None:
        return ToolResult(error=f"no artifact {id!r}")
    lines = text.splitlines()
    offset = max(1, int(offset or 1))
    limit = max(1, min(int(limit or 400), 5000))
    chunk = lines[offset - 1:offset - 1 + limit]
    body = "\n".join(chunk)
    more = len(lines) - (offset - 1 + len(chunk))
    if more > 0:
        body += f"\n... [{more} more lines; offset={offset + len(chunk)}]"
    return ToolResult(content=body, display=f"read {id} ({len(chunk)} lines)")


@REGISTRY.tool(
    "remember",
    "Save a durable fact about the user, the project or a decision, so it is "
    "available in future sessions. Use sparingly, for things that will still "
    "matter tomorrow.",
    obj({"text": _str("The fact, written so it makes sense on its own."),
         "kind": _str("One of: user, project, decision, reference.",
                      default="project")},
        ["text"]),
    group="memory")
async def remember(ctx, text: str, kind: str = "project") -> ToolResult:
    mem = getattr(ctx, "memory", None)
    if mem is None:
        return ToolResult(error="memory is not available in this session")
    if not (text or "").strip():
        return ToolResult(error="nothing to remember")
    rid = await mem.remember(text.strip(), kind=kind)
    return ToolResult(content=f"saved as {rid}", display=f"remembered: {text[:60]}")


@REGISTRY.tool(
    "todo",
    "Track multi-step work. Call it with the full list each time you change "
    "anything. Keep exactly one item in_progress.",
    obj({"items": {"type": "array",
                   "description": "The whole list, in order.",
                   "items": obj({
                       "task": _str("Short description."),
                       "status": _str("pending | in_progress | done | blocked"),
                   }, ["task", "status"])}},
        ["items"]),
    group="memory")
def todo(ctx, items: list) -> ToolResult:
    if not isinstance(items, list):
        return ToolResult(error="items must be a list")
    clean = []
    for it in items:
        if isinstance(it, str):
            clean.append({"task": it, "status": "pending"})
        elif isinstance(it, dict) and it.get("task"):
            st = str(it.get("status", "pending")).lower()
            if st not in ("pending", "in_progress", "done", "blocked"):
                st = "pending"
            clean.append({"task": str(it["task"]), "status": st})
    ctx.todos = clean
    glyph = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]", "blocked": "[!]"}
    body = "\n".join(f"{glyph[i['status']]} {i['task']}" for i in clean)
    n_done = sum(1 for i in clean if i["status"] == "done")
    return ToolResult(content=body or "(empty list)",
                      display=f"todo: {n_done}/{len(clean)} done")


@REGISTRY.tool(
    "task",
    "Hand a self-contained piece of work to a sub-agent and get back only "
    "its conclusion. Use it for searching or surveying -- 'find every place "
    "X is configured', 'summarise what this package does' -- where reading "
    "the files would cost more context than the answer is worth. The "
    "sub-agent's own tool output is discarded, so your window stays clean. "
    "It cannot see this conversation, so put everything it needs in the "
    "instructions. Not worth it for a single file read.",
    obj({"instructions": _str(
            "The complete task. State what to investigate, where to look, "
            "and what the report should contain."),
         "allow_writes": _bool(
            "Let it edit files and run commands. Off by default: a surveying "
            "sub-agent should not be able to change anything.", default=False)},
        ["instructions"]),
    group="agent")
async def task(ctx, instructions: str, allow_writes: bool = False) -> ToolResult:
    spawn = getattr(ctx, "spawn", None)
    if spawn is None:
        return ToolResult(error="sub-agents are not available in this session")
    if not instructions.strip():
        return ToolResult(error="instructions are required")
    text = await spawn(instructions, not allow_writes)
    if text.startswith("ERROR:"):
        return ToolResult(error=text[6:].strip())
    return ToolResult(content=text,
                      display=f"sub-agent reported {len(text)} chars",
                      meta={"read_only": not allow_writes})
