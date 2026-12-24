"""The Messages API shape, so Claude Code and other clients written for it can
use a revo model as their backend.

Only translation lives here: a request in that shape becomes the messages and
tools the engine already takes, and the engine's stream becomes the events
such a client expects. Nothing in this file touches a model, so all of it can
be tested without one.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, AsyncIterator, Optional

# Claude Code puts a line like this first in the system prompt and changes it
# on every request. Left in, no two prompts would start alike and the engine
# would read the whole system prompt again each turn.
_VOLATILE = ("x-anthropic-billing-header",)

STOP_REASONS = {"stop": "end_turn", "tool_calls": "tool_use",
                "length": "max_tokens", "cancelled": "end_turn"}


def _block_text(block: Any) -> str:
    """The text a content block amounts to for a model that reads only text."""
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return ""
    kind = block.get("type")
    if kind == "text":
        return block.get("text") or ""
    if kind == "image":
        return "[image]"
    if kind == "document":
        src = block.get("source") or {}
        if src.get("type") == "text":
            return src.get("data") or ""
        return "[document]"
    return ""


def flatten(content: Any) -> str:
    """A string, or a list of blocks, as one string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(t for t in (_block_text(b) for b in content) if t)
    return str(content)


def system_text(system: Any) -> str:
    if not system:
        return ""
    if isinstance(system, str):
        return system
    parts = []
    for b in system:
        t = _block_text(b)
        if t and not t.lstrip().startswith(_VOLATILE):
            parts.append(t)
    return "\n\n".join(parts)


def convert_tools(tools: Optional[list], tool_choice: Any = None) -> list:
    """Tool definitions in the form the engine's templates take. A tool the
    other side runs itself (it has a type and no schema) is left out."""
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "none":
        return []
    out = []
    for t in tools or []:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        schema = t.get("input_schema")
        if not isinstance(schema, dict):
            continue
        out.append({"type": "function", "function": {
            "name": t["name"], "description": t.get("description") or "",
            "parameters": schema}})
    return out


def convert_messages(body: dict) -> list[dict]:
    """The request's system prompt and turns as the engine's message list."""
    out: list[dict] = []
    system = system_text(body.get("system"))
    if system:
        out.append({"role": "system", "content": system})
    for m in body.get("messages") or []:
        role = m.get("role") or "user"
        if role not in ("user", "assistant"):
            # a note from the client part-way through (role "system"): most
            # chat formats allow a system turn only at the start
            role = "user"
        content = m.get("content")
        if isinstance(content, str) or content is None:
            out.append({"role": role, "content": content or ""})
            continue
        if role == "assistant":
            text, calls, thought = [], [], []
            for b in content:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "thinking":
                    thought.append(b.get("thinking") or "")
                    continue
                if b.get("type") == "tool_use":
                    calls.append({"id": b.get("id") or "", "type": "function",
                                  "function": {
                                      "name": b.get("name") or "",
                                      "arguments": json.dumps(
                                          b.get("input") or {},
                                          ensure_ascii=False)}})
                elif b.get("type") == "text":
                    text.append(b.get("text") or "")
            msg: dict = {"role": "assistant", "content": "".join(text)}
            if any(thought):
                # handed back as it was written: the model's chat format
                # decides how much of it the model sees again, and a prompt
                # that matches what the model wrote is not read twice
                msg["reasoning_content"] = "".join(thought)
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        # a user turn: tool results and text, kept in the order they came
        pending: list[str] = []

        def flush() -> None:
            if pending:
                out.append({"role": role, "content": "\n".join(pending)})
                pending.clear()
        for b in content:
            if isinstance(b, dict) and b.get("type") == "tool_result":
                flush()
                text = flatten(b.get("content"))
                if b.get("is_error") and not text.lstrip().lower().startswith("error"):
                    text = "Error: " + text
                out.append({"role": "tool",
                            "tool_call_id": b.get("tool_use_id") or "",
                            "content": text})
            else:
                t = _block_text(b)
                if t:
                    pending.append(t)
        flush()
    # Some chat formats refuse two turns in a row from the same side, and a
    # client's notes arrive as extra turns next to the person's own.
    merged: list[dict] = []
    for m in out:
        prev = merged[-1] if merged else None
        if (prev is not None and m["role"] == "user" and prev["role"] == "user"):
            prev["content"] = (prev["content"] + "\n\n" + m["content"]
                               if prev["content"] and m["content"]
                               else prev["content"] or m["content"])
        else:
            merged.append(m)
    return merged


def wants_thinking(body: dict) -> Optional[bool]:
    """True or False when the request says, None to leave it to the model."""
    th = body.get("thinking")
    if not isinstance(th, dict):
        return None
    return th.get("type") in ("enabled", "adaptive")


def usage_of(usage: dict, timings: dict) -> dict:
    total = int(usage.get("prompt_tokens") or 0)
    cached = min(total, int(timings.get("cache_n") or 0))
    return {"input_tokens": total - cached,
            "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": 0,
            "output_tokens": int(usage.get("completion_tokens") or 0)}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def _call_input(call: dict) -> str:
    """A call's arguments as the text of one JSON object."""
    a = call.get("arguments")
    if isinstance(a, str):
        try:
            if isinstance(json.loads(a), dict):
                return a
        except Exception:
            pass
        return json.dumps({"input": a}, ensure_ascii=False)
    return json.dumps(a if isinstance(a, dict) else {}, ensure_ascii=False)


def error_body(message: str, kind: str = "api_error") -> dict:
    return {"type": "error", "error": {"type": kind, "message": message}}


def error_kind(status: int) -> str:
    return {400: "invalid_request_error", 401: "authentication_error",
            403: "permission_error", 404: "not_found_error",
            413: "request_too_large", 429: "rate_limit_error",
            529: "overloaded_error"}.get(status, "api_error")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def with_keepalive(chunks: AsyncIterator, every: float = 10.0):
    """Pass `chunks` through, giving None whenever `every` seconds go by with
    nothing: a long prompt is read in silence, and a silent connection is one
    a client or a proxy gives up on."""
    it = chunks.__aiter__()
    nxt: Optional[asyncio.Future] = None
    try:
        while True:
            if nxt is None:
                nxt = asyncio.ensure_future(it.__anext__())
            done, _ = await asyncio.wait({nxt}, timeout=every)
            if not done:
                yield None
                continue
            fut, nxt = nxt, None
            try:
                item = fut.result()
            except StopAsyncIteration:
                return
            yield item
    finally:
        if nxt is not None and not nxt.done():
            nxt.cancel()
            try:
                await nxt
            except BaseException:
                pass
        close = getattr(it, "aclose", None)
        if close is not None:
            try:
                await close()
            except BaseException:
                pass


async def stream_events(chunks: AsyncIterator, model: str,
                        on_usage=None) -> AsyncIterator[str]:
    """The engine's chunks as the server-sent events of a streamed message."""
    yield _sse("message_start", {"type": "message_start", "message": {
        "id": new_id("msg"), "type": "message", "role": "assistant",
        "model": model, "content": [], "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0}}})
    index = -1
    open_kind = ""
    held = ""              # blank text before the reply has really begun

    def start(kind: str) -> str:
        nonlocal index, open_kind
        index += 1
        open_kind = kind
        block = ({"type": "thinking", "thinking": "", "signature": ""}
                 if kind == "thinking" else {"type": "text", "text": ""})
        return _sse("content_block_start", {
            "type": "content_block_start", "index": index,
            "content_block": block})

    def stop() -> str:
        nonlocal open_kind
        out = ""
        if open_kind == "thinking":
            out += _sse("content_block_delta", {
                "type": "content_block_delta", "index": index,
                "delta": {"type": "signature_delta", "signature": ""}})
        open_kind = ""
        return out + _sse("content_block_stop", {
            "type": "content_block_stop", "index": index})

    try:
        async for ch in with_keepalive(chunks):
            if ch is None or (ch.progress and not ch.done):
                yield _sse("ping", {"type": "ping"})
                continue
            if ch.reasoning:
                if open_kind != "thinking":
                    if open_kind:
                        yield stop()
                    yield start("thinking")
                yield _sse("content_block_delta", {
                    "type": "content_block_delta", "index": index,
                    "delta": {"type": "thinking_delta",
                              "thinking": ch.reasoning}})
            if ch.text:
                text = ch.text
                if open_kind != "text":
                    text = held + text
                    if not text.strip():
                        held = text
                        text = ""
                    else:
                        held = ""
                        text = text.lstrip("\n")
                        if open_kind:
                            yield stop()
                        yield start("text")
                if text:
                    yield _sse("content_block_delta", {
                        "type": "content_block_delta", "index": index,
                        "delta": {"type": "text_delta", "text": text}})
            if ch.done:
                if open_kind:
                    yield stop()
                for call in ch.tool_calls or []:
                    index += 1
                    yield _sse("content_block_start", {
                        "type": "content_block_start", "index": index,
                        "content_block": {"type": "tool_use",
                                          "id": new_id("toolu"),
                                          "name": call.get("name") or "",
                                          "input": {}}})
                    yield _sse("content_block_delta", {
                        "type": "content_block_delta", "index": index,
                        "delta": {"type": "input_json_delta",
                                  "partial_json": _call_input(call)}})
                    yield _sse("content_block_stop", {
                        "type": "content_block_stop", "index": index})
                usage = usage_of(ch.usage or {}, ch.timings or {})
                if on_usage:
                    on_usage(usage)
                reason = ("tool_use" if ch.tool_calls else
                          STOP_REASONS.get(ch.stop_reason or "stop", "end_turn"))
                yield _sse("message_delta", {
                    "type": "message_delta",
                    "delta": {"stop_reason": reason, "stop_sequence": None},
                    "usage": usage})
                yield _sse("message_stop", {"type": "message_stop"})
                return
    except asyncio.CancelledError:
        raise
    except Exception as e:
        if open_kind:
            yield stop()
        yield _sse("error", error_body(f"{type(e).__name__}: {e}"))


async def collect(chunks: AsyncIterator, model: str, on_usage=None) -> dict:
    """The whole reply as one message, for a request that did not ask to
    stream."""
    text, thinking = [], []
    calls: list = []
    usage: dict = {}
    reason = "end_turn"
    async for ch in chunks:
        if ch.reasoning:
            thinking.append(ch.reasoning)
        if ch.text:
            text.append(ch.text)
        if ch.done:
            calls = ch.tool_calls or []
            usage = usage_of(ch.usage or {}, ch.timings or {})
            reason = ("tool_use" if calls else
                      STOP_REASONS.get(ch.stop_reason or "stop", "end_turn"))
            break
    if on_usage:
        on_usage(usage)
    content: list = []
    if thinking:
        content.append({"type": "thinking", "thinking": "".join(thinking),
                        "signature": ""})
    body = "".join(text).strip("\n")
    if body.strip():
        content.append({"type": "text", "text": body})
    for call in calls:
        content.append({"type": "tool_use", "id": new_id("toolu"),
                        "name": call.get("name") or "",
                        "input": json.loads(_call_input(call))})
    return {"id": new_id("msg"), "type": "message", "role": "assistant",
            "model": model, "content": content, "stop_reason": reason,
            "stop_sequence": None,
            "usage": usage or usage_of({}, {})}
