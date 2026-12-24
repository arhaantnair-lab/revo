"""`revo serve` -- host models on one machine, drive them from another.

Division of labour, deliberately: this process owns *inference only*. It never
touches the client's filesystem and never runs the client's commands. Tool
calls travel back to the CLI as plain OpenAI `tool_calls`, the CLI executes
them against its own disk under its own approval policy, and posts the results
back as `tool` messages. So the heavy machine thinks and the laptop acts.

Also speaks the OpenAI API, so any other client works against it unchanged,
and the Messages API (/v1/messages), which is what Claude Code talks: see
`revo claude`.
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import socket
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import hub, models as M
from .config import Config, ensure_dirs
from .engine.base import GenParams
from .engine.core import CoreEngine
from .hw import HW, detect
from . import messages_api as MA

# These must be imported at module scope, not inside create_app(). This file
# uses `from __future__ import annotations`, so every annotation is a string
# that FastAPI resolves later against the *module* globals. With the import
# hidden in a function, `request: Request` could not be resolved and FastAPI
# silently reinterpreted it as a query parameter -- every authenticated
# endpoint answered 422 instead of 401.
try:
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.responses import JSONResponse, StreamingResponse
    HAVE_FASTAPI = True
except ImportError:                       # revo still runs without serve deps
    HAVE_FASTAPI = False

    class Request:                        # placeholder so annotations resolve
        pass

IDLE_UNLOAD_SECONDS = 900
# a system prompt and tools this long are worth keeping on disk
MA_WARM_CHARS = 8000


@dataclass
class Loaded:
    alias: str
    engine: CoreEngine
    plan: M.Plan
    last_used: float = field(default_factory=time.time)
    embedding: bool = False

    def touch(self) -> None:
        self.last_used = time.time()


class ModelManager:
    """Loads models on demand, evicts to stay inside the memory budget."""

    def __init__(self, cfg: Config, hw: Optional[HW] = None):
        self.cfg = cfg
        self.hw = hw or detect()
        self.loaded: dict[str, Loaded] = {}
        self._lock = asyncio.Lock()

    def resident_gb(self) -> float:
        return sum(l.plan.total_gb for l in self.loaded.values())

    async def _evict_for(self, need_gb: float, keep: str = "") -> list[str]:
        budget = self.hw.budget_mb() / 1024
        if self.hw.compute_gpus and not self.hw.compute_gpus[0].shared_memory:
            budget += self.hw.vram_mb / 1024 * 0.93
        freed = []
        while self.resident_gb() + need_gb > budget and self.loaded:
            victims = [l for a, l in self.loaded.items() if a != keep]
            if not victims:
                break
            victim = min(victims, key=lambda l: l.last_used)
            await self.unload(victim.alias)
            freed.append(victim.alias)
        return freed

    async def get(self, alias: str = "", prefer: str = "balanced",
                  embedding: bool = False) -> Loaded:
        async with self._lock:
            spec_alias = alias or self.cfg.model
            if spec_alias:
                spec = M.resolve(spec_alias)
            else:
                plan0 = M.plan(self.hw, prefer=prefer)
                spec = plan0.model
            key = spec.alias + (":embed" if embedding else "")
            if key in self.loaded:
                self.loaded[key].touch()
                return self.loaded[key]

            plan = M.plan(self.hw, model=spec.alias, quant=self.cfg.quant,
                          ctx=self.cfg.ctx, prefer=prefer)
            path = hub.find_local_spec(spec, plan.quant) or hub.find_local_spec(spec)
            if path is None:
                raise FileNotFoundError(
                    f"{spec.alias} is not downloaded on the host. "
                    f"Run `revo pull {spec.alias}` there.")
            from .native import fast
            ok, why = await asyncio.to_thread(fast.can_run, path)
            if not ok:
                raise RuntimeError(
                    f"revo's engine cannot run {spec.alias} @ {plan.quant}: {why}")
            await self._evict_for(plan.total_gb, keep=key)

            # Same thread choice as the CLI: the performance cores on Apple
            # Silicon, every physical core elsewhere, unless configured.
            hw = self.hw
            auto = (hw.perf_cores if (hw.os == "Darwin" and hw.perf_cores)
                    else hw.physical_cores) or 0
            eng = CoreEngine(plan, path, self.cfg, n_ctx=plan.ctx,
                             threads=int(getattr(self.cfg, "core_threads", 0)
                                         or auto))
            await eng.start()
            l = Loaded(spec.alias, eng, plan, embedding=embedding)
            self.loaded[key] = l
            return l

    async def unload(self, alias: str) -> bool:
        for key in list(self.loaded):
            if key == alias or key.split(":")[0] == alias:
                l = self.loaded.pop(key)
                await l.engine.stop()
                return True
        return False

    async def unload_all(self) -> None:
        for key in list(self.loaded):
            l = self.loaded.pop(key)
            await l.engine.stop()

    async def reap_idle(self) -> None:
        while True:
            await asyncio.sleep(60)
            now = time.time()
            for key, l in list(self.loaded.items()):
                if now - l.last_used > IDLE_UNLOAD_SECONDS and len(self.loaded) > 1:
                    await self.unload(key)


def create_app(cfg: Config, hw: Optional[HW] = None):
    if not HAVE_FASTAPI:
        raise RuntimeError(
            "serving needs fastapi and uvicorn: pip install 'revo[serve]'")

    hw = hw or detect()
    mgr = ModelManager(cfg, hw)
    app = FastAPI(title="revo", version="0.1.0", docs_url=None, redoc_url=None)
    app.state.mgr = mgr
    app.state.cfg = cfg
    app.state.hw = hw
    app.state.started = time.time()
    app.state.requests = 0
    app.state.tokens_out = 0

    def auth(request: Request) -> None:
        """Token auth, skipped only when bound to loopback with no token set."""
        if not cfg.token:
            if cfg.host in ("127.0.0.1", "localhost", "::1"):
                return
            raise HTTPException(500, "refusing to serve a non-loopback address "
                                     "without a token; set one in config")
        got = request.headers.get("authorization", "")
        if got.lower().startswith("bearer "):
            got = got[7:]
        got = (got or request.headers.get("x-revo-token", "")
               or request.headers.get("x-api-key", ""))
        if not secrets.compare_digest(got.strip(), cfg.token):
            raise HTTPException(401, "bad or missing token")

    @app.on_event("startup")
    async def _startup():
        app.state.reaper = asyncio.create_task(mgr.reap_idle())

    @app.on_event("shutdown")
    async def _shutdown():
        task = getattr(app.state, "reaper", None)
        if task:
            task.cancel()
        await mgr.unload_all()

    # ---- health / info --------------------------------------------
    @app.get("/health")
    async def health():
        return {"status": "ok", "loaded": sorted(mgr.loaded)}

    @app.get("/revo/info")
    async def info(request: Request, _=Depends(auth)):
        return {
            "name": "revo",
            "version": "0.1.0",
            "host": socket.gethostname(),
            "hardware": hw.to_dict(),
            "loaded": [{"alias": l.alias, "quant": l.plan.quant,
                        "ctx": int(getattr(l.engine, "n_ctx", 0) or l.plan.ctx),
                        "engine": "revo",
                        "predicted_tps": round(l.plan.predicted_tps, 1)}
                       for l in mgr.loaded.values()],
            "default_model": cfg.model or "auto",
            "uptime": round(time.time() - app.state.started, 1),
            "tools_run_on": "client",
        }

    @app.get("/revo/models")
    async def list_models(_=Depends(auth)):
        out = []
        for alias, spec in sorted(M.REGISTRY.items()):
            local = hub.find_local_spec(spec)
            out.append({
                "alias": alias, "params_b": spec.params_b,
                "active_b": spec.active_b, "moe": spec.is_moe,
                "kind": spec.kind, "capability": spec.capability,
                "max_ctx": spec.max_ctx, "vision": spec.vision,
                "downloaded": bool(local),
                "loaded": alias in {l.alias for l in mgr.loaded.values()},
            })
        return {"models": out}

    @app.get("/revo/stats")
    async def stats(_=Depends(auth)):
        return {
            "requests": app.state.requests,
            "tokens_out": app.state.tokens_out,
            "uptime": round(time.time() - app.state.started, 1),
            "resident_gb": round(mgr.resident_gb(), 2),
            "budget_gb": round(hw.budget_mb() / 1024, 2),
            "loaded": [{"alias": l.alias, "idle_s": round(time.time() - l.last_used)}
                       for l in mgr.loaded.values()],
        }

    @app.post("/revo/tokenize")
    async def tokenize(body: dict, _=Depends(auth)):
        l = await mgr.get(body.get("model") or "")
        toks = await l.engine.tokenize(body.get("content") or "")
        return {"tokens": toks, "count": len(toks)}

    @app.post("/revo/unload")
    async def unload(body: dict, _=Depends(auth)):
        alias = body.get("model") or ""
        if not alias:
            await mgr.unload_all()
            return {"unloaded": "all"}
        return {"unloaded": await mgr.unload(alias)}

    @app.get("/v1/models")
    async def oai_models(_=Depends(auth)):
        return {"object": "list", "data": [
            {"id": a, "object": "model", "owned_by": "revo",
             "created": int(app.state.started)}
            for a in sorted(M.REGISTRY)]}

    # ---- chat ------------------------------------------------------
    @app.post("/v1/chat/completions")
    async def chat(request: Request, _=Depends(auth)):
        body = await request.json()
        app.state.requests += 1
        messages = body.get("messages") or []
        if not messages:
            raise HTTPException(400, "messages is required")
        want = body.get("model") or ""
        if want in ("auto", "default", None):
            want = ""
        prefer = body.get("prefer") or "balanced"
        try:
            l = await mgr.get(want, prefer=prefer)
        except FileNotFoundError as e:
            raise HTTPException(404, str(e))
        except Exception as e:
            raise HTTPException(500, f"could not load model: {e}")
        l.touch()

        params = GenParams(
            temperature=float(body.get("temperature", cfg.temperature)),
            top_p=float(body.get("top_p", cfg.top_p)),
            top_k=int(body.get("top_k", cfg.top_k)),
            min_p=float(body.get("min_p", cfg.min_p)),
            repeat_penalty=float(body.get("repeat_penalty", cfg.repeat_penalty)),
            max_tokens=int(body.get("max_tokens") or body.get("max_completion_tokens")
                           or cfg.max_tokens),
            stop=body.get("stop") or [],
            seed=int(body.get("seed", -1)),
        )
        ck = body.get("chat_template_kwargs") or {}
        if "enable_thinking" in ck:
            params.thinking = bool(ck["enable_thinking"])
        rf = body.get("response_format") or {}
        if rf.get("type") == "json_schema":
            params.json_schema = (rf.get("json_schema") or {}).get("schema")

        tools = body.get("tools")
        stream = bool(body.get("stream", True))
        rid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
        created = int(time.time())

        async def gen():
            nonlocal rid
            try:
                async for ch in l.engine.chat(messages, params, tools=tools):
                    if ch.done:
                        delta: dict = {}
                        if ch.tool_calls:
                            delta["tool_calls"] = [
                                {"index": i, "id": tc.get("id") or f"call_{i}",
                                 "type": "function",
                                 "function": {"name": tc.get("name", ""),
                                              "arguments": tc.get("arguments", "")}}
                                for i, tc in enumerate(ch.tool_calls)]
                        ev = {"id": rid, "object": "chat.completion.chunk",
                              "created": created, "model": l.alias,
                              "choices": [{"index": 0, "delta": delta,
                                           "finish_reason": ch.stop_reason or "stop"}]}
                        if ch.usage:
                            ev["usage"] = ch.usage
                            app.state.tokens_out += int(
                                ch.usage.get("completion_tokens") or 0)
                        if ch.timings:
                            ev["timings"] = ch.timings
                        yield f"data: {json.dumps(ev)}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    delta = {}
                    if ch.text:
                        delta["content"] = ch.text
                    if ch.reasoning:
                        delta["reasoning_content"] = ch.reasoning
                    if not delta:
                        continue
                    ev = {"id": rid, "object": "chat.completion.chunk",
                          "created": created, "model": l.alias,
                          "choices": [{"index": 0, "delta": delta,
                                       "finish_reason": None}]}
                    yield f"data: {json.dumps(ev)}\n\n"
            except Exception as e:
                ev = {"error": {"message": f"{type(e).__name__}: {e}",
                                "type": "engine_error"}}
                yield f"data: {json.dumps(ev)}\n\n"
                yield "data: [DONE]\n\n"

        if stream:
            return StreamingResponse(gen(), media_type="text/event-stream",
                                     headers={"cache-control": "no-cache",
                                              "x-revo-model": l.alias})

        # non-streaming: collect
        text, reasoning, calls, usage, timings = [], [], [], {}, {}
        async for ch in l.engine.chat(messages, params, tools=tools):
            if ch.text:
                text.append(ch.text)
            if ch.reasoning:
                reasoning.append(ch.reasoning)
            if ch.done:
                calls = ch.tool_calls or []
                usage = ch.usage or {}
                timings = ch.timings or {}
                break
        msg: dict = {"role": "assistant", "content": "".join(text)}
        if reasoning:
            msg["reasoning_content"] = "".join(reasoning)
        if calls:
            msg["tool_calls"] = [
                {"id": tc.get("id") or f"call_{i}", "type": "function",
                 "function": {"name": tc.get("name", ""),
                              "arguments": tc.get("arguments", "")}}
                for i, tc in enumerate(calls)]
        app.state.tokens_out += int(usage.get("completion_tokens") or 0)
        return {"id": rid, "object": "chat.completion", "created": created,
                "model": l.alias, "usage": usage, "timings": timings,
                "choices": [{"index": 0, "message": msg,
                             "finish_reason": "tool_calls" if calls else "stop"}]}

    # ---- the Messages API: Claude Code and clients like it ----------
    def _local_name(want: str) -> str:
        """The revo model a request means. A client written for another
        service asks for that service's model names; those, and anything
        else revo does not know, mean the model this host serves."""
        want = (want or "").strip()
        if not want or want in ("auto", "default") or want.lower().startswith("claude"):
            return ""
        try:
            return M.resolve(want).alias
        except Exception:
            return ""

    async def _for_messages(body: dict):
        want = _local_name(body.get("model") or "")
        l = await mgr.get(want)
        l.touch()
        return l, bool(want)

    def _messages_error(e: Exception):
        if isinstance(e, FileNotFoundError):
            return JSONResponse(MA.error_body(str(e), "not_found_error"), 404)
        return JSONResponse(MA.error_body(f"could not load model: {e}"), 500)

    @app.post("/v1/messages")
    async def messages(request: Request, _=Depends(auth)):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(MA.error_body(
                "the request body is not JSON", "invalid_request_error"), 400)
        app.state.requests += 1
        if not body.get("messages"):
            return JSONResponse(MA.error_body(
                "messages is required", "invalid_request_error"), 400)
        try:
            l, named = await _for_messages(body)
        except Exception as e:
            return _messages_error(e)

        # The sampling a client sends is tuned for the model it thinks it is
        # talking to. It is used only when the client named a revo model.
        def pick(key: str, default):
            v = body.get(key) if named else None
            return default if v is None else v
        params = GenParams(
            temperature=float(pick("temperature", cfg.temperature)),
            top_p=float(pick("top_p", cfg.top_p)),
            top_k=int(pick("top_k", cfg.top_k)),
            min_p=cfg.min_p, repeat_penalty=cfg.repeat_penalty,
            max_tokens=int(body.get("max_tokens") or cfg.max_tokens or 0),
            stop=[s for s in (body.get("stop_sequences") or [])
                  if isinstance(s, str)],
        )
        params.thinking = MA.wants_thinking(body)
        msgs = MA.convert_messages(body)
        tools = MA.convert_tools(body.get("tools"), body.get("tool_choice"))
        system = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""

        # A prompt the model has no room for is refused before anything is
        # streamed, in the words Claude Code knows: it then shortens the
        # conversation and asks again.
        n_ctx = int(getattr(l.engine, "n_ctx", 0) or 0)
        render = getattr(l.engine, "_render", None)
        if n_ctx and render is not None:
            try:
                text = render(msgs, params, tools or None)
                if len(text) >= n_ctx:        # a token is at least a character
                    n = len(await l.engine.tokenize(text))
                    if n + 1 >= n_ctx:
                        return JSONResponse(MA.error_body(
                            f"Prompt is too long: {n} tokens > {n_ctx - 1} "
                            "maximum", "invalid_request_error"), 400)
            except Exception:
                pass

        async def chunks():
            # A long system prompt with its tools is the same every turn, so
            # the state after it is kept on disk: when another request has
            # pushed it out of memory it is loaded back, not read again.
            warm = getattr(l.engine, "warm_prefix", None)
            if warm is not None and (len(system) + sum(
                    len(json.dumps(t)) for t in tools)) >= MA_WARM_CHARS:
                try:
                    await warm(system, tools or None)
                except Exception:
                    pass
            async for ch in l.engine.chat(msgs, params, tools=tools or None):
                yield ch

        def count(usage: dict) -> None:
            app.state.tokens_out += int(usage.get("output_tokens") or 0)

        if body.get("stream"):
            return StreamingResponse(
                MA.stream_events(chunks(), l.alias, on_usage=count),
                media_type="text/event-stream",
                headers={"cache-control": "no-cache", "x-revo-model": l.alias})
        try:
            return await MA.collect(chunks(), l.alias, on_usage=count)
        except Exception as e:
            return JSONResponse(MA.error_body(f"{type(e).__name__}: {e}"), 500)

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request, _=Depends(auth)):
        try:
            body = await request.json()
            l, _named = await _for_messages(body)
        except Exception as e:
            return _messages_error(e)
        msgs = MA.convert_messages(body)
        tools = MA.convert_tools(body.get("tools"), body.get("tool_choice"))
        render = getattr(l.engine, "_render", None)
        if render is not None:
            text = render(msgs, GenParams(), tools or None)
        else:
            text = json.dumps([msgs, tools])
        return {"input_tokens": len(await l.engine.tokenize(text))}

    @app.post("/v1/embeddings")
    async def embeddings(body: dict, _=Depends(auth)):
        texts = body.get("input")
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            raise HTTPException(400, "input is required")
        l = await mgr.get(body.get("model") or cfg.embed_model, embedding=True)
        vecs = await l.engine.embed(texts)
        return {"object": "list", "model": l.alias,
                "data": [{"object": "embedding", "index": i, "embedding": v}
                         for i, v in enumerate(vecs)]}

    return app


def lan_addresses(port: int) -> list[str]:
    """Addresses a client on the same network could use."""
    out = []
    try:
        hostname = socket.gethostname()
        for fam, _, _, _, sa in socket.getaddrinfo(hostname, None):
            ip = sa[0]
            if fam == socket.AF_INET and not ip.startswith("127."):
                out.append(f"http://{ip}:{port}")
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if f"http://{ip}:{port}" not in out:
            out.insert(0, f"http://{ip}:{port}")
    except Exception:
        pass
    return out or [f"http://127.0.0.1:{port}"]


def serve(cfg: Config, host: str = "", port: int = 0, reload: bool = False) -> None:
    import uvicorn
    ensure_dirs()
    cfg.host = host or cfg.host
    cfg.port = port or cfg.port
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="warning",
                access_log=False)
