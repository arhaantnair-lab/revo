"""Client engine: inference happens on another machine running `revo serve`.

The important design choice: tools execute on *this* machine, not the host.
The server streams tool-call events down; the client runs them against its own
filesystem and shell and posts results back. So you can sit at a laptop, let a
desktop do the thinking, and still have the agent edit the laptop's files.
"""
from __future__ import annotations

import json
from typing import AsyncIterator, Optional

from .base import ChatChunk, Engine, GenParams


class RemoteEngine(Engine):
    name = "remote"

    def __init__(self, url: str, token: str = "", model: str = "",
                 timeout: float = 600.0, verify: bool = True):
        self.url = url.rstrip("/")
        if not self.url.startswith(("http://", "https://")):
            self.url = "http://" + self.url
        self.token = token
        self.model = model
        self.timeout = timeout
        self.verify = verify
        self._client = None
        self._info: dict = {}

    def _headers(self) -> dict:
        h = {"content-type": "application/json"}
        if self.token:
            h["authorization"] = f"Bearer {self.token}"
        return h

    async def _c(self):
        import httpx
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self.url, timeout=self.timeout,
                headers=self._headers(), verify=self.verify)
        return self._client

    async def start(self) -> None:
        c = await self._c()
        r = await c.get("/revo/info")
        if r.status_code == 401:
            raise RuntimeError(
                f"{self.url} rejected the token. Pair with the host's "
                f"`revo serve` output, or set REVO_TOKEN.")
        r.raise_for_status()
        self._info = r.json()

    async def stop(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    async def health(self) -> bool:
        try:
            c = await self._c()
            r = await c.get("/health")
            return r.status_code == 200
        except Exception:
            return False

    async def info(self) -> dict:
        if not self._info:
            await self.start()
        return self._info

    async def props(self) -> dict:
        return await self.info()

    async def chat(self, messages: list[dict], params: GenParams,
                   tools: Optional[list] = None) -> AsyncIterator[ChatChunk]:
        c = await self._c()
        body = {
            "messages": messages,
            "model": self.model or None,
            "stream": True,
            "temperature": params.temperature,
            "top_p": params.top_p,
            "top_k": params.top_k,
            "min_p": params.min_p,
            "repeat_penalty": params.repeat_penalty,
            "max_tokens": params.max_tokens if params.max_tokens > 0 else None,
            "stop": params.stop or None,
            "tools": tools or None,
            "tool_choice": "auto" if tools else None,
            "cache_prompt": True,
        }
        if params.thinking is not None:
            body["chat_template_kwargs"] = {"enable_thinking": bool(params.thinking)}
        if params.json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "out", "schema": params.json_schema}}
        body = {k: v for k, v in body.items() if v is not None}

        acc: dict[int, dict] = {}
        async with c.stream("POST", "/v1/chat/completions", json=body) as r:
            if r.status_code >= 400:
                detail = (await r.aread()).decode("utf-8", "replace")[:600]
                raise RuntimeError(f"remote {r.status_code}: {detail}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except Exception:
                    continue
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    for tc in d.get("tool_calls") or []:
                        i = tc.get("index", 0)
                        slot = acc.setdefault(i, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["name"] = fn["name"]
                        if fn.get("arguments"):
                            slot["arguments"] += fn["arguments"]
                    txt = d.get("content") or ""
                    rsn = d.get("reasoning_content") or d.get("reasoning") or ""
                    if txt or rsn:
                        yield ChatChunk(text=txt, reasoning=rsn)
                    if ch.get("finish_reason"):
                        yield ChatChunk(done=True, stop_reason=ch["finish_reason"],
                                        tool_calls=[acc[k] for k in sorted(acc)],
                                        usage=ev.get("usage") or {},
                                        timings=ev.get("timings") or {})
                        return
        yield ChatChunk(done=True, stop_reason="stop",
                        tool_calls=[acc[k] for k in sorted(acc)])

    async def tokenize(self, text: str) -> list[int]:
        c = await self._c()
        r = await c.post("/revo/tokenize", json={"content": text})
        r.raise_for_status()
        return r.json().get("tokens") or []

    async def count_tokens(self, text: str) -> int:
        try:
            return len(await self.tokenize(text))
        except Exception:
            return max(1, len(text) // 4)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        c = await self._c()
        r = await c.post("/v1/embeddings", json={"input": texts})
        r.raise_for_status()
        return [d.get("embedding") or [] for d in (r.json().get("data") or [])]

    async def models(self) -> list[dict]:
        c = await self._c()
        r = await c.get("/revo/models")
        r.raise_for_status()
        return r.json().get("models") or []

    async def stats(self) -> dict:
        c = await self._c()
        r = await c.get("/revo/stats")
        r.raise_for_status()
        return r.json()
