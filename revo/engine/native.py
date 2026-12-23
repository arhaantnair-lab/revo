"""revo's pure-numpy reference engine: no compiler, no driver (--engine numpy).

Everything runs in this process on numpy. It is much slower than revo's
compiled engine (revo/engine/core.py), and that gap is not closeable in
Python. What it buys is that it works where nothing can be compiled at all,
and that revo's understanding of the GGUF format is executable rather than
assumed.

Correctness is pinned against the GGUF reference implementation, not
asserted: the tokenizer reproduces its ids exactly on every case tested, the
dequantisers are bit-exact, and greedy generation is byte-identical on 4 of 5
prompts (the fifth agrees for 46 characters before a near-tie in the logits
flips, which float summation order is enough to cause).
"""
from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from ..config import Config
from ..models import Plan
from .base import ChatChunk, Engine, GenParams

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"

# How much RAM the native engine is willing to spend on a float32 KV cache.
NATIVE_KV_BUDGET_GB = 1.5
NATIVE_CTX_FLOOR = 1024


def _capped_ctx(want: int, plan: Plan) -> int:
    """Largest context whose float32 KV cache stays inside the budget."""
    m = plan.model
    layers = max(1, m.attn_layers or m.layers)
    per_token = layers * m.n_head_kv * m.head_dim * 4 * 2     # k and v
    if per_token <= 0:
        return max(NATIVE_CTX_FLOOR, min(want, 8192))
    affordable = int(NATIVE_KV_BUDGET_GB * 1e9 // per_token)
    # Round down to a multiple of 256 so the number reads sensibly.
    affordable = max(NATIVE_CTX_FLOOR, affordable - affordable % 256)
    return max(NATIVE_CTX_FLOOR, min(want, affordable))


class NativeEngine(Engine):
    """In-process numpy inference over a GGUF file."""

    name = "native"

    # Order-of-magnitude decode rate, used only to warn about a token budget
    # that would take minutes. Measured 7.4 tok/s on a 0.6B at Q6_K on an
    # i5-12450H; bigger models are slower, so this is an optimistic bound.
    EXPECTED_TPS = 7.0

    def __init__(self, plan: Plan, model_path: Path, cfg: Config,
                 n_ctx: int = 0):
        self.plan = plan
        self.model_path = Path(model_path)
        self.cfg = cfg
        # The native KV cache is plain float32 and never quantised, so context
        # is far more expensive here than in the compiled engine. On a 0.6B with 28
        # layers, 8 KV heads and head_dim 128 that is 1.8 MB per token per
        # cache, so this model's planned 40,960 context would want 9.4 GB of
        # KV alone -- the planner sized that for a q8_0/q5_1 cache it has no
        # way to know this engine does not implement. Cap it, and say so.
        self.n_ctx = _capped_ctx(int(n_ctx or plan.ctx), plan)
        self.model = None            # revo.native.model.Qwen3
        self._template = None
        self._lock = asyncio.Lock()
        self._load_seconds = 0.0

    # -- lifecycle ---------------------------------------------------------
    async def start(self, timeout: float = 900.0, on_log=None) -> None:
        from ..native.model import Qwen3

        def progress(done: int, total: int) -> None:
            if on_log and (done == total or done % 64 == 0):
                on_log(f"loading tensors {done}/{total}")

        t0 = time.time()
        # Loading dequantises every tensor: seconds of pure CPU work, so it
        # belongs in a thread or it stalls the event loop and every heartbeat
        # with it.
        self.model = await asyncio.to_thread(
            Qwen3, self.model_path, n_ctx=self.n_ctx, on_progress=progress,
            n_threads=self.plan.threads)
        self._load_seconds = time.time() - t0
        self._template = self._build_template()
        if on_log:
            on_log(f"ready in {self._load_seconds:.1f}s, "
                   f"{self.model.resident_bytes / 1e9:.2f} GB weights + "
                   f"{self.model.kv_bytes / 1e9:.2f} GB KV, "
                   f"{self.model.blas_threads or 'default'} BLAS threads")
            if self.n_ctx < self.plan.ctx:
                on_log(f"context held to {self.n_ctx:,} of the planned "
                       f"{self.plan.ctx:,}: this engine's KV cache is "
                       f"float32, so the rest would not fit in RAM")
            # A token budget sized for the compiled engine becomes a very long wait here.
            # Saying so up front is the difference between "slow" and "hung".
            budget = getattr(self.cfg, "max_tokens", 0) or 0
            if budget and self.EXPECTED_TPS:
                secs = budget / self.EXPECTED_TPS
                if secs > 90:
                    on_log(f"note: max_tokens is {budget:,}, which is roughly "
                           f"{secs/60:.0f} min of generation on this engine "
                           f"(~{self.EXPECTED_TPS:.0f} tok/s). "
                           f"`revo config max_tokens 256` keeps turns short.")

    async def stop(self) -> None:
        m, self.model = self.model, None
        if m is not None:
            await asyncio.to_thread(m.close)

    async def health(self) -> bool:
        return self.model is not None

    async def props(self) -> dict:
        if self.model is None:
            return {}
        c = self.model.cfg
        return {
            "engine": "native",
            "arch": c.arch,
            "n_ctx": self.model.n_ctx,
            "n_layer": c.n_layer,
            "n_head": c.n_head,
            "n_head_kv": c.n_head_kv,
            "head_dim": c.head_dim,
            "n_vocab": c.n_vocab,
            "resident_gb": round(self.model.resident_bytes / 1e9, 3),
            "kv_mb": round(self.model.kv_bytes / 1e6, 1),
            "load_seconds": round(self._load_seconds, 2),
            "blas_threads": self.model.blas_threads,
        }

    # -- prompt formatting -------------------------------------------------
    def _build_template(self):
        """Compile the chat template the GGUF itself carries, if any."""
        raw = self.model.file.meta.get("tokenizer.chat_template")
        if not raw:
            return None
        try:
            from jinja2 import Environment
            from jinja2.sandbox import ImmutableSandboxedEnvironment
            env: Any = ImmutableSandboxedEnvironment(
                trim_blocks=True, lstrip_blocks=True)
            env.policies["json.dumps_kwargs"] = {"ensure_ascii": False}
            return env.from_string(raw)
        except Exception:
            return None

    def _render(self, messages: list[dict], params: GenParams,
                tools: Optional[list]) -> str:
        if self._template is not None:
            try:
                return self._template.render(
                    messages=messages, tools=tools, add_generation_prompt=True,
                    enable_thinking=bool(params.thinking))
            except Exception:
                pass            # fall through to the plain ChatML form
        # Qwen's template is ChatML; this is the same shape by hand, used only
        # when the file carries no template or the template fails to render.
        parts = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content") or ""
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        if params.thinking is False:
            parts.append("<think>\n\n</think>\n\n")
        return "".join(parts)

    # -- generation --------------------------------------------------------
    async def chat(self, messages: list[dict], params: GenParams,
                   tools: Optional[list] = None) -> AsyncIterator[ChatChunk]:
        if self.model is None:
            raise RuntimeError("engine not started")
        from ..native.sampling import Sampler

        async with self._lock:          # one KV cache, so one turn at a time
            prompt = self._render(messages, params, tools)
            tok = self.model.tok
            ids = tok.encode(prompt)
            budget = self.model.n_ctx - len(ids) - 1
            if budget <= 0:
                raise RuntimeError(
                    f"prompt is {len(ids)} tokens but the context is "
                    f"{self.model.n_ctx}")
            n_max = max(1, min(params.max_tokens, budget) if params.max_tokens > 0 else budget)

            sampler = Sampler(
                temperature=params.temperature, top_p=params.top_p,
                top_k=params.top_k, min_p=params.min_p,
                repeat_penalty=params.repeat_penalty,
                presence_penalty=params.presence_penalty, seed=params.seed)
            stops = tok.stop_ids()

            queue: asyncio.Queue = asyncio.Queue()
            loop = asyncio.get_running_loop()

            def work() -> None:
                try:
                    self.model.reset()
                    t0 = time.time()
                    logits = self.model.forward(ids)
                    t_prefill = time.time() - t0
                    loop.call_soon_threadsafe(
                        queue.put_nowait, ("prefill", t_prefill))

                    produced: list[int] = []
                    t0 = time.time()
                    for _ in range(n_max):
                        nxt = sampler(logits[0], recent=produced)
                        if nxt in stops:
                            break
                        produced.append(nxt)
                        piece = tok.decode_one(nxt)
                        loop.call_soon_threadsafe(
                            queue.put_nowait, ("token", piece))
                        logits = self.model.forward([nxt])
                    reason = "length" if len(produced) >= n_max else "stop"
                    loop.call_soon_threadsafe(queue.put_nowait, (
                        "done", {"n": len(produced),
                                 "seconds": time.time() - t0,
                                 "prompt_n": len(ids),
                                 "stop_reason": reason}))
                except Exception as e:                  # surface, never hang
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", e))

            task = asyncio.create_task(asyncio.to_thread(work))
            thinking = False
            buf = ""
            prefill_s = 0.0
            try:
                while True:
                    kind, payload = await queue.get()
                    if kind == "prefill":
                        prefill_s = float(payload)
                        continue
                    if kind == "error":
                        raise payload
                    if kind == "done":
                        d = dict(payload)
                        secs = max(d["seconds"], 1e-9)
                        # Flush what was held back. The loop below keeps up to
                        # len("</think>") characters in hand in case a tag is
                        # split across tokens, so a short answer can sit
                        # entirely inside that margin -- "Paris." never got
                        # emitted at all until this was added.
                        if buf:
                            yield (ChatChunk(reasoning=buf) if thinking
                                   else ChatChunk(text=buf))
                            buf = ""
                        yield ChatChunk(
                            done=True, stop_reason=d["stop_reason"],
                            usage={"prompt_tokens": d["prompt_n"],
                                   "completion_tokens": d["n"],
                                   "total_tokens": d["prompt_n"] + d["n"]},
                            timings={
                                "predicted_per_second": d["n"] / secs,
                                "predicted_n": d["n"],
                                "prompt_n": d["prompt_n"],
                                "prompt_per_second": (
                                    d["prompt_n"] / prefill_s
                                    if prefill_s > 0 else 0.0),
                            })
                        return

                    # a token's text: split reasoning from the answer
                    buf += payload
                    while buf:
                        if not thinking:
                            i = buf.find(_THINK_OPEN)
                            if i < 0:
                                # hold back a possible partial tag
                                safe = max(0, len(buf) - len(_THINK_OPEN))
                                if safe:
                                    yield ChatChunk(text=buf[:safe])
                                    buf = buf[safe:]
                                break
                            if i:
                                yield ChatChunk(text=buf[:i])
                            buf = buf[i + len(_THINK_OPEN):]
                            thinking = True
                        else:
                            j = buf.find(_THINK_CLOSE)
                            if j < 0:
                                safe = max(0, len(buf) - len(_THINK_CLOSE))
                                if safe:
                                    yield ChatChunk(reasoning=buf[:safe])
                                    buf = buf[safe:]
                                break
                            if j:
                                yield ChatChunk(reasoning=buf[:j])
                            buf = buf[j + len(_THINK_CLOSE):]
                            thinking = False
            finally:
                if not task.done():
                    task.cancel()

    # -- odds and ends -----------------------------------------------------
    async def tokenize(self, text: str) -> list[int]:
        if self.model is None:
            raise RuntimeError("engine not started")
        return await asyncio.to_thread(self.model.tok.encode, text)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError(
            "the numpy engine does not produce embeddings; "
            "revo's compiled engine (--engine revo) does")
