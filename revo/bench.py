"""Measure.

The planner predicts throughput from first principles, which is good enough to
choose a model but not good enough to trust. `revo bench` measures the real
numbers on the running engine.
"""
from __future__ import annotations

import time


async def live_bench(engine, prompt: str = "", gen_tokens: int = 128,
                     warmup: bool = True) -> dict:
    """Measure what the user actually experiences, through the engine's
    own chat path."""
    from .engine.base import GenParams
    prompt = prompt or ("Write a short technical explanation of how a "
                        "mixture-of-experts transformer routes tokens.")
    if warmup:
        async for ch in engine.chat([{"role": "user", "content": "hi"}],
                                    GenParams(max_tokens=4, temperature=0)):
            if ch.done:
                break

    t0 = time.perf_counter()
    first = 0.0
    n = 0
    timings = {}
    # temperature 0: a benchmark has to be repeatable.
    async for ch in engine.chat([{"role": "user", "content": prompt}],
                                GenParams(max_tokens=gen_tokens,
                                          temperature=0.0, thinking=False)):
        if ch.text and not first:
            first = time.perf_counter() - t0
        if ch.text:
            n += 1
        if ch.done:
            timings = ch.timings or {}
            break
    total = time.perf_counter() - t0
    out = {"ttft_s": round(first, 3), "total_s": round(total, 3),
           "chunks": n,
           "decode_tps": round(timings.get("predicted_per_second") or 0, 2),
           "prefill_tps": round(timings.get("prompt_per_second") or 0, 2),
           "tokens_out": int(timings.get("predicted_n") or 0)}
    if not out["decode_tps"] and total > first > 0:
        # chunks are not tokens, so this is only a last resort
        out["decode_tps"] = round(n / max(0.001, total - first), 2)

    return out
