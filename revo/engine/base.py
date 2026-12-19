"""Engine interface shared by revo's own engines and the remote client."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional


@dataclass
class GenParams:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    repeat_penalty: float = 1.05
    presence_penalty: float = 0.0
    max_tokens: int = 4096
    stop: list[str] = field(default_factory=list)
    seed: int = -1
    thinking: Optional[bool] = None     # None = model default
    grammar: str = ""
    json_schema: Optional[dict] = None

    def merge(self, **kw) -> "GenParams":
        out = GenParams(**self.__dict__)
        for k, v in kw.items():
            if v is not None and hasattr(out, k):
                setattr(out, k, v)
        return out


@dataclass
class ChatChunk:
    """One streamed delta."""
    text: str = ""
    reasoning: str = ""          # content of a <think> block
    tool_calls: list = field(default_factory=list)
    done: bool = False
    stop_reason: str = ""
    usage: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    # While the engine is still reading the prompt: {"processed", "total",
    # "cache"} in tokens. Nothing else arrives during that phase, and on a
    # slow machine it can be most of the wait, so it has to be reportable.
    progress: dict = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not (self.text or self.reasoning or self.tool_calls)


class Engine:
    """Minimal contract an inference backend must satisfy."""

    name: str = "engine"

    async def start(self) -> None:
        ...

    async def stop(self) -> None:
        ...

    async def health(self) -> bool:
        raise NotImplementedError

    async def chat(self, messages: list[dict], params: GenParams,
                   tools: Optional[list] = None) -> AsyncIterator[ChatChunk]:
        raise NotImplementedError

    async def tokenize(self, text: str) -> list[int]:
        raise NotImplementedError

    async def count_tokens(self, text: str) -> int:
        return len(await self.tokenize(text))

    async def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    async def props(self) -> dict:
        return {}
