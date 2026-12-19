"""Decide which model tier answers a turn, and how hard it should think.

The user's ask was "MoE can activate if required". On most consumer hardware
the honest answer is the opposite of what you would guess: the 30B MoE is both
smarter *and* faster than a dense 4B, because decode cost tracks active
parameters (3.3B) rather than total ones. So the MoE is the default and the
small model is the exception -- used for work where a 2B model is genuinely
sufficient and the 10x lower latency is worth it.

Where routing still pays:
  * trivial turns (acknowledgements, "yes", "thanks") -> fast tier
  * summarisation and title generation -> fast tier, always
  * hard reasoning -> primary tier with thinking enabled
  * everything else -> primary tier, thinking off
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

TRIVIAL = re.compile(
    r"^\s*(hi|hey|hello|yo|sup|thanks|thank you|thx|ty|ok|okay|k|yes|yep|yeah|"
    r"no|nope|nah|sure|cool|nice|got it|understood|right|great|perfect|lol|"
    r"continue|go on|go ahead|next|stop|wait|please do|do it|yes please)"
    r"[\s.!?]*$", re.IGNORECASE)

# Signals that a turn needs real reasoning rather than recall or a quick edit.
HARD_SIGNALS = [
    (r"\b(why|how come|explain why|reason about|prove|derive|optimi[sz]e|"
     r"trade-?off|design|architect|refactor|debug|root cause|race condition|"
     r"deadlock|complexity|algorithm|invariant)\b", 1.0),
    (r"\b(step by step|think|carefully|thoroughly|rigorous|exhaustive|"
     r"edge case|corner case|consider all)\b", 1.2),
    (r"\b(bug|broken|fails?|failing|error|crash|regression|wrong|incorrect)\b", 0.7),
    (r"\b(compare|versus|vs\.?|pros and cons|which is better|evaluate)\b", 0.6),
    (r"\?.*\?", 0.3),                       # multiple questions
]

CODE_SIGNALS = [
    (r"```|\bdef \b|\bclass \b|\bfunction\b|=>|\bimport \b|#include|"
     r"\bfn \b|\bpub \b|\bconst \b|\blet \b", 0.9),
    (r"\.(py|ts|tsx|js|jsx|rs|go|java|c|cc|cpp|h|hpp|cs|rb|php|swift|kt|"
     r"sh|sql|yaml|yml|toml|json)\b", 0.8),
    (r"\b(compile|build|test|lint|typecheck|stack ?trace|traceback|"
     r"exception|npm|cargo|pytest|gradle|docker|kubectl|git)\b", 0.6),
    (r"\b(implement|write a (function|class|script)|add a (test|flag|option)|"
     r"fix the|patch|rewrite|rename|extract)\b", 0.7),
]


@dataclass
class Decision:
    tier: str = "primary"        # primary | fast
    thinking: bool = False
    reason: str = ""
    score: float = 0.0
    code: bool = False

    def __str__(self) -> str:
        bits = [self.tier]
        if self.thinking:
            bits.append("thinking")
        if self.code:
            bits.append("code")
        return f"{'+'.join(bits)} ({self.reason})"


def _score(text: str, table: list) -> float:
    """Sum pattern weights, counting *distinct* matches within each pattern.

    Scoring presence-only would rate "fix the race condition and explain why
    it deadlocks" the same as "why?", because all three signals live in one
    alternation. Distinct matches, with diminishing returns, separates them.
    """
    total = 0.0
    for pat, w in table:
        hits = re.findall(pat, text, re.IGNORECASE)
        if not hits:
            continue
        uniq = {(h if isinstance(h, str) else h[0]).lower() for h in hits}
        n = len(uniq)
        # first match full weight, each extra adds half, capped at 2.5x
        total += w * min(2.5, 1.0 + 0.5 * (n - 1))
    return total


class Router:
    def __init__(self, enabled: bool = True, threshold: float = 0.55,
                 reasoning: str = "auto", has_fast_tier: bool = False,
                 primary_thinking: str = "hybrid"):
        self.enabled = enabled
        self.threshold = threshold
        self.reasoning = reasoning           # auto | always | never
        self.has_fast_tier = has_fast_tier
        self.primary_thinking = primary_thinking

    def decide(self, text: str, *, has_tools: bool = False,
               in_agent_loop: bool = False, history_len: int = 0,
               attachments: int = 0) -> Decision:
        t = (text or "").strip()

        # Once a tool loop is running, never switch models: the KV cache is
        # built for the model that is already loaded, and swapping costs a full
        # re-prefill plus a model load.
        if in_agent_loop:
            think = (self.reasoning == "always"
                     and self.primary_thinking != "never")
            return Decision("primary", think,
                            "mid-task: staying on the loaded model")

        if not self.enabled:
            return Decision("primary", self.reasoning == "always", "routing disabled")

        if self.has_fast_tier and TRIVIAL.match(t) and len(t) < 40 \
                and history_len < 2 and not attachments:
            return Decision("fast", False, "trivial turn")

        code = _score(t, CODE_SIGNALS)
        hard = _score(t, HARD_SIGNALS)
        length_bonus = min(1.0, len(t) / 900.0)
        score = hard + length_bonus * 0.5 + (0.3 if attachments else 0.0)

        if self.reasoning == "always":
            think = True
            why = "reasoning forced on"
        elif self.reasoning == "never":
            think = False
            why = "reasoning forced off"
        elif self.primary_thinking == "never":
            think = False
            why = "model has no thinking mode"
        else:
            think = score >= self.threshold * 2.0
            why = (f"reasoning on (difficulty {score:.1f})" if think
                   else f"direct answer (difficulty {score:.1f})")

        return Decision("primary", think, why, score=score, code=code > 0.8)
