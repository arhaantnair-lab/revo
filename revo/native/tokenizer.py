"""Byte-level BPE tokenizer, built from a GGUF file's own metadata.

A GGUF carries everything needed to reproduce its tokenizer exactly: the
vocabulary, the merge list in rank order, the token types, and the name of the
pre-tokenizer regex. Using those rather than downloading a tokenizer from the
hub matters for correctness -- the file is the thing the weights were trained
against, and a mismatched tokenizer produces fluent nonsense rather than an
obvious error.
"""
from __future__ import annotations

import functools
from typing import Iterable, Optional

try:
    import regex as _re                     # needs \p{L}: `re` cannot do it
    HAVE_REGEX = True
except ImportError:                         # pragma: no cover
    import re as _re                        # type: ignore
    HAVE_REGEX = False

# GGUF token types 
TOKEN_NORMAL, TOKEN_UNKNOWN, TOKEN_CONTROL = 1, 2, 3
TOKEN_USER_DEFINED, TOKEN_UNUSED, TOKEN_BYTE = 4, 5, 6

# Pre-tokenizer patterns, keyed by tokenizer.ggml.pre. Transcribed from
# the reference BPE tokenizer; the split has to match or the
# merges are applied over different boundaries and the ids come out wrong.
_PRE_PATTERNS = {
    "qwen2": (
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ),
    "llama3": (
        r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
        r"|[^\r\n\p{L}\p{N}]?\p{L}+"
        r"|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+"
        r"|\s+(?!\S)"
        r"|\s+"
    ),
}
# gpt-oss (o200k): words split at lower/upper-case boundaries, digits in
# groups of three. This is the pattern from the model's own tokenizer.json.
_GPT4O_WORD = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
# Qwen3.5: as qwen2, but combining marks stay with their letters
_PRE_PATTERNS["qwen35"] = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
_PRE_PATTERNS["gpt-4o"] = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+" + _GPT4O_WORD
    + r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*" + _GPT4O_WORD
    + r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
_PRE_PATTERNS["glm4"] = _PRE_PATTERNS["chatglm-bpe"] = _PRE_PATTERNS["llama3"]
_DEFAULT_PRE = "gpt-2"
_PRE_PATTERNS[_DEFAULT_PRE] = (
    r"'s|'t|'re|'ve|'m|'ll|'d"
    r"| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)
# Mistral ("tekken"): words split at case boundaries, every digit alone
_PRE_PATTERNS["tekken"] = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# Mistral 5: the same, but a run of digits is cut into threes counted from
# its right-hand end ("1234567" -> 1 234 567)
_PRE_PATTERNS["tekken-num3"] = _PRE_PATTERNS["tekken"].replace(
    r"|\p{N}|", r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}|")
assert _PRE_PATTERNS["tekken-num3"] != _PRE_PATTERNS["tekken"]
_PRE_PATTERNS["seed-coder"] = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}"
    r"| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# DeepSeek V3 splits in three passes: digit groups, then runs of Chinese and
# Japanese, then everything else. Each pass cuts the pieces of the one before.
_DEEPSEEK_V3 = (
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"
    r"|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*"
    r"|\s*[\r\n]+|\s+(?!\S)|\s+",
)


# Kimi: GPT-4o's split with runs of Chinese taken out first. "&&" is set
# intersection, which needs the regex module's version-1 syntax.
_NOT_HAN_U = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]"
_NOT_HAN_L = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]"
_KIMI = (
    r"(?V1)[\p{Han}]+"
    r"|[^\r\n\p{L}\p{N}]?" + _NOT_HAN_U + "*" + _NOT_HAN_L + "+" + _GPT4O_WORD
    + r"|[^\r\n\p{L}\p{N}]?" + _NOT_HAN_U + "+" + _NOT_HAN_L + "*" + _GPT4O_WORD
    + r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# flint: DeepSeek's first two passes, then words split at case boundaries
_FLINT = _DEEPSEEK_V3[:2] + (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+" + _GPT4O_WORD
    + r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*" + _GPT4O_WORD
    + r"| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",)


class _Pre:
    """How one family cuts text into pieces before merging."""

    def __init__(self, *stages, nfc=False, ignore_merges=False):
        self.stages, self.nfc, self.ignore_merges = stages, nfc, ignore_merges


# Every entry was checked against the family's own tokenizer.json on mixed
# text (prose, code, numbers, Chinese, Japanese, emoji, combining marks).
_PRE = {
    "qwen2": _Pre(_PRE_PATTERNS["qwen2"], nfc=True),
    "qwen35": _Pre(_PRE_PATTERNS["qwen35"], nfc=True),
    "llama3": _Pre(_PRE_PATTERNS["llama3"], ignore_merges=True),
    "glm4": _Pre(_PRE_PATTERNS["llama3"], ignore_merges=True),
    "lfm2": _Pre(_PRE_PATTERNS["llama3"]),
    "dbrx": _Pre(_PRE_PATTERNS["llama3"]),
    "gpt-4o": _Pre(_PRE_PATTERNS["gpt-4o"]),
    "llama4": _Pre(_PRE_PATTERNS["gpt-4o"], ignore_merges=True),
    "inkling2": _Pre(_PRE_PATTERNS["gpt-4o"], ignore_merges=True),
    "minimax-m2": _Pre(_PRE_PATTERNS["gpt-4o"], nfc=True),
    "tekken": _Pre(_PRE_PATTERNS["tekken"], ignore_merges=True),
    "tekken-num3": _Pre(_PRE_PATTERNS["tekken-num3"], ignore_merges=True),
    "seed-coder": _Pre(_PRE_PATTERNS["seed-coder"], nfc=True),
    "deepseek-v3": _Pre(*_DEEPSEEK_V3),
    "kimi-k2": _Pre(_KIMI),
    "flint": _Pre(*_FLINT),
    "qwen4": _Pre(_PRE_PATTERNS["qwen35"]),
    # SmolLM: every digit alone, then GPT-2's split
    "smollm": _Pre(r"\p{N}", _PRE_PATTERNS[_DEFAULT_PRE]),
    _DEFAULT_PRE: _Pre(_PRE_PATTERNS[_DEFAULT_PRE]),
}
for _alias, _same in (("deepseek-r1-qwen", "qwen2"), ("llama-bpe", "llama3"),
                      ("llama-v3", "llama3"), ("chatglm-bpe", "glm4"),
                      ("pixtral", "tekken"), ("joyai-llm", "deepseek-v3")):
    _PRE[_alias] = _PRE[_same]

SPACE = "▁"                 # what SentencePiece writes for a space


@functools.lru_cache(maxsize=1)
def _byte_maps() -> tuple[dict[int, str], dict[str, int]]:
    """GPT-2's reversible byte<->printable-character mapping.

    Byte-level BPE needs every one of the 256 bytes to be a printable
    character so merges can be expressed as text. The 188 bytes that are
    already printable map to themselves; the rest are shifted into an unused
    Unicode range.
    """
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    enc = {b: chr(c) for b, c in zip(bs, cs)}
    return enc, {v: k for k, v in enc.items()}


class Tokenizer:
    """One of three kinds, named by the file:

    "gpt2"    bytes merged in the order of a merge list, inside pieces cut
              by the family's pattern (Qwen, Llama 3, Mistral, DeepSeek...)
    "llama"   SentencePiece: characters merged by whichever joined piece
              scores highest (Llama 2, Mistral 7B, Gemma 3, Phi-3)
    "gemma4"  characters merged in the order of a merge list over the whole
              text, with unknown characters spelled out as bytes
    """

    KINDS = ("gpt2", "llama", "gemma4")

    def __init__(self, tokens: list[str], token_types: list[int],
                 merges: list[str], *, pre: str = "", model: str = "gpt2",
                 bos_id: Optional[int] = None, eos_id: Optional[int] = None,
                 add_bos: bool = False, add_eos: bool = False,
                 eot_id: Optional[int] = None, scores=None,
                 add_space_prefix: bool = False, unk_id: Optional[int] = None,
                 extra_stop: Iterable[int] = ()):
        model = model or "gpt2"
        if model not in self.KINDS:
            raise NotImplementedError(
                f"revo's engine has no {model!r} tokenizer (it has "
                f"{', '.join(self.KINDS)})")
        self.kind = model
        self.tokens = tokens
        self.token_types = token_types or [TOKEN_NORMAL] * len(tokens)
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.ranks = {tuple(m.split(" ")): i for i, m in enumerate(merges)
                      if m.count(" ") == 1}
        self.scores = scores
        self.bos_id, self.eos_id, self.eot_id = bos_id, eos_id, eot_id
        self.unk_id = unk_id
        self.add_bos, self.add_eos = add_bos, add_eos
        self.add_space_prefix = bool(add_space_prefix) and model == "llama"
        self.extra_stop = {int(i) for i in extra_stop if i is not None}

        # A family this table does not know is cut the GPT-2 way, which is
        # usually close and sometimes wrong; pre_known says which it was.
        self.pre_name = pre
        self.pre_known = model != "gpt2" or pre in _PRE or not pre
        self._pre = _PRE.get(pre) or _PRE[_DEFAULT_PRE]
        self._stages = [_re.compile(x) for x in self._pre.stages]
        self._enc, self._dec = _byte_maps()
        self._byte_tok: dict[int, int] = {}
        if model != "gpt2":
            for i, (t, ty) in enumerate(zip(tokens, self.token_types)):
                if ty == TOKEN_BYTE and len(t) == 6 and t.startswith("<0x"):
                    self._byte_tok[int(t[3:5], 16)] = i
            self._max_len = max((len(t) for t in tokens), default=1)

        # Control and user-defined tokens are matched literally, never split.
        # <|im_start|> has to arrive as one id; letting BPE at it would turn a
        # chat delimiter into a dozen ordinary tokens the model never saw.
        specials = [t for t, ty in zip(tokens, self.token_types)
                    if ty in (TOKEN_CONTROL, TOKEN_USER_DEFINED) and t]
        self.specials = sorted(specials, key=len, reverse=True)
        self._special_set = set(self.specials)
        self._special_re = (
            _re.compile("(" + "|".join(_re.escape(s) for s in self.specials) + ")")
            if self.specials else None)
        self._cache: dict[str, list[int]] = {}

    # -- construction from a file -----------------------------------------
    @classmethod
    def from_gguf(cls, g) -> "Tokenizer":
        m = g.meta
        toks = m.get("tokenizer.ggml.tokens")
        if not toks:
            raise ValueError("this GGUF carries no tokenizer")
        model = str(m.get("tokenizer.ggml.model", "gpt2"))
        stops = list(m.get("tokenizer.ggml.eog_token_ids") or [])
        stops.append(m.get("tokenizer.ggml.eom_token_id"))
        return cls(
            list(toks),
            list(m.get("tokenizer.ggml.token_type") or []),
            list(m.get("tokenizer.ggml.merges") or []),
            pre=str(m.get("tokenizer.ggml.pre", "") or ""),
            model=model,
            bos_id=m.get("tokenizer.ggml.bos_token_id"),
            eos_id=m.get("tokenizer.ggml.eos_token_id"),
            eot_id=m.get("tokenizer.ggml.eot_token_id"),
            unk_id=m.get("tokenizer.ggml.unknown_token_id"),
            scores=m.get("tokenizer.ggml.scores"),
            # SentencePiece files put a space before the text unless told not to
            add_space_prefix=bool(m.get("tokenizer.ggml.add_space_prefix",
                                        model == "llama")),
            # and begin with their start token unless told not to
            add_bos=bool(m.get("tokenizer.ggml.add_bos_token", model != "gpt2")),
            add_eos=bool(m.get("tokenizer.ggml.add_eos_token", False)),
            extra_stop=stops,
        )

    # -- bpe ---------------------------------------------------------------
    def _bpe(self, piece: str) -> list[str]:
        """Merge a piece's characters by merge rank, lowest rank first."""
        symbols = list(piece)
        if len(symbols) < 2:
            return symbols
        if len(symbols) > 48:
            return self._merge_long(symbols, self._rank_of)
        while True:
            best, best_rank = -1, None
            for i in range(len(symbols) - 1):
                r = self.ranks.get((symbols[i], symbols[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best_rank is None:
                return symbols
            symbols[best:best + 2] = [symbols[best] + symbols[best + 1]]
            if len(symbols) == 1:
                return symbols

    def _rank_of(self, a: str, b: str):
        return self.ranks.get((a, b))

    def _score_of(self, a: str, b: str):
        """SentencePiece: a pair may join if the joined text is a token; the
        better its score, the sooner."""
        t = a + b
        if len(t) > self._max_len:
            return None
        i = self.vocab.get(t)
        return None if i is None else -float(self.scores[i])

    @staticmethod
    def _merge_long(symbols: list[str], prio) -> list[str]:
        """The same merging for text of any length: a heap of joinable
        neighbours, best first and leftmost among equals, over a linked
        list. prio(a, b) is None when a and b may not join."""
        import heapq
        n = len(symbols)
        sym: list = list(symbols)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        heap = []
        for i in range(n - 1):
            r = prio(sym[i], sym[i + 1])
            if r is not None:
                heap.append((r, i, sym[i], sym[i + 1]))
        heapq.heapify(heap)
        while heap:
            r, i, a, b = heapq.heappop(heap)
            j = nxt[i] if sym[i] is not None else n
            if j >= n or sym[i] != a or sym[j] != b:
                continue                     # one of the two has changed since
            sym[i] = a + b
            sym[j] = None
            nxt[i] = nxt[j]
            if nxt[j] < n:
                prev[nxt[j]] = i
            h = prev[i]
            if h >= 0:
                r = prio(sym[h], sym[i])
                if r is not None:
                    heapq.heappush(heap, (r, h, sym[h], sym[i]))
            k = nxt[i]
            if k < n:
                r = prio(sym[i], sym[k])
                if r is not None:
                    heapq.heappush(heap, (r, i, sym[i], sym[k]))
        return [x for x in sym if x is not None]

    def _encode_piece(self, piece: str) -> list[int]:
        hit = self._cache.get(piece)
        if hit is not None:
            return hit
        mapped = "".join(self._enc[b] for b in piece.encode("utf-8"))
        out: list[int] = []
        whole = self.vocab.get(mapped) if self._pre.ignore_merges else None
        for sym in ([mapped] if whole is not None else self._bpe(mapped)):
            i = self.vocab.get(sym)
            if i is not None:
                out.append(i)
                continue
            # Unmergeable symbol: fall back to its individual characters,
            # which are single bytes and always in the vocabulary.
            for ch in sym:
                j = self.vocab.get(ch)
                if j is not None:
                    out.append(j)
        if len(piece) <= 32:
            self._cache[piece] = out
        return out

    def _pieces(self, text: str) -> list[str]:
        """Cut text by each stage's pattern in turn. What a pattern matches
        and what lies between matches are both pieces."""
        pieces = [text]
        for rx in self._stages:
            out: list[str] = []
            for p in pieces:
                last = 0
                for m in rx.finditer(p):
                    if m.start() > last:
                        out.append(p[last:m.start()])
                    if m.end() > m.start():
                        out.append(m.group())
                    last = m.end()
                if last < len(p):
                    out.append(p[last:])
            pieces = out
        return pieces

    def _spell(self, ch: str, out: list[int]) -> None:
        """A character with no token of its own, written as its bytes."""
        for b in ch.encode("utf-8"):
            i = self._byte_tok.get(b)
            if i is None:
                i = self.unk_id
            if i is not None:
                out.append(int(i))

    def _encode_chars(self, text: str) -> list[int]:
        """SentencePiece and Gemma 4: merge characters over the whole text."""
        text = text.replace(" ", SPACE)
        out: list[int] = []
        if self.kind == "llama":
            merged = self._merge_long(list(text), self._score_of)
        else:
            # characters outside the vocabulary never take part in a merge
            merged = []
            run: list[str] = []
            for ch in text:
                if ch in self.vocab:
                    run.append(ch)
                    continue
                if run:
                    merged += self._merge_long(run, self._rank_of)
                    run = []
                merged.append(ch)
            if run:
                merged += self._merge_long(run, self._rank_of)
        for sym in merged:
            i = self.vocab.get(sym)
            if i is not None:
                out.append(i)
            else:
                for ch in sym:
                    j = self.vocab.get(ch)
                    if j is not None:
                        out.append(j)
                    else:
                        self._spell(ch, out)
        return out

    # -- public ------------------------------------------------------------
    def encode(self, text: str, *, add_special: Optional[bool] = None,
               allow_special: bool = True) -> list[int]:
        ids: list[int] = []
        want_special = self.add_bos if add_special is None else add_special
        if want_special and self.bos_id is not None:
            ids.append(int(self.bos_id))

        chunks = ([c for c in self._special_re.split(text) if c]
                  if (allow_special and self._special_re) else [text])
        after_special = True              # the start counts as one
        for chunk in chunks:
            if allow_special and chunk in self._special_set:
                ids.append(self.vocab[chunk])
                after_special = True
                continue
            if self.kind == "gpt2":
                if self._pre.nfc:
                    import unicodedata
                    chunk = unicodedata.normalize("NFC", chunk)
                for piece in self._pieces(chunk):
                    ids.extend(self._encode_piece(piece))
            else:
                if self.add_space_prefix and after_special:
                    chunk = " " + chunk
                ids.extend(self._encode_chars(chunk))
            after_special = False

        if want_special and self.add_eos and self.eos_id is not None:
            ids.append(int(self.eos_id))
        return ids

    def _bytes_of(self, i: int) -> bytes:
        t = self.tokens[i]
        if self.kind == "gpt2":
            return bytes(self._dec.get(ch, 63) for ch in t)
        if self.token_types[i] == TOKEN_BYTE and len(t) == 6 and t.startswith("<0x"):
            return bytes([int(t[3:5], 16)])
        return t.replace(SPACE, " ").encode("utf-8")

    def decode(self, ids: Iterable[int], *, skip_special: bool = True) -> str:
        buf = bytearray()
        for i in ids:
            if i < 0 or i >= len(self.tokens):
                continue
            if skip_special and self.token_types[i] in (TOKEN_CONTROL,):
                continue
            buf += self._bytes_of(i)
        return buf.decode("utf-8", "replace")

    def decode_bytes(self, token_id: int) -> bytes:
        """One token's bytes, as `decode(..., skip_special=False)` would add them."""
        if token_id < 0 or token_id >= len(self.tokens):
            return b""
        return bytes(self._bytes_of(token_id))

    def decode_one(self, token_id: int) -> str:
        return self.decode([token_id], skip_special=False)

    def id_of(self, text: str) -> Optional[int]:
        return self.vocab.get(text)

    @property
    def n_vocab(self) -> int:
        return len(self.tokens)

    def stop_ids(self) -> set[int]:
        """Ids that end a turn."""
        out = set(self.extra_stop)
        for v in (self.eos_id, self.eot_id):
            if v is not None:
                out.add(int(v))
        # <|return|> and <|call|> end a gpt-oss turn; its <|end|> only closes
        # one message inside a turn, so it must not stop generation.
        for name in ("<|im_end|>", "<|endoftext|>", "<|return|>", "<|call|>",
                     "<｜end▁of▁sentence｜>", "<|eot_id|>", "<|eom_id|>",
                     "<end_of_turn>", "<turn|>", "<|eot|>", "<|end|>",
                     "<|user|>", "<|observation|>", "[EOS]"):
            i = self.vocab.get(name)
            if i is not None and self.token_types[i] in (TOKEN_CONTROL,
                                                         TOKEN_USER_DEFINED):
                out.add(i)
        if "<|return|>" in self.vocab:
            out.discard(self.vocab.get("<|end|>"))
        return out
