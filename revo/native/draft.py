"""Drafting: guess the next few tokens cheaply, let the model check them all
in one pass.

A token costs what it does mostly because every weight matrix has to come
through memory once. A pass that takes the chosen token *and* a few guessed
ones streams each matrix once for all of them, so every guess that turns out
right is a token that cost a fraction of a pass. Nothing is ever taken on
trust: each token is still chosen by the caller from the model's own scores,
with its own sampler, in order; a guess only decides whether the scores for
the position after it are already there. The tokens produced are therefore
exactly the ones plain decoding produces.

Three parts, kept apart so that each can be replaced:

  Speculator   the loop's bookkeeping, for any model and any drafter
  the model    says whether it can take several tokens in one pass and take
               the later ones back (see "What a model must provide")
  a Drafter    proposes tokens. Three exist:
                 LookupDrafter  no model at all: what followed the same few
                                tokens earlier in the conversation (a model
                                asked to change a file writes most of it
                                out again)
                 ModelDrafter   a second, small model with the same
                                tokenizer, kept in step with the conversation
                 MtpDrafter     the draft head some models ship (one extra
                                block run on the model's own final state)
               and ChainDrafter asks several in turn, the free one first.

What a model must provide (FastModel does, for the architectures that can):

  multi_max() -> int        tokens one pass can take; 1 = no such pass
  decode_multi(tokens)      run them at the current position, in order, each
                            seeing what the earlier ones wrote. Returns the
                            scores after each, [len(tokens), n_vocab]. On
                            return the model stands exactly where
                            forward([tokens[0]]) would have left it; the
                            rest are "pending".
  multi_pending() -> int    how many are pending
  multi_accept()            the next pending token is right: the model now
                            stands exactly where forward([that token]) would
                            have left it. Costs no matrix work.
  multi_drop()              forget what is pending. The model does this by
                            itself before anything else moves it (forward,
                            truncate, reset), so pending tokens can never
                            leak into the conversation.
  make_drafter(path)        a Drafter for this model, or None

and it tells its drafter what happens to it: advance(token, pos, hidden)
after every token it takes for good, truncate(n), reset(), resize(n_ctx),
and unseen() when it comes to hold tokens the drafter was not told of (a
conversation loaded from a file). Whoever knows the whole conversation can
say so outright: Speculator.sync(tokens).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import numpy as np

from . import corelib

MAX_AHEAD = 7
# architectures whose draft head the engine has a drafter for (what `revo
# pull` fetches a draft head for)
DRAFT_ARCHS = ("nemochonk",)


def enabled(cfg=None) -> bool:
    """REVO_DRAFT=0 (or draft = false in the config) turns drafting off."""
    env = os.environ.get("REVO_DRAFT", "").strip().lower()
    if env in ("0", "off", "false", "no"):
        return False
    if env in ("1", "on", "true", "yes"):
        return True
    return bool(getattr(cfg, "draft", True)) if cfg is not None else True


def ahead(cfg=None) -> int:
    """Tokens guessed per pass: REVO_DRAFT_AHEAD, else the config's
    draft_ahead. 0: the Speculator finds the best number as it goes."""
    env = os.environ.get("REVO_DRAFT_AHEAD", "").strip()
    try:
        n = int(env) if env else int(getattr(cfg, "draft_ahead", 0) or 0)
    except ValueError:
        n = 0
    return max(0, min(n, MAX_AHEAD))


def lookup_enabled() -> bool:
    """REVO_DRAFT_LOOKUP=0 leaves the lookup drafter out."""
    return os.environ.get("REVO_DRAFT_LOOKUP", "1").strip().lower() not in (
        "0", "off", "false", "no")


def draft_threads(cfg=None) -> int:
    """Threads a draft model's passes use: REVO_DRAFT_THREADS, else the
    config's draft_threads. 0: as many as the model itself."""
    env = os.environ.get("REVO_DRAFT_THREADS", "").strip()
    try:
        return max(0, int(env) if env else int(getattr(cfg, "draft_threads", 0) or 0))
    except ValueError:
        return 0


def _free_gb() -> float:
    try:
        import psutil
        return psutil.virtual_memory().available / (1 << 30)
    except Exception:
        return 1e9


def find_draft_model(cfg=None, spec=None) -> tuple[Optional[Path], str]:
    """The small model that drafts. REVO_DRAFT_MODEL, else draft_model in
    the config: a path to a file, or a model's name, which must be
    downloaded already (nothing is fetched here); "none" for no small model.
    With neither set and `spec` (the model being run) given, the default:
    the 4B of the same family (models.default_drafter), used when it is on
    the drive and fits in the RAM that is free. Returns (path, why not)."""
    want = os.environ.get("REVO_DRAFT_MODEL", "").strip() or \
        str(getattr(cfg, "draft_model", "") or "").strip()
    if want.lower() in ("none", "off", "0", "no"):
        return None, ""
    if not want or want.lower() == "auto":
        if spec is None:
            return None, ""
        try:
            from .. import hub, models
            small = models.default_drafter(spec, local_only=True)
            got = hub.find_local_spec(small) if small is not None else None
        except Exception:
            return None, ""
        if small is None:
            return None, ""
        if got is None:
            # about 0.6 GB a billion weights in the file a pull would pick
            need, free = small.params_b * 0.6 + 0.5, _free_gb()
            if need > free:
                return None, (f"no small model drafts for this one here: {small.alias} "
                              f"would need {need:.1f} GB of RAM and {free:.1f} GB is free")
            return None, (f"`revo pull {small.alias}` adds a small model that "
                          f"drafts for this one")
        need = got.stat().st_size / (1 << 30) + 0.5
        free = _free_gb()
        if need > free:
            return None, (f"{small.alias} is not drafting: it needs {need:.1f} GB "
                          f"of RAM and {free:.1f} GB is free "
                          f"(REVO_DRAFT_MODEL={small.alias} uses it anyway)")
        return got, ""
    p = Path(want).expanduser()
    if p.is_file():
        return p, ""
    if p.suffix.lower() == ".gguf":
        return None, f"the draft model {want} is not a file"
    try:
        from .. import hub, models
        spec = models.resolve(want)
        got = hub.find_local_spec(spec)
    except Exception as e:
        return None, f"the draft model {want!r} is not known ({e})"
    if got is None:
        return None, (f"the draft model {want} is not downloaded "
                      f"(revo pull {want})")
    return got, ""


def find_draft_file(model_path: str | Path) -> Optional[Path]:
    """The draft head that belongs to a model file: beside it, or in a
    folder named draft (where `revo pull` puts it) or mtp beside or above it.
    REVO_DRAFT_FILE names one outright."""
    forced = os.environ.get("REVO_DRAFT_FILE", "").strip()
    if forced:
        p = Path(forced)
        return p if p.is_file() else None
    from .. import hub
    model_path = Path(model_path)
    here = model_path.parent
    seen: list[Path] = []
    for folder in (here, here / "draft", here / "mtp", here / "MTP",
                   here.parent / "draft", here.parent / "mtp", here.parent / "MTP"):
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*.gguf")):
            if p == model_path or p in seen:
                continue
            rel = p.relative_to(here.parent).as_posix() if here.parent in p.parents else p.name
            if hub.is_draft_head(rel) and not hub.is_projector(rel):
                seen.append(p)
    if not seen:
        return None
    # the most exact one: a drafter is run often and its file is small
    seen.sort(key=lambda p: -hub.quality(hub.parse_quant(p.name) or ""))
    return seen[0]


class Drafter:
    """Proposes the tokens likely to follow. A drafter only has to be right
    often: what it proposes is checked, never trusted."""

    name = "drafter"
    ram_bytes = 0

    def propose(self, token: int, n: int) -> list[int]:
        """Up to n tokens guessed to follow `token`, which the model is
        about to take at its current position. May return fewer, or none."""
        return []

    def advance(self, token: int, pos: int, hidden) -> None:
        """The model has taken `token` at `pos` for good; hidden: what its
        vocabulary matrix was given there (None if it has no such thing)."""

    def truncate(self, n: int) -> None:
        """The model has gone back to its first n tokens."""

    def reset(self) -> None:
        """The model has forgotten everything."""

    def resize(self, n_ctx: int) -> None:
        """The model's window is now n_ctx tokens."""

    def unseen(self) -> None:
        """The model holds tokens this drafter was not told of."""

    def sync(self, tokens: list[int]) -> None:
        """The model holds exactly these tokens, in this order."""

    def describe(self) -> str:
        """For the line printed when the model starts."""
        return self.name

    def close(self) -> None:
        pass


class _History:
    """The tokens the model holds, for a drafter that works from them: kept
    from what the model reports, None while that is not known."""

    def __init__(self):
        self.h: Optional[list[int]] = []

    def advance(self, token: int, pos: int) -> bool:
        """True when the token was simply the next one."""
        h = self.h
        if h is None:
            return False
        if pos == len(h):
            h.append(int(token))
            return True
        if pos < len(h):                  # the model went back without saying
            del h[pos:]
            h.append(int(token))
            return False
        self.h = None                     # a gap: tokens that were not reported
        return False


class LookupDrafter(Drafter):
    """Guesses by looking back. If the tokens just written (the last 8, or
    7, ... down to MIN_MATCH) were written before, in the prompt or in the
    reply so far, it proposes what followed them then: the longest such run,
    and the most recent place it occurs. No model, no memory to speak of, and
    it takes microseconds, so it costs nothing to ask first. It is right most
    of the time exactly when a model repeats text it can see: a file given
    back with a change, a quoted error, a name used again.

    It also keeps count of how often each length of match led to a first
    guess that was right, and stops proposing from lengths that are right
    less than MIN_RIGHT of the time (trying one again now and then): a wrong
    guess costs a longer pass. That decides only when it speaks, never what
    the model says."""

    name = "lookup"
    MAX_MATCH = 8                     # tokens of context compared, at most
    MIN_MATCH = 2                     # and at least
    MAX_PLACES = 48                   # earlier places looked at, newest first
    MIN_RIGHT = 0.35                  # a match length must be right this often
    RETRY = 24                        # a silenced length is tried again every so often

    def __init__(self, model=None):
        self.m = model
        self.hist = _History()
        self.idx: dict[tuple[int, int], list[int]] = {}   # (a, b) -> places of b
        self.right = [0.0] * (self.MAX_MATCH + 1)         # per match length
        self.seen = [0.0] * (self.MAX_MATCH + 1)
        self.skipped = [0] * (self.MAX_MATCH + 1)
        self._last = None                 # (pos, first guess, match length)
        self.calls = self.drafted = 0

    # -- the index -----------------------------------------------------------
    def _add(self, i: int) -> None:
        h = self.hist.h
        if i >= 1:
            self.idx.setdefault((h[i - 1], h[i]), []).append(i)

    def _cut(self, n: int) -> None:
        h = self.hist.h
        for i in range(len(h) - 1, max(n, 1) - 1, -1):
            lst = self.idx.get((h[i - 1], h[i]))
            if lst and lst[-1] == i:
                lst.pop()
        del h[n:]

    def _rebuild(self, tokens) -> None:
        self.hist.h = [int(t) for t in tokens]
        self.idx = {}
        for i in range(1, len(self.hist.h)):
            self._add(i)

    # -- what the model tells it -------------------------------------------
    def advance(self, token: int, pos: int, hidden) -> None:
        h = self.hist.h
        if h is None:
            return
        if pos > len(h):
            self.hist.h = None
            return
        if pos < len(h):
            self._cut(pos)
        last = self._last
        if last is not None and pos >= last[0]:
            if last[0] == pos:            # was the first guess right?
                n = last[2]
                self.seen[n] = self.seen[n] * 0.97 + 1.0
                self.right[n] = self.right[n] * 0.97 + (1.0 if last[1] == int(token) else 0.0)
            self._last = None
        h.append(int(token))
        self._add(len(h) - 1)

    def truncate(self, n: int) -> None:
        if self.hist.h is not None and n < len(self.hist.h):
            self._cut(n)
        self._last = None

    def reset(self) -> None:
        self.hist.h = []
        self.idx = {}
        self._last = None

    def unseen(self) -> None:
        self.hist.h = None
        self._last = None

    def sync(self, tokens: list[int]) -> None:
        h = self.hist.h
        n = len(tokens)
        if h is not None and len(h) == n and (n == 0 or (
                h[-1] == tokens[-1] and h[0] == tokens[0] and h == list(tokens))):
            return
        self._rebuild(tokens)
        self._last = None

    # -- guessing ------------------------------------------------------------
    def find(self, token: int, n: int) -> tuple[list[int], int]:
        """(what followed, how many tokens matched) for the conversation
        with `token` added to it."""
        h = self.hist.h
        if h is None or not h or n < 1:
            return [], 0
        end = len(h)                      # where `token` goes
        places = self.idx.get((h[-1], int(token)))
        if not places:
            return [], 0
        best, best_at = 0, -1
        top = self.MAX_MATCH
        for i in reversed(places[-self.MAX_PLACES:]):
            if i + 1 >= end:
                continue                  # nothing follows it yet
            # h[i] == token and h[i - 1] == h[-1]: count on backwards
            k = 2
            while k < top and i - k >= 0 and h[i - k] == h[end - k]:
                k += 1
            if k > best:
                best, best_at = k, i
                if k >= top:
                    break
        if best < self.MIN_MATCH:
            return [], 0
        return h[best_at + 1:best_at + 1 + n], best

    def propose(self, token: int, n: int) -> list[int]:
        if self.m is not None and (self.hist.h is None or len(self.hist.h) != self.m.pos):
            return []
        out, k = self.find(token, n)
        if not out:
            return []
        if self.seen[k] >= 6 and self.right[k] < self.MIN_RIGHT * self.seen[k]:
            self.skipped[k] += 1
            if self.skipped[k] % self.RETRY:
                return []
        self._last = (len(self.hist.h) + 1, out[0], k)
        self.calls += 1
        self.drafted += len(out)
        return list(out)

    def describe(self) -> str:
        return "lookup (what followed the same tokens earlier in the conversation)"


def same_vocabulary(a, b) -> str:
    """Why two tokenizers are not the same one ('' when they are): a
    drafter's token 4711 must be the model's token 4711."""
    ta, tb = a.tokens, b.tokens
    if len(ta) != len(tb):
        return f"its vocabulary has {len(tb):,} tokens, the model's {len(ta):,}"
    if ta != tb:
        i = next(i for i, (x, y) in enumerate(zip(ta, tb)) if x != y)
        return f"token {i} is {tb[i]!r} there and {ta[i]!r} in the model"
    return ""


class ModelDrafter(Drafter):
    """A second, small model that drafts: it reads the same conversation
    and its own most likely next tokens are the guesses. It must have the
    model's tokenizer (the same strings under the same numbers); anything
    else is refused.

    It is kept in step with the model lazily: before it guesses, it goes
    back to where its own tokens stop agreeing with the conversation and
    reads on from there, so guesses that were right are not read twice. (A
    small model with running state cannot go back to any token, only to a
    copy of its state; one is taken before every guess.)

    Threads. The core's thread pool, and several of its switches, belong to
    the process, not to a model, so two passes cannot run at once: the small
    model guesses between the model's passes, never beside them, and has no
    way to take cores from it. What it costs is time and heat, and the
    Speculator counts the time against drafting. `threads` > 0 gives the
    small model's passes that many threads (a small model gains little from
    many, and fewer cores busy means less heat for the model's own passes);
    0 leaves the pool as the model has it. It runs on the processor."""

    name = "draft model"
    extra = 0                         # tokens drafted beyond the ones asked for

    def __init__(self, model, path: str | Path, threads: int = 0, small=None):
        from .fast import FastModel, Unsupported
        self.m = model
        self.lib = model.lib
        self.path = Path(path)
        self.threads = max(0, int(threads))
        main_threads = int(getattr(model, "blas_threads", 0) or 0)
        try:
            self.s = small if small is not None else FastModel(
                self.path, n_ctx=model.n_ctx, n_threads=self.threads or main_threads,
                device="cpu")
        finally:
            if main_threads:
                self.lib.rc_set_threads(main_threads)     # loading a model sets the pool
        why = self._check_vocabulary()
        if why:
            self.s.close()
            raise Unsupported(f"it has a different tokenizer ({why})")
        self.hist = _History()            # the conversation, as the model reports it
        self.own: list[int] = []          # the tokens the small model has read
        self.calls = self.drafted = self.read = 0
        try:
            self.ram_bytes = sum(Path(q).stat().st_size for q in self.s.file.paths)
        except Exception:
            self.ram_bytes = 0

    def _check_vocabulary(self) -> str:
        return same_vocabulary(self.m.tok, self.s.tok)

    def _for_small(self, tokens: list[int]) -> list[int]:
        """The conversation, in the small model's tokens."""
        return tokens

    def _for_model(self, drafted: list[int], n: int) -> list[int]:
        """What the small model wrote, in the model's tokens."""
        return drafted[:n]

    def _stop(self, token: int) -> bool:
        """Whether the small model's guess ends the draft."""
        return False

    # -- what the model tells it -------------------------------------------
    def advance(self, token: int, pos: int, hidden) -> None:
        self.hist.advance(token, pos)

    def truncate(self, n: int) -> None:
        if self.hist.h is not None:
            del self.hist.h[n:]

    def reset(self) -> None:
        self.hist.h = []

    def unseen(self) -> None:
        self.hist.h = None

    def sync(self, tokens: list[int]) -> None:
        self.hist.h = [int(t) for t in tokens]
        self._catch_up(self._for_small(self.hist.h))

    def resize(self, n_ctx: int) -> None:
        try:
            if n_ctx > self.s.n_ctx:
                self.s.recache(min(int(n_ctx), self.s.max_window()))
                self.own = self.own[:self.s.pos]
        except Exception:
            pass

    # -- guessing ------------------------------------------------------------
    def _with_threads(self, fn):
        main = int(getattr(self.m, "blas_threads", 0) or 0)
        if not self.threads or not main or self.threads == main:
            return fn()
        self.lib.rc_set_threads(self.threads)
        try:
            return fn()
        finally:
            self.lib.rc_set_threads(main)

    def _catch_up(self, want: list[int]):
        """Make the small model hold exactly `want`. Returns its scores
        after the last token, or None when nothing had to be read (or it
        does not fit)."""
        s = self.s
        if len(want) > s.n_ctx or not want:
            return None
        own = self.own
        same = 0
        top = min(len(own), len(want))
        while same < top and own[same] == want[same]:
            same += 1
        if same == len(want) and len(own) == same:
            return None
        if same == len(want):
            same -= 1                     # the scores after the last token are wanted
        if same < len(own):
            same = s.truncate(same)       # running state: back to a copy, maybe earlier
            del own[same:]
        new = want[same:]
        self.read += len(new)
        out = self._with_threads(lambda: s.forward(new))
        own.extend(new)
        s.snapshot()
        return out

    def propose(self, token: int, n: int) -> list[int]:
        h = self.hist.h
        s = self.s
        if h is None or len(h) != self.m.pos or n < 1:
            return []
        want = self._for_small(h + [int(token)])
        if not want or len(want) + n + self.extra > s.n_ctx:
            return []
        logits = self._catch_up(want)
        if logits is None:                # it already holds this: its scores are gone
            same = s.truncate(len(want) - 1)
            del self.own[same:]
            logits = self._catch_up(want)
            if logits is None:
                return []
        out: list[int] = []
        most = n + self.extra

        def run():
            lg = logits
            for i in range(most):
                t = int(np.argmax(lg[-1]))
                if self._stop(t):
                    break
                out.append(t)
                if i + 1 < most:
                    lg = s.forward([t])
                    self.own.append(t)
                    self.read += 1
        self._with_threads(run)
        self.calls += 1
        got = self._for_model(out, n)
        self.drafted += len(got)
        return got

    def describe(self) -> str:
        t = f", {self.threads} threads" if self.threads else ""
        return (f"the small model {self.path.name} "
                f"({self.ram_bytes / (1 << 20):,.0f} MB{t}, between the model's passes)")

    def close(self) -> None:
        try:
            self.s.close()
        except Exception:
            pass


class TextDrafter(ModelDrafter):
    """A small model with a tokenizer of its own. The two models cannot
    exchange token numbers, so they exchange text: the small one reads the
    conversation as text cut into its own tokens, and what it writes is cut
    into the model's tokens to be the guesses. A guess that is cut another
    way than the model would have written it is a wrong guess like any
    other; the model's own choice stands, as always.

    Cutting a long conversation again for every guess would cost more than
    the guess saves, so the text and its tokens are kept and only the end
    is cut again: everything up to the last line break well before the end
    is taken as cut for good."""

    name = "draft model (through text)"
    extra = 2                 # its tokens and the model's are not the same length
    KEEP_BACK = 96            # characters at the end that are always cut again

    def __init__(self, model, path, threads: int = 0, small=None):
        self._ids: list[int] = []         # the model's tokens the text below is for
        self._bytes = b""                 # their text, as bytes
        self._marks: list[int] = []       # bytes after each of those tokens
        self._cut_at = 0                  # bytes of the text that are cut for good
        self._cut: list[int] = []         # the small model's tokens for them
        super().__init__(model, path, threads=threads, small=small)
        self._stops = set(self.s.tok.stop_ids())

    def _check_vocabulary(self) -> str:
        return ""

    def _stop(self, token: int) -> bool:
        return token in self._stops or not self.s.tok.decode_bytes(token)

    def _text(self, tokens: list[int]) -> bytes:
        ids, marks = self._ids, self._marks
        same, top = 0, min(len(ids), len(tokens))
        while same < top and ids[same] == tokens[same]:
            same += 1
        if same < len(ids):
            del ids[same:], marks[same:]
            self._bytes = self._bytes[:marks[-1] if marks else 0]
            if self._cut_at > len(self._bytes):
                self._cut_at, self._cut = 0, []
        tok, add = self.m.tok, []
        for t in tokens[same:]:
            add.append(tok.decode_bytes(int(t)))
        if add:
            at = len(self._bytes)
            for t, b in zip(tokens[same:], add):
                at += len(b)
                ids.append(int(t))
                marks.append(at)
            self._bytes += b"".join(add)
        return self._bytes

    def _for_small(self, tokens: list[int]) -> list[int]:
        raw = self._text(tokens)
        enc = self.s.tok.encode
        # move the part that is cut for good up to a line break well back
        to = raw.rfind(b"\n", self._cut_at, max(self._cut_at, len(raw) - self.KEEP_BACK)) + 1
        if to > self._cut_at:
            piece = raw[self._cut_at:to].decode("utf-8", "replace")
            self._cut += enc(piece, add_special=not self._cut)
            self._cut_at = to
        tail = raw[self._cut_at:].decode("utf-8", "ignore")
        if not tail:
            return list(self._cut)
        return self._cut + enc(tail, add_special=not self._cut)

    def _for_model(self, drafted: list[int], n: int) -> list[int]:
        if not drafted:
            return []
        raw = b"".join(self.s.tok.decode_bytes(t) for t in drafted)
        text = raw.decode("utf-8", "ignore")
        if not text:
            return []
        got = self.m.tok.encode(text, add_special=False)
        # the last one may be the start of something longer: leave it out
        # unless the draft was cut short anyway
        return got[:n] if len(got) > n else got[:-1]

    def describe(self) -> str:
        return super().describe().replace("the small model", "the small model (its own "
                                          "tokenizer: guesses pass through text)")


def small_model_drafter(model, path, threads: int = 0, small=None):
    """A small model as a drafter: by token number when it has the model's
    tokenizer, through text when it has not."""
    from .fast import FastModel
    main_threads = int(getattr(model, "blas_threads", 0) or 0)
    if small is None:
        try:
            small = FastModel(Path(path), n_ctx=model.n_ctx,
                              n_threads=threads or main_threads, device="cpu")
        finally:
            if main_threads:
                model.lib.rc_set_threads(main_threads)
    kind = TextDrafter if same_vocabulary(model.tok, small.tok) else ModelDrafter
    return kind(model, path, threads=threads, small=small)


class ChainDrafter(Drafter):
    """Several drafters asked in turn: the first that has anything to
    propose is taken. Put the one that costs nothing first."""

    def __init__(self, parts: list[Drafter]):
        self.parts = list(parts)
        self.name = " + ".join(d.name for d in self.parts)
        self.asked = [0] * len(self.parts)

    @property
    def ram_bytes(self) -> int:
        return sum(int(getattr(d, "ram_bytes", 0) or 0) for d in self.parts)

    def propose(self, token: int, n: int) -> list[int]:
        for i, d in enumerate(self.parts):
            out = d.propose(token, n)
            if out:
                self.asked[i] += 1
                return out
        return []

    def advance(self, token: int, pos: int, hidden) -> None:
        for d in self.parts:
            d.advance(token, pos, hidden)

    def truncate(self, n: int) -> None:
        for d in self.parts:
            d.truncate(n)

    def reset(self) -> None:
        for d in self.parts:
            d.reset()

    def resize(self, n_ctx: int) -> None:
        for d in self.parts:
            d.resize(n_ctx)

    def unseen(self) -> None:
        for d in self.parts:
            d.unseen()

    def sync(self, tokens: list[int]) -> None:
        for d in self.parts:
            d.sync(tokens)

    def describe(self) -> str:
        return ", then ".join(d.describe() for d in self.parts)

    def close(self) -> None:
        for d in self.parts:
            d.close()


class MtpDrafter(Drafter):
    """NemoChonk's draft head ("MTP"): one more block, in a file of its own.

    From what the model's vocabulary matrix was given at one position (h)
    and the embedding of the token chosen there (e), it guesses the token
    after that one:
        x   = eh . [norm(e) ; norm(h)]
        res = x + attention(norm(x))
        out = norm(res + experts(norm(res), routed = norm(x)))
        guess = the best score of the vocabulary matrix on out
    and to guess further, `out` goes back in as h with the embedding of the
    guess. Its attention keeps keys and values of its own, one per position,
    so the block's first step is run on every token the model takes (that
    costs one matrix of 19 MB a token in the real model).

    Where the reference is not followed to the letter: the draft file ships
    its own copies of the embedding and vocabulary matrices at a higher
    precision; when they are the model's own weights (checked on a sample of
    rows) the model's copies are used, which costs no memory and makes the
    drafter's vocabulary step no dearer than the model's. And like the model
    it has an "indexer" that is not built: the window stops where it would
    begin.
    """

    name = "draft head"

    def __init__(self, model, path: str | Path):
        from .fast import (_EXPERT_TENSOR, _Experts, _Mat, _Rows, Unsupported,
                           FLOAT_TYPES, dequantize)
        from .gguf_file import GGUFFile
        self.m = model
        self.lib = lib = model.lib
        self.path = Path(path)
        g = self.file = GGUFFile(self.path)
        n = lambda k: int(g.kv(k, 0) or 0)
        if g.arch != model.file.arch:
            raise Unsupported("the draft head is for a different architecture")
        L = n("block_count") - n("nextn_predict_layers")
        p = self.p = f"blk.{L}."
        if n("nextn_predict_layers") != 1 or not g.has(p + "nextn.eh_proj.weight"):
            raise Unsupported("this file holds no draft head (or more than one)")
        E = model.cfg.hidden
        mk = lambda k: int(model.file.kv(k, 0) or 0)
        for key in ("embedding_length", "attention.head_count", "attention.key_length",
                    "moe_latent_size", "expert_used_count", "hyper_connection.count"):
            if n(key) != mk(key):
                raise Unsupported(f"the draft head's {key} is not the model's")
        if g.has("token_embd.weight") and \
                int(g.info("token_embd.weight").shape[0]) != model.embd.rows:
            raise Unsupported("the draft head has a different vocabulary")
        nh, hd, lat = n("attention.head_count"), n("attention.key_length"), n("moe_latent_size")
        want = {p + "nextn.eh_proj.weight": (E, 2 * E), p + "nextn.enorm.weight": (E,),
                p + "nextn.hnorm.weight": (E,), p + "nextn.shared_head_norm.weight": (E,),
                p + "attn_norm.weight": (E,), p + "ffn_norm.weight": (E,),
                p + "attn_q.weight": (nh * hd, E), p + "attn_k.weight": (hd, E),
                p + "attn_v.weight": (hd, E), p + "attn_output.weight": (E, nh * hd),
                p + "ffn_latent_down.weight": (lat, E), p + "ffn_latent_up.weight": (E, lat),
                p + "ffn_routed_norm.weight": (lat,)}
        for name, shape in want.items():
            if not g.has(name):
                raise Unsupported(f"the draft head is missing {name}")
            if tuple(int(x) for x in g.info(name).shape) != shape:
                raise Unsupported(f"{name} has shape {tuple(g.info(name).shape)}, not {shape}")
        for name in ("ffn_gate_inp.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
                     "ffn_up_shexp.weight", "ffn_down_shexp.weight"):
            if not g.has(p + name):
                raise Unsupported(f"the draft head is missing {p + name}")

        # the embedding and the vocabulary matrix: the model's, when the
        # draft file's are the same weights stored again
        own = os.environ.get("REVO_DRAFT_OWN", "").strip()
        self.own_embd = self.own_out = False
        self.same = {}
        for nm, mat in (("token_embd.weight", model.embd), ("output.weight", model.out)):
            if not g.has(nm):
                continue
            same = self._same_rows(g, nm, mat)
            self.same[nm] = same
            use_own = (own == "1") or (own != "0" and same < 0.9)
            if nm == "token_embd.weight":
                self.own_embd = use_own
            else:
                self.own_out = use_own

        # with the model's experts read from the drive under a RAM limit,
        # the draft block's are too, and its file is not mapped either
        self.xc = None
        expert_names = {nm for nm in g.tensors if _EXPERT_TENSOR.search(nm)}
        packed = all(g.info(nm).ggml_type in corelib.ALL_TYPES and
                     g.info(nm).ggml_type not in FLOAT_TYPES for nm in expert_names)
        self.on_drive = bool(getattr(model, "xc_on", False)) and packed
        if self.on_drive:
            idle = {nm for nm in g.tensors if not nm.startswith(p)}
            if self.own_out:
                idle.discard("output.weight")

            def read(path_, off, arr):
                if lib.rc_xc_load(model._xc_file(path_), int(off), arr.ctypes.data, arr.nbytes) != 0:
                    raise OSError(f"could not read {path_}")
            g.to_ram(expert_names | idle, read)

        f32 = lambda nm: np.ascontiguousarray(
            dequantize(g.raw(nm), g.info(nm).ggml_type, g.info(nm).shape), dtype=np.float32).reshape(-1)
        self._vec = {nm: f32(p + nm + ".weight") for nm in (
            "nextn.enorm", "nextn.hnorm", "nextn.shared_head_norm", "attn_norm", "ffn_norm",
            "ffn_routed_norm")}
        if g.has(p + "ffn_pre_exp_norm.weight"):
            self._vec["ffn_pre_exp_norm"] = f32(p + "ffn_pre_exp_norm.weight")
        self._mat = {nm: _Mat(lib, g, p + nm + ".weight") for nm in (
            "nextn.eh_proj", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_latent_down",
            "ffn_latent_up", "ffn_up_shexp", "ffn_down_shexp")}
        self.exp = e = _Experts(lib, g, p, E, latent=lat)
        self.embd = model.embd
        self.embd_rows = None
        if self.own_embd:
            if self.on_drive:
                self.embd_rows = _Rows(lib, g, "token_embd.weight", model._xc_file)
            else:
                self.embd = _Mat(lib, g, "token_embd.weight")
        self.out = _Mat(lib, g, "output.weight") if self.own_out else model.out

        ly = self._layer = (corelib.RcLayer * 1)()
        y = ly[0]
        M, V = self._mat, self._vec
        P = lambda a: a.ctypes.data
        y.tq, y.tk, y.tv, y.to = (M[k].ctype for k in ("attn_q", "attn_k", "attn_v", "attn_output"))
        y.q, y.k, y.v, y.o = (M[k].cptr for k in ("attn_q", "attn_k", "attn_v", "attn_output"))
        y.teh, y.eh = M["nextn.eh_proj"].ctype, M["nextn.eh_proj"].cptr
        y.enorm, y.hnorm, y.shnorm = P(V["nextn.enorm"]), P(V["nextn.hnorm"]), P(V["nextn.shared_head_norm"])
        y.attn_norm, y.ffn_norm = P(V["attn_norm"]), P(V["ffn_norm"])
        y.routed_norm = P(V["ffn_routed_norm"])
        if "ffn_pre_exp_norm" in V:
            y.pre_exp_norm = P(V["ffn_pre_exp_norm"])
        y.tg, y.tu, y.td = e.t
        y.g, y.u, y.d = e.p
        y.router = P(e.router)
        if e.probs_b is not None:
            y.probs_b = P(e.probs_b)
        y.tld, y.ld = M["ffn_latent_down"].ctype, M["ffn_latent_down"].cptr
        y.tlu, y.lu = M["ffn_latent_up"].ctype, M["ffn_latent_up"].cptr
        y.tsu, y.su = M["ffn_up_shexp"].ctype, M["ffn_up_shexp"].cptr
        y.tsd, y.sd = M["ffn_down_shexp"].ctype, M["ffn_down_shexp"].cptr
        n_used = max(1, min(model.n_used, e.n_expert))
        self.xc_slots = 0
        if self.on_drive:
            self.xc_slots = min(e.n_expert, 4 * n_used)
            ids = (ctypes.c_int32 * 3)(*[model._xc_file(w[0]) for w in e.where])
            offs = (ctypes.c_int64 * 3)(*[w[1] for w in e.where])
            szs = (ctypes.c_int64 * 3)(*[w[2] for w in e.where])
            self.xc = lib.rc_xc_new(e.n_expert, self.xc_slots, ids, offs, szs)
            if not self.xc:
                raise MemoryError("could not set up the draft head's expert cache")
            y.xc = self.xc

        c = self._c = corelib.RcModel.from_buffer_copy(model._c)
        c.n_layer, c.layers = 1, ly
        c.n_head, c.n_kv, c.hd = nh, 1, hd
        c.n_expert, c.n_used, c.n_ff = e.n_expert, n_used, e.n_ff
        c.n_ff_sh = M["ffn_up_shexp"].rows
        c.n_ff_max = max(c.n_ff, c.n_ff_sh)
        c.lat = lat
        c.t_out, c.out, c.n_vocab = self.out.ctype, self.out.cptr, self.out.rows
        c.hout = None
        self.E, self.hd = E, hd
        self.resize(model.n_ctx)
        self.calls = self.drafted = 0
        per_exp = sum(w[2] for w in e.where)
        self.ram_bytes = int(
            sum(m.raw.nbytes if m.raw is not None else m.dense.nbytes for m in M.values())
            + e.router.nbytes + self.xc_slots * per_exp
            + (0 if self.on_drive else e.n_expert * per_exp)      # mapped: the system's to keep or drop
            + (self.out.rows * self.out.row_bytes if self.own_out and self.out.raw is not None else 0))
        self.mapped_expert_bytes = 0 if self.on_drive else e.n_expert * per_exp

    def _same_rows(self, g, name: str, mat) -> float:
        """How alike the draft file's matrix and the model's are: the mean
        cosine between a sample of their rows (1 = the same weights)."""
        from .fast import dequantize
        t = g.info(name)
        rows, cols = int(t.shape[0]), int(t.shape[-1])
        if rows != mat.rows or cols != mat.cols:
            return 0.0
        ids = np.unique(np.linspace(0, rows - 1, 48).astype(np.int64))
        mine = mat.rows_as_float(ids).astype(np.float64)
        raw = g.raw(name)
        rb = t.nbytes // rows
        theirs = np.stack([np.asarray(dequantize(
            np.ascontiguousarray(raw.reshape(-1)[int(i) * rb:(int(i) + 1) * rb]),
            t.ggml_type, (1, cols)), dtype=np.float64).reshape(-1) for i in ids])
        num = (mine * theirs).sum(1)
        den = np.sqrt((mine * mine).sum(1) * (theirs * theirs).sum(1)) + 1e-30
        return float((num / den).mean())

    # -- what the model tells it -------------------------------------------
    def resize(self, n_ctx: int) -> None:
        self.n_ctx = int(n_ctx)
        self.kq = np.zeros((self.n_ctx, 1, self.hd), np.int16)
        self.vq = np.zeros((self.n_ctx, 1, self.hd), np.int16)
        self.ks = np.zeros((self.n_ctx, 1), np.float32)
        self.vs = np.zeros((self.n_ctx, 1), np.float32)
        self.H = np.zeros((self.n_ctx, self.E), np.float32)   # costs memory only where written
        y = self._layer[0]
        y.kq, y.vq, y.ks, y.vs = (a.ctypes.data for a in (self.kq, self.vq, self.ks, self.vs))
        self._zero = np.zeros(self.E, np.float32)
        self._hout = np.empty(self.E, np.float32)
        self.reset()
        self.filled = -1                  # whatever the model holds was not seen

    def reset(self) -> None:
        # keys and values are held for positions first..filled-1, and H[p]
        # (the model's final state at p) for h_from..filled-1
        self.first = self.filled = self.h_from = 0
        self._written = None              # (pos, token): its key is already stored

    def truncate(self, n: int) -> None:
        if n < self.filled:
            self.filled = n
            self.first = min(self.first, n)
        self._written = None

    def unseen(self) -> None:
        self.filled = -1

    def describe(self) -> str:
        return (f"the model's draft head {self.path.name} "
                f"({self.ram_bytes / (1 << 20):,.0f} MB)")

    def _embed(self, token: int) -> np.ndarray:
        if self.embd_rows is not None:
            return np.ascontiguousarray(self.embd_rows.get([int(token)])[0], dtype=np.float32)
        return np.ascontiguousarray(
            self.embd.rows_as_float(np.asarray([token], dtype=np.int64))[0], dtype=np.float32)

    def _h_before(self, pos: int):
        """What the model's vocabulary matrix was given at pos - 1 (zeros
        before the first token), or None when that was not seen."""
        if pos == 0:
            return self._zero
        if self.h_from <= pos - 1 < self.filled:
            return self.H[pos - 1]
        return None

    def _run(self, e, h, pos: int, want: bool, logits=None) -> None:
        rc = self.lib.rc_nemo_draft(
            ctypes.byref(self._c), e.ctypes.data, h.ctypes.data, pos, min(self.first, pos),
            self._hout.ctypes.data if want else None,
            logits.ctypes.data if logits is not None else None, None)
        if rc != 0:
            raise RuntimeError(f"the draft head failed: {rc}")

    def advance(self, token: int, pos: int, hidden) -> None:
        if hidden is None or pos >= self.n_ctx:
            self.filled = -1
            return
        if pos == 0:
            self.reset()
        h = self._h_before(pos) if pos == self.filled else None
        if h is None:
            # a token whose predecessor was not seen: its key cannot be
            # made, so the block's cache starts after it
            self.first, self.h_from = pos + 1, pos
        elif self._written != (pos, int(token)):
            self._run(self._embed(token), h, pos, False)
        self._written = None
        self.H[pos] = hidden
        self.filled = pos + 1

    def propose(self, token: int, n: int) -> list[int]:
        pos = self.m.pos
        n = min(int(n), self.n_ctx - pos)
        if n < 1 or pos != self.filled:
            return []
        h = self._h_before(pos)
        if h is None:
            return []
        if self.first > pos:
            self.first = pos
        out: list[int] = []
        logits = np.empty(self.out.rows, np.float32)
        tok = int(token)
        for i in range(n):
            self._run(self._embed(tok), h, pos + i, True, logits)
            tok = int(logits.argmax())
            out.append(tok)
            h = self._hout                # its own output goes back in
        self._written = (pos, int(token))
        self.calls += 1
        self.drafted += len(out)
        return out

    def close(self) -> None:
        if self.xc:
            self.lib.rc_xc_free(self.xc)
            self.xc = None
        self._c = None
        self._mat.clear()
        self.exp = None
        try:
            self.file.close()
        except Exception:
            pass


class Speculator:
    """Decoding with a drafter, for any model that can take several tokens
    in one pass. step(token) is forward([token]): the scores for what
    follows `token`. The caller chooses every token from those scores as it
    always did; when its choice is the token that was guessed, the scores
    for the next position are already there.

    n_ahead > 0: that many tokens are guessed every pass. n_ahead = 0: it
    finds out for itself how many are worth guessing, none included. A pass
    with n guesses takes longer than a plain one and yields 1 + p + p^2 + ...
    + p^n tokens when a guess is right with probability p; it times its own
    passes, counts its own guesses, and moves towards the n with the most
    tokens a second: it starts at one guess, compares with one more and one
    fewer, and once settled looks at a neighbour again every PROBE_EVERY
    passes (the machine's speed and the text both change). Which n is used
    changes how fast tokens come, never which tokens."""

    PROBE_EVERY = 64                  # passes between looks at a neighbouring choice
    AUTO_MAX = 3

    def __init__(self, model, drafter: Drafter, n_ahead: int = 0, clock=None):
        import time
        self.m, self.d = model, drafter
        self.auto = not n_ahead
        self.ahead = self.AUTO_MAX if self.auto else max(1, min(int(n_ahead), MAX_AHEAD))
        self.clock = clock or time.perf_counter
        self.pending: list[int] = []
        self.rows = None
        self.at = 0
        # counted: passes that carried guesses, tokens decoded with no guess
        # at all, guesses made and guesses that were right
        self.passes = self.plain = self.proposed = self.accepted = 0
        self.unit = None                      # seconds a plain pass takes at the moment
        self.rel: dict[int, float] = {}       # a pass with n guesses, in plain passes
        self.tries: dict[int, int] = {}
        self.rels: dict[int, list] = {}
        self.p = 0.5                          # how often a guess that was looked at was right
        self.seen = 0
        self.since_probe = 0
        self.turn = 0
        self.cur = 1                          # the number of guesses it has settled on

    # -- how many to guess ---------------------------------------------------
    def _rate(self, n: int) -> float:
        """Tokens a pass with n guesses yields, per plain pass of time."""
        got = sum(self.p ** i for i in range(n + 1))
        return got / self.rel[n] if self.rel.get(n) else 0.0

    def _choose(self, most: int) -> int:
        if not self.auto:
            return most
        if self.tries.get(0, 0) < 2:          # a plain pass is the measure of the rest
            return 0
        cur = min(self.cur, most)
        near = [n for n in (cur, cur - 1, cur + 1) if 0 <= n <= most]
        for n in near:                        # each timed twice before any is judged
            if self.tries.get(n, 0) < 2:
                return n
        best = max(near, key=self._rate)
        if best != cur:
            self.cur = best                   # and its other neighbour is looked at next
            return best
        # settled: one look at a neighbour now and then, which costs little
        # (a neighbour is at most one guess away from the best)
        self.since_probe += 1
        if self.since_probe >= self.PROBE_EVERY and len(near) > 1:
            self.since_probe = 0
            self.turn += 1
            return near[1 + self.turn % (len(near) - 1)]
        return cur

    def _timed(self, n: int, seconds: float) -> None:
        """A pass with n guesses took this long. The machine's speed moves
        by the minute (a laptop holding its processor back runs at a fifth),
        so what is kept is each n's cost relative to a plain pass: the pass
        it has settled on keeps `unit`, the length of a plain pass right
        now, up to date; any other is measured against that."""
        self.tries[n] = k = self.tries.get(n, 0) + 1
        if k == 1 or seconds <= 0:
            return                            # the first of a kind pays for memory it sets up
        if self.unit is None:
            if n == 0:
                self.unit, self.rel[0] = seconds, 1.0
            return
        if n == min(self.cur, self.ahead) and n in self.rel:
            self.unit = 0.7 * self.unit + 0.3 * seconds / self.rel[n]
        else:
            # the middle of the last five: one slow pass (the machine holds
            # its processor back for a moment, a page comes off the drive)
            # must not make drafting look expensive and switch it off
            got = self.rels.setdefault(n, [])
            got.append(seconds / self.unit)
            del got[:-5]
            self.rel[n] = sorted(got)[len(got) // 2]

    def _saw(self, right: bool) -> None:
        self.seen += 1
        w = max(0.05, 1.0 / self.seen)
        self.p += w * ((1.0 if right else 0.0) - self.p)

    # -- the step ----------------------------------------------------------
    def step(self, token: int) -> np.ndarray:
        m = self.m
        token = int(token)
        if self.pending:
            if self.pending[0] == token and m.multi_pending() == len(self.pending):
                self.pending.pop(0)
                m.multi_accept()
                self.accepted += 1
                self._saw(True)
                self.at += 1
                return self.rows[self.at:self.at + 1]
            if m.multi_pending() == len(self.pending):
                self._saw(False)
            m.multi_drop()
            self.pending = []
        most = min(self.ahead, m.multi_max() - 1, m.n_ctx - m.pos - 1)
        n = self._choose(most) if most > 0 else 0
        t0 = self.clock()
        drafts = self.d.propose(token, n) if n > 0 else []
        if not drafts:
            self.plain += 1
            out = m.forward([token])
            if n == 0:
                self._timed(0, self.clock() - t0)
            return out
        self.rows = m.decode_multi([token] + [int(t) for t in drafts])
        if len(drafts) == n:
            self._timed(n, self.clock() - t0)
        self.pending = [int(t) for t in drafts]
        self.at = 0
        self.passes += 1
        self.proposed += len(drafts)
        return self.rows[0:1]

    def begin(self) -> None:
        """A new reply: count from nothing. What was learnt about how many
        tokens are worth guessing is kept."""
        self.finish()
        self.passes = self.plain = self.proposed = self.accepted = 0

    def sync(self, tokens) -> None:
        """The model holds exactly these tokens (the prompt has been read):
        a drafter that works from the conversation is told all of it."""
        self.finish()
        self.d.sync([int(t) for t in tokens])

    def finish(self) -> None:
        """The reply is over: nothing guessed stays pending."""
        if self.pending:
            self.m.multi_drop()
            self.pending = []

    def stats(self) -> dict:
        return {"passes": self.passes, "plain": self.plain, "proposed": self.proposed,
                "accepted": self.accepted,
                "accept_rate": self.accepted / self.proposed if self.proposed else 0.0,
                "ahead": self.cur if self.auto else self.ahead,
                "cost": {n: round(r, 3) for n, r in sorted(self.rel.items())}}
