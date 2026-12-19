"""Token sampling, matching the reference ordering of the filters.

The order matters and is not arbitrary: the reference applies repetition penalties
to the raw logits, then temperature, then top-k, then top-p, then min-p. Doing
top-p before temperature, for instance, changes which tokens survive, so the
same parameters would mean something different here than in the reference
backend -- and revo presents them as the same settings.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


class Sampler:
    def __init__(self, *, temperature: float = 0.7, top_p: float = 0.8,
                 top_k: int = 20, min_p: float = 0.0,
                 repeat_penalty: float = 1.05, repeat_last_n: int = 64,
                 presence_penalty: float = 0.0, seed: int = -1):
        self.temperature = max(0.0, float(temperature))
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.min_p = float(min_p)
        self.repeat_penalty = float(repeat_penalty)
        self.repeat_last_n = int(repeat_last_n)
        self.presence_penalty = float(presence_penalty)
        self.rng = np.random.default_rng(None if seed < 0 else seed)

    def __call__(self, logits: np.ndarray,
                 recent: Optional[Iterable[int]] = None) -> int:
        """Pick the next token.

        Nothing here walks the whole vocabulary more than once. A penalty
        touches a few dozen entries, and dividing by the temperature does not
        change which k are largest, so the k are found on the logits as they
        are (in C, one pass) and everything after works on those k alone. A
        copy, a divide and a partial sort over 150,000 entries cost more than
        a layer of a small model.
        """
        z = np.asarray(logits)
        if z.dtype != np.float32 or not z.flags.c_contiguous or not z.flags.writeable:
            z = np.array(z, dtype=np.float32)
        z = z.reshape(-1)

        idx = saved = None
        if recent and (self.repeat_penalty != 1.0 or self.presence_penalty):
            hist = list(recent)[-self.repeat_last_n:]
            if hist:
                idx = np.unique(np.asarray(hist, dtype=np.int64))
                idx = idx[(idx >= 0) & (idx < z.size)]
                saved = z[idx]              # put back below: z is the caller's
                if self.repeat_penalty != 1.0:
                    # the reference divides positive logits and multiplies
                    # negative ones, so a penalty always moves a token down.
                    pos = z[idx] > 0
                    z[idx[pos]] /= self.repeat_penalty
                    z[idx[~pos]] *= self.repeat_penalty
                if self.presence_penalty:
                    z[idx] -= self.presence_penalty
        try:
            return self._pick(z)
        finally:
            if saved is not None:
                z[idx] = saved

    def _pick(self, z: np.ndarray) -> int:
        if self.temperature <= 1e-6:
            return int(np.argmax(z))

        k = self.top_k if self.top_k > 0 else z.size
        k = min(k, z.size)
        if k < z.size:
            keep = _top_k(z, k)
        else:
            keep = np.arange(z.size)

        zk = z[keep] / np.float32(self.temperature)
        zk -= zk.max()
        p = np.exp(zk)
        p /= p.sum()

        order = np.argsort(-p)
        keep, p = keep[order], p[order]

        if 0.0 < self.top_p < 1.0:
            c = np.cumsum(p)
            # keep the smallest prefix whose mass reaches top_p
            n = int(np.searchsorted(c, self.top_p) + 1)
            keep, p = keep[:n], p[:n]

        if self.min_p > 0.0:
            mask = p >= self.min_p * p[0]
            if mask.any():
                keep, p = keep[mask], p[mask]

        p = p / p.sum()
        return int(self.rng.choice(keep, p=p))


_lib = None


def _top_k(z: np.ndarray, k: int) -> np.ndarray:
    """Positions of the k largest entries of z, in no particular order."""
    global _lib
    if _lib is None:
        try:
            import ctypes
            from . import corelib
            lib = corelib.load()
            lib.rc_topk.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
                                    ctypes.c_void_p]
            lib.rc_topk.restype = ctypes.c_int
            _lib = lib
        except Exception:
            _lib = False
    if _lib and k <= 1024:
        out = np.empty(k, dtype=np.int32)
        if _lib.rc_topk(z.ctypes.data, z.size, k, out.ctypes.data) == k:
            return out.astype(np.int64)
    return np.argpartition(z, z.size - k)[z.size - k:]
