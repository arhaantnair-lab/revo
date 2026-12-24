"""Qwen3 inference in numpy.

This is revo's own backend: it reads a GGUF and runs it with no external
binary, no compiler and no GPU driver. It will not out-run hand-tuned kernels -- that
project's value is years of hand-written SIMD and GPU kernels -- but it is a
real engine, and it exists for the machines where installing a binary is not
an option, and as an executable description of what the format actually means.

The design point that makes pure numpy viable: dequantise once at load, then
let BLAS do the matmuls. Python's per-op overhead is then amortised over a
1024x3072 sgemm instead of being paid per weight.

Correctness is pinned against a reference implementation rather than asserted: the tokenizer
reproduces its ids exactly, the dequantisers are bit-exact against the
reference implementation, and the generated tokens are compared greedily.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np

from .gguf_file import GGUFFile
from .quants import dequantize
from .tokenizer import Tokenizer

SUPPORTED_ARCH = ("qwen3", "qwen2")

_blas_limit = None


def set_blas_threads(n: int) -> Optional[int]:
    """Cap the threads BLAS uses, returning what was in effect before.

    This is the single largest lever the native engine has, and the default is
    badly wrong. OpenBLAS sizes its pool to every logical core -- 12 on an
    i5-12450H -- and on a hybrid CPU that means four P-cores plus eight
    E-cores, with the fast cores waiting on the slow ones at every barrier.
    Measured on a 41x1024 @ 1024x3072 matmul, the shape prefill actually runs:

        12 threads (default)   26.1 ms      <- what numpy does unasked
         8 threads             17.9 ms
         4 threads (P-cores)    4.0 ms      <- 6.6x faster than the default
         2 threads              5.5 ms
         1 thread               9.0 ms

    So the planner's thread count -- which already prefers P-cores for dense
    models, for exactly this reason -- has to be pushed into BLAS too. Decode
    is bandwidth-bound at one row and barely moves; this is a prefill win.
    """
    global _blas_limit
    try:
        import threadpoolctl
    except ImportError:
        return None             # nothing to do; numpy keeps its default
    if n <= 0:
        return None
    try:
        prev = max((p.get("num_threads") or 0)
                   for p in threadpoolctl.threadpool_info()) or None
        # Held open deliberately: the limit must outlive this call. Dropping
        # the handle would restore the default pool size.
        _blas_limit = threadpoolctl.threadpool_limits(limits=int(n),
                                                      user_api="blas")
        return prev
    except Exception:
        return None


class ModelConfig:
    def __init__(self, g: GGUFFile):
        self.arch = g.arch
        self.n_layer = int(g.kv("block_count"))
        # a file may give these two per layer (0 for a layer without that
        # part): the model-wide number is then the largest
        per_layer = lambda v: max([int(x) for x in v] or [0]) \
            if isinstance(v, (list, tuple, np.ndarray)) else int(v or 0)
        self.n_head = per_layer(g.kv("attention.head_count"))
        self.n_head_kv = per_layer(g.kv("attention.head_count_kv", self.n_head)) or self.n_head
        self.hidden = int(g.kv("embedding_length"))
        self.ffn = per_layer(g.kv("feed_forward_length", 0))
        self.n_ctx_train = int(g.kv("context_length", 32768))
        self.rms_eps = float(g.kv("attention.layer_norm_rms_epsilon", 1e-6))
        self.rope_base = float(g.kv("rope.freq_base", 10000.0))
        # Qwen3 states key_length explicitly: head_dim is NOT hidden/n_head
        # there (0.6B is 1024 hidden with 16 heads of 128), so deriving it
        # would silently build the wrong shapes.
        kl = g.kv("attention.key_length")
        self.head_dim = int(kl) if kl else self.hidden // self.n_head
        # A file can carry extra blocks after the model proper: a small
        # next-token draft head (GLM-5). They are not layers of the model.
        self.n_layer -= int(g.kv("nextn_predict_layers", 0) or 0)
        # Latent attention (GLM-5, DeepSeek): what the cache holds per token
        # is one compressed key, not a key per head, and only
        # rope.dimension_count of a head is rotated.
        self.mla = bool(g.kv("attention.key_length_mla"))
        if self.mla:
            self.head_dim = int(g.kv("rope.dimension_count", 64) or 64)
        self.n_vocab = int(g.kv("vocab_size", 0) or 0)

    def __repr__(self) -> str:
        return (f"ModelConfig({self.arch}, {self.n_layer}L, "
                f"{self.n_head}q/{self.n_head_kv}kv x{self.head_dim}, "
                f"hidden={self.hidden}, ffn={self.ffn})")


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """RMSNorm over the last axis, computed in float32."""
    v = x.astype(np.float32, copy=False)
    scale = 1.0 / np.sqrt(np.mean(v * v, axis=-1, keepdims=True) + eps)
    return v * scale * weight


def _silu(x: np.ndarray) -> np.ndarray:
    # 1/(1+e^-x) * x, guarded against overflow for large negative x
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


class Qwen3:
    """A loaded Qwen3 model with a KV cache."""

    def __init__(self, path: str | Path, *, n_ctx: int = 4096,
                 on_progress=None, dtype=np.float32, n_threads: int = 0):
        self.blas_threads = n_threads
        self.blas_threads_before = set_blas_threads(n_threads) if n_threads else None
        self.file = GGUFFile(path)
        if self.file.arch not in SUPPORTED_ARCH:
            raise NotImplementedError(
                f"revo's native backend implements {'/'.join(SUPPORTED_ARCH)}; "
                f"this model is {self.file.arch!r}. revo's compiled engine may run it.")
        self.cfg = ModelConfig(self.file)
        self.tok = Tokenizer.from_gguf(self.file)
        if not self.cfg.n_vocab:
            self.cfg.n_vocab = self.tok.n_vocab
        self.n_ctx = min(int(n_ctx), max(512, self.cfg.n_ctx_train))
        self.dtype = dtype
        self._w: dict[str, np.ndarray] = {}
        self._load(on_progress)
        self._init_rope()
        self.reset()

    # -- loading -----------------------------------------------------------
    def _get(self, name: str) -> np.ndarray:
        w = self._w.get(name)
        if w is None:
            raise KeyError(f"model is missing tensor {name!r}")
        return w

    def _load(self, on_progress=None) -> None:
        names = list(self.file.tensors)
        total = len(names)
        for i, name in enumerate(names):
            t = self.file.info(name)
            arr = dequantize(self.file.raw(name), t.ggml_type, t.shape)
            # Norm weights stay float32; big matrices may be narrowed.
            if arr.ndim >= 2 and self.dtype != np.float32:
                arr = arr.astype(self.dtype)
            self._w[name] = arr
            if on_progress and (i % 16 == 0 or i == total - 1):
                on_progress(i + 1, total)
        # Tied embeddings: Qwen3-0.6B ships no output.weight and reuses the
        # input embedding matrix for the final projection.
        self.tied_output = "output.weight" not in self._w
        self.resident_bytes = sum(a.nbytes for a in self._w.values())

    def _init_rope(self) -> None:
        hd = self.cfg.head_dim
        inv = 1.0 / (self.cfg.rope_base **
                     (np.arange(0, hd, 2, dtype=np.float64) / hd))
        pos = np.arange(self.n_ctx, dtype=np.float64)[:, None]
        ang = pos * inv[None, :]
        self._cos = np.cos(ang).astype(np.float32)      # (ctx, hd/2)
        self._sin = np.sin(ang).astype(np.float32)

    # -- state -------------------------------------------------------------
    def reset(self) -> None:
        c = self.cfg
        shape = (c.n_layer, self.n_ctx, c.n_head_kv, c.head_dim)
        self.k_cache = np.zeros(shape, dtype=np.float32)
        self.v_cache = np.zeros(shape, dtype=np.float32)
        self.pos = 0

    @property
    def kv_bytes(self) -> int:
        return self.k_cache.nbytes + self.v_cache.nbytes

    # -- the forward pass --------------------------------------------------
    def _rope(self, x: np.ndarray, start: int) -> np.ndarray:
        """NEOX-style rotary embedding: rotate the two halves of head_dim.

        Qwen3 uses the rotate-half convention, so element i pairs with
        i + head_dim/2 -- not with its neighbour. Getting this wrong still
        produces fluent-looking text, which is why it is spelled out.
        """
        n, h, d = x.shape
        half = d // 2
        cos = self._cos[start:start + n][:, None, :]
        sin = self._sin[start:start + n][:, None, :]
        x1, x2 = x[:, :, :half], x[:, :, half:]
        return np.concatenate([x1 * cos - x2 * sin,
                               x2 * cos + x1 * sin], axis=-1)

    def _block(self, h: np.ndarray, layer: int, start: int) -> np.ndarray:
        c = self.cfg
        p = f"blk.{layer}."
        n = h.shape[0]

        # ---- attention
        x = _rms_norm(h, self._get(p + "attn_norm.weight"), c.rms_eps)
        q = (x @ self._get(p + "attn_q.weight").T).reshape(n, c.n_head, c.head_dim)
        k = (x @ self._get(p + "attn_k.weight").T).reshape(n, c.n_head_kv, c.head_dim)
        v = (x @ self._get(p + "attn_v.weight").T).reshape(n, c.n_head_kv, c.head_dim)

        # Qwen3 normalises each head's q and k over head_dim before RoPE.
        qn = self._w.get(p + "attn_q_norm.weight")
        if qn is not None:
            q = _rms_norm(q, qn, c.rms_eps)
        kn = self._w.get(p + "attn_k_norm.weight")
        if kn is not None:
            k = _rms_norm(k, kn, c.rms_eps)

        q = self._rope(q, start)
        k = self._rope(k, start)

        self.k_cache[layer, start:start + n] = k
        self.v_cache[layer, start:start + n] = v
        kk = self.k_cache[layer, :start + n]          # (T, n_kv, hd)
        vv = self.v_cache[layer, :start + n]
        T = start + n

        # Grouped-query attention, batched over the kv heads.
        #
        # The obvious loop -- one einsum per kv head over `kk[:, g, :]` -- is
        # catastrophically slow, and not for the reason it looks. Those slices
        # are strided views, but the real problem is the shape: a
        # (n, rep, hd) @ (hd, T) product batches over *tokens*, so numpy runs
        # n tiny two-row GEMMs instead of one large one. Measured at
        # n = T = 2048, a single layer's QK^T took 10.6 s that way; folding
        # `rep` into the row dimension and batching over kv heads instead
        # takes 1.13 s, 9.4x faster. Over 28 layers that is the difference
        # between a usable prefill and a five-minute one.
        rep = c.n_head // c.n_head_kv
        scale = 1.0 / math.sqrt(c.head_dim)

        # (n, n_head, hd) -> (n_kv, rep * n, hd): head axis outermost, so the
        # reshape keeps query head g * rep + r with its own kv head g.
        qb = np.ascontiguousarray(q.transpose(1, 0, 2)).reshape(
            c.n_head_kv, rep * n, c.head_dim)
        kb = np.ascontiguousarray(kk.transpose(1, 2, 0))      # (n_kv, hd, T)
        vb = np.ascontiguousarray(vv.transpose(1, 0, 2))      # (n_kv, T, hd)

        scores = np.matmul(qb, kb)                            # (n_kv, rep*n, T)
        scores *= scale

        # Causal mask, offset by what is already in the cache. Added rather
        # than selected with -inf: `where` allocates another full copy of the
        # scores, which at these sizes is tens of megabytes per layer.
        qi = np.arange(start, start + n, dtype=np.int64)[:, None]
        blocked = qi < np.arange(T, dtype=np.int64)[None, :]  # (n, T)
        if blocked.any():
            bias = np.zeros((n, T), dtype=np.float32)
            bias[blocked] = -1e30
            scores = scores.reshape(c.n_head_kv, rep, n, T)
            scores += bias
            scores = scores.reshape(c.n_head_kv, rep * n, T)

        probs = _softmax(scores)
        ctxv = np.matmul(probs, vb)                           # (n_kv, rep*n, hd)

        attn = (ctxv.reshape(c.n_head_kv, rep, n, c.head_dim)
                .transpose(2, 0, 1, 3)
                .reshape(n, c.n_head * c.head_dim))
        h = h + attn @ self._get(p + "attn_output.weight").T

        # ---- feed-forward (SwiGLU)
        x = _rms_norm(h, self._get(p + "ffn_norm.weight"), c.rms_eps)
        gate = x @ self._get(p + "ffn_gate.weight").T
        up = x @ self._get(p + "ffn_up.weight").T
        h = h + (_silu(gate) * up) @ self._get(p + "ffn_down.weight").T
        return h

    def forward(self, token_ids: list[int], *, all_logits: bool = False
                ) -> np.ndarray:
        """Run tokens through the model, appending to the KV cache.

        Returns logits for the final position, or for every position when
        `all_logits` is set.
        """
        if not token_ids:
            raise ValueError("no tokens to run")
        start = self.pos
        n = len(token_ids)
        if start + n > self.n_ctx:
            raise ValueError(
                f"context full: {start} cached + {n} new exceeds {self.n_ctx}")

        emb = self._get("token_embd.weight")
        h = emb[np.asarray(token_ids, dtype=np.int64)].astype(np.float32)
        for layer in range(self.cfg.n_layer):
            h = self._block(h, layer, start)
        self.pos = start + n

        h = _rms_norm(h, self._get("output_norm.weight"), self.cfg.rms_eps)
        w_out = emb if self.tied_output else self._get("output.weight")
        if not all_logits:
            h = h[-1:]
        return (h @ w_out.T).astype(np.float32)

    def close(self) -> None:
        self._w.clear()
        self.file.close()
