"""DeepSeek V4.1 in float64, one token at a time: a reading of the code
DeepSeek published with the model (inference/model.py, engram.py, kernel.py),
kept as plain as possible so it can be checked against that code by eye.

What is left out, on purpose: the rounding of a layer's *input* to 8 bits
before each matrix (the engine's own kernels round inputs their own way), the
picture encoder, and the draft head. What the model keeps between tokens is
rounded exactly as published: the last 128 keys to 8-bit floats, the
compressed keys and the index keys to 4-bit floats.

`W` is a dict of float64 arrays named as in the GGUF file (rows = outputs).
"""
from __future__ import annotations

import math

import numpy as np

E4M3_MAX = 448.0
FP4_MAX = 6.0


# ------------------------------------------------------------ small floats
def _grid_e4m3() -> np.ndarray:
    v = [0.0]
    for e in range(-6, 9):                      # normal numbers
        for m in range(8):
            v.append((1 + m / 8) * 2.0 ** e)
    for m in range(1, 8):                       # subnormals
        v.append(m / 8 * 2.0 ** -6)
    v = np.array(sorted(set(x for x in v if x <= E4M3_MAX)))
    return v


_E4M3 = _grid_e4m3()
_FP4 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _nearest(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Round |x| to the nearest grid value, ties to the even one of the two
    (even = even index in the grid, which is the even mantissa)."""
    a = np.abs(x)
    hi = np.clip(np.searchsorted(grid, a, side="left"), 1, len(grid) - 1)
    lo = hi - 1
    dl, dh = a - grid[lo], grid[hi] - a
    pick_hi = (dh < dl) | ((dh == dl) & (hi % 2 == 0))
    return np.sign(x) * np.where(pick_hi, grid[hi], grid[lo])


def to_e4m3(x):
    return _nearest(np.clip(x, -E4M3_MAX, E4M3_MAX), _E4M3)


def to_fp4(x):
    return _nearest(np.clip(x, -FP4_MAX, FP4_MAX), _FP4)


def _pow2_ceil(x: np.ndarray) -> np.ndarray:
    return 2.0 ** np.ceil(np.log2(x))


def q8(x: np.ndarray, block: int = 32) -> np.ndarray:
    """8-bit floats with one power-of-two scale per `block` values."""
    b = x.reshape(-1, block).astype(np.float32).astype(np.float64)
    amax = np.maximum(np.abs(b).max(-1, keepdims=True), 1e-4)
    s = _pow2_ceil(np.float32(amax / E4M3_MAX).astype(np.float64))
    return (to_e4m3(b / s) * s).reshape(x.shape)


def q4(x: np.ndarray, block: int, e4m3_scale: bool) -> np.ndarray:
    """4-bit floats; the scale is a power of two, or itself an 8-bit float."""
    b = x.reshape(-1, block).astype(np.float32).astype(np.float64)
    amax = np.abs(b).max(-1, keepdims=True)
    if e4m3_scale:
        s = to_e4m3(np.maximum(amax, 6 * 2.0 ** -9) / FP4_MAX)
    else:
        s = _pow2_ceil(np.maximum(amax, 6 * 2.0 ** -126) / FP4_MAX)
    return (to_fp4(b / s) * s).reshape(x.shape)


# ------------------------------------------------------------------ pieces
def rms(x, w, eps):
    return w * x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps)


def rope_freqs(dim, base, original=0, factor=1.0, beta_fast=32, beta_slow=1):
    f = 1.0 / base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    f = f.astype(np.float32).astype(np.float64)
    if original > 0:
        def cd(rot):
            return dim * math.log(original / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(cd(beta_fast)), 0)
        high = min(math.ceil(cd(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2) - low) / max(high - low, 1e-3), 0, 1)
        smooth = 1 - ramp
        f = f / factor * (1 - smooth) + f * smooth
    return f


def rotate(v: np.ndarray, pos: int, freqs: np.ndarray, inverse=False):
    """Rotate the last 2*len(freqs) values of v (pairs) by pos*freq."""
    rd = 2 * len(freqs)
    out = v.copy()
    t = out[..., -rd:].reshape(*v.shape[:-1], rd // 2, 2)
    a = pos * freqs * (-1.0 if inverse else 1.0)
    c, s = np.cos(a), np.sin(a)
    x, y = t[..., 0], t[..., 1]
    out[..., -rd:] = np.stack([x * c - y * s, x * s + y * c], -1).reshape(
        *v.shape[:-1], rd)
    return out


def sinkhorn(mix, scale, base, hc, iters, eps):
    sig = lambda z: 1 / (1 + np.exp(-z))
    pre = sig(mix[:hc] * scale[0] + base[:hc]) + eps
    post = 2 * sig(mix[hc:2 * hc] * scale[1] + base[hc:2 * hc])
    comb = (mix[2 * hc:] * scale[2] + base[2 * hc:]).reshape(hc, hc)
    comb = np.exp(comb - comb.max(1, keepdims=True))
    comb = comb / comb.sum(1, keepdims=True) + eps
    comb = comb / (comb.sum(0, keepdims=True) + eps)
    for _ in range(iters - 1):
        comb = comb / (comb.sum(1, keepdims=True) + eps)
        comb = comb / (comb.sum(0, keepdims=True) + eps)
    return pre, post, comb


def silu(x):
    return x / (1 + np.exp(-x))


class Ref:
    """The model's state and one step of it. `cfg` holds the sizes under the
    names of DeepSeek's config; `engram_rows(ids) -> [n, head_dim]` fetches
    rows of the n-gram table."""

    def __init__(self, cfg: dict, W: dict, engram_rows=None):
        self.c, self.W, self.rows = cfg, W, engram_rows
        c = cfg
        self.L = c["n_layers"]
        self.ratio = list(c["compress_ratios"])[: self.L]
        self.kv_src = sorted(c["kv_source_layers"])
        self.ix_src = sorted(c["index_source_layers"])
        rd = c["rope_head_dim"]
        self.f_plain = rope_freqs(rd, c["rope_theta"])
        self.f_comp = rope_freqs(rd, c["compress_rope_theta"], c["original_seq_len"],
                                 c["rope_factor"], c["beta_fast"], c["beta_slow"])
        self.reset()

    def reset(self):
        c = self.c
        self.pos = 0
        self.tokens: list[int] = []
        self.win = [dict() for _ in range(self.L)]          # pos -> key
        self.ckv = {l: [] for l in self.kv_src}              # compressed keys
        self.ik = {l: [] for l in self.kv_src}               # index keys
        self.cstate = {l: ([None] * self.ratio[l], [None] * self.ratio[l])
                       for l in self.kv_src if self.ratio[l] > 1}
        self.picked = []                                     # experts, for tests

    # .................................................. hyper-connections
    def mixes(self, h, l, which):
        c, W = self.c, self.W
        flat = h.reshape(-1)
        r = 1 / np.sqrt(np.mean(flat * flat) + c["norm_eps"])
        mix = W[f"blk.{l}.hc_{which}_fn.weight"] @ flat * r
        return sinkhorn(mix, W[f"blk.{l}.hc_{which}_scale.weight"],
                        W[f"blk.{l}.hc_{which}_base.weight"], c["hc_mult"],
                        c["hc_sinkhorn_iters"], c["hc_eps"])

    # ............................................................ engram
    def engram_ids(self, k: int):
        """Row numbers for engram layer number k at the current position."""
        c = self.c
        n, heads = c["engram_max_ngram_size"], c["engram_n_heads"]
        tm = c["engram_token_map"]
        pad = tm[c["engram_pad_id"]]
        toks = []
        for s in range(n):
            p = self.pos - s
            toks.append(tm[self.tokens[p]] if p >= 0 else pad)
        mult = c["engram_multipliers"][k * n:(k + 1) * n]
        per = (n - 1) * heads
        primes = c["engram_primes"][k * per:(k + 1) * per]
        offs = c["engram_offsets"][k * per:(k + 1) * per]
        ids, rolling = [], toks[0] * mult[0]
        for i in range(1, n):
            rolling ^= toks[i] * mult[i]
            for hd in range(heads):
                j = (i - 1) * heads + hd
                ids.append(rolling % primes[j] + offs[j])
        return ids

    def engram(self, h, l):
        c, W = self.c, self.W
        k = list(c["engram_layer_ids"]).index(l)
        d, hc = c["dim"], c["hc_mult"]
        e = self.rows(self.engram_ids(k)).reshape(-1)
        kv = W[f"blk.{l}.engram_kv.weight"] @ e
        key, value = kv[: hc * d].reshape(hc, d), kv[hc * d:]
        w = W[f"blk.{l}.engram_gate.weight"]
        eps = c["norm_eps"]
        r = 1 / np.sqrt(np.mean(h * h, -1) + eps) / np.sqrt(np.mean(key * key, -1) + eps)
        dot = (h * w * key).sum(-1) * r * d ** -0.5
        g = 1 / (1 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)))
        return h + g[:, None] * value[None, :]

    # ......................................................... attention
    def attention(self, x, l):
        c, W, p = self.c, self.W, self.pos
        nh, hd = c["n_heads"], c["head_dim"]
        eps, ratio = c["norm_eps"], self.ratio[l]
        freqs = self.f_comp if ratio else self.f_plain
        P = f"blk.{l}."
        qr = rms(W[P + "attn_q_a.weight"] @ x, W[P + "attn_q_a_norm.weight"], eps)
        q = rotate((W[P + "attn_q_b.weight"] @ qr).reshape(nh, hd), p, freqs)
        kv = rms(W[P + "attn_kv.weight"] @ x, W[P + "attn_kv_a_norm.weight"], eps)
        kv = q8(rotate(kv, p, freqs))
        self.win[l][p] = kv
        keys = [self.win[l][t] for t in range(max(0, p - c["window_size"] + 1), p + 1)]

        if ratio:
            src = max(s for s in self.kv_src if s <= l)
            n_comp = (p + 1) // ratio
            latent = None
            if l in self.kv_src:
                latent = self.compress(x, l)
            if l in self.ix_src:
                self.idxs = self.index(x, qr, latent, l, src, n_comp, freqs) if n_comp else []
            if latent is not None:
                first = p + 1 - ratio
                self.ckv[l].append(q4(rotate(latent, first, freqs), 16, True))
            keys += [self.ckv[src][t] for t in self.idxs]

        K = np.array(keys)
        s = (q @ K.T) * hd ** -0.5                           # [heads, keys]
        m = s.max(1, keepdims=True)
        e = np.exp(s - m)
        den = e.sum(1, keepdims=True) + np.exp(W[P + "attn_sinks.weight"][:, None] - m)
        o = rotate((e / den) @ K, p, freqs, inverse=True)    # [heads, hd]
        g = c["o_groups"]
        o = q8(o.reshape(g, -1))
        wa = W[P + "attn_output_a.weight"].reshape(g, c["o_lora_rank"], -1)
        o = np.einsum("gd,grd->gr", o, wa).reshape(-1)
        return W[P + "attn_output_b.weight"] @ o

    def compress(self, x, l):
        c, W, p, ratio = self.c, self.W, self.pos, self.ratio[l]
        P = f"blk.{l}."
        kv = W[P + "attn_compressor_kv.weight"] @ x
        if ratio > 1:
            ks, ss = self.cstate[l]
            ks[p % ratio], ss[p % ratio] = kv, W[P + "attn_compressor_gate.weight"] @ x
            if (p + 1) % ratio:
                return None
            S = np.array(ss)
            e = np.exp(S - S.max(0, keepdims=True))
            kv = (np.array(ks) * e / e.sum(0, keepdims=True)).sum(0)
        return rms(kv, W[P + "attn_compressor_norm.weight"], c["norm_eps"])

    def index(self, x, qr, latent, l, src, n_comp, freqs):
        c, W, p, ratio = self.c, self.W, self.pos, self.ratio[l]
        P = f"blk.{l}.indexer."
        nh, hd = c["index_n_heads"], c["index_head_dim"]
        if l in self.kv_src and latent is not None:
            k = rms(W[P + "attn_k.weight"] @ latent, W[P + "k_norm.weight"], c["norm_eps"])
            self.ik[l].append(q4(rotate(k, p + 1 - ratio, freqs), 32, False))
        q = q4(rotate((W[P + "attn_q_b.weight"] @ qr).reshape(nh, hd), p, freqs), 32, False)
        w = (W[P + "proj.weight"] @ x) * (hd ** -0.5 * nh ** -0.5)
        K = np.array(self.ik[src][:n_comp])
        score = (np.maximum(q @ K.T, 0) * w[:, None]).sum(0)
        cs = c.get("candidate_source_layer", -1)
        if l == cs:
            bs, tb = c["candidate_block_size"], c["candidate_topk_blocks"]
            nb = -(-n_comp // bs)
            blk = np.full(nb, -np.inf)
            for t in range(n_comp):
                blk[t // bs] = max(blk[t // bs], score[t])
            blk[(n_comp - 1) // bs] = np.inf
            keep = np.argsort(-blk, kind="stable")[: min(tb, nb)]
            self.cand = np.zeros(n_comp, bool)
            for b in keep:
                self.cand[b * bs:(b + 1) * bs] = True
        elif 0 <= cs < l:
            score = np.where(self.cand[:n_comp], score, -np.inf)
        top = min(c["index_topk"], n_comp)
        order = np.argsort(-score, kind="stable")[:top]
        return sorted(int(t) for t in order if score[t] > -np.inf)

    # ............................................................ experts
    def expert(self, x, g, u, dn, lim, weight=1.0):
        gate, up = g @ x, u @ x
        if lim > 0:
            up, gate = np.clip(up, -lim, lim), np.minimum(gate, lim)
        return dn @ (silu(gate) * up * weight)

    def moe(self, x, l):
        c, W = self.c, self.W
        P = f"blk.{l}."
        z = W[P + "ffn_gate_inp.weight"] @ x
        sc = np.sqrt(np.logaddexp(0, z))
        k = c["n_activated_experts"]
        idx = np.argsort(-(sc + W[P + "exp_probs_b.bias"]), kind="stable")[:k]
        w = sc[idx]
        if k > 1:
            w = w / (w.sum() + 1e-20)
        w = w * c["route_scale"]
        self.picked.append(sorted(int(i) for i in idx))
        lim = c["swiglu_limit"]
        y = np.zeros_like(x)
        for i, wi in zip(idx, w):
            y += self.expert(x, W[P + "ffn_gate_exps.weight"][i], W[P + "ffn_up_exps.weight"][i],
                             W[P + "ffn_down_exps.weight"][i], lim, wi)
        return y + self.expert(x, W[P + "ffn_gate_shexp.weight"], W[P + "ffn_up_shexp.weight"],
                               W[P + "ffn_down_shexp.weight"], lim)

    # ............................................................... step
    def step(self, token: int) -> np.ndarray:
        c, W = self.c, self.W
        hc, eps = c["hc_mult"], c["norm_eps"]
        self.tokens.append(int(token))
        h = np.tile(W["token_embd.weight"][token], (hc, 1))
        pre = np.zeros(hc)
        pre[0] = 1.0
        for l in range(self.L):
            if l in c.get("engram_layer_ids", ()):
                h = self.engram(h, l)
            P = f"blk.{l}."
            a_pre, a_post, a_comb = self.mixes(h, l, "attn")
            x = rms((pre[:, None] * h).sum(0), W[P + "attn_norm.weight"], eps)
            x = self.attention(x, l)
            h = a_post[:, None] * x[None, :] + a_comb.T @ h
            f_pre, f_post, f_comb = self.mixes(h, l, "ffn")
            x = rms((a_pre[:, None] * h).sum(0), W[P + "ffn_norm.weight"], eps)
            x = self.moe(x, l)
            h = f_post[:, None] * x[None, :] + f_comb.T @ h
            pre = f_pre
        x = rms((pre[:, None] * h).sum(0), W["output_norm.weight"], eps)
        self.pos += 1
        return W["output.weight"] @ x
