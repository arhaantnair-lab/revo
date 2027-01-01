"""DeepSeek V4.1 (Flash): a model built to keep very little per token.

What is different from the other architectures here, and why it gets a class
of its own instead of a branch in FastModel:

- Four copies of the state ("hyper-connections"). Each sublayer reads a
  weighted sum of them and writes back through a small mixing matrix that is
  worked out from the state itself.
- Attention sees the last 128 tokens as they are, and older text only
  through *compressed* keys: one per two tokens (layers 2-19) or one per
  token (20-39), made by four layers and shared by the layers after each.
  A small "indexer" picks the 512 compressed positions a token looks at, so
  a token's attention costs the same at 1,000 tokens and at 1,000,000.
  Key and value are the same vector, kept rounded to 8-bit or 4-bit floats.
- Two layers add a row-lookup from a table of 768 million rows, chosen by
  hashing the last 2, 3 and 4 tokens ("engram"). The table is 110-390 GB and
  is never loaded: a token reads 48 rows of it straight from the drive.
- Mixture of experts: 384 a layer, 6 used, square root of softplus as the
  score, limits on the activations. The experts are read from the drive into
  a fixed number of slots when the file is bigger than the RAM limit.

Layers are run from here, one matrix at a time through the compiled kernels;
the parts in between that are too slow in Python are in the core
(rc_ds_mix, rc_ds_round, rc_ds_experts). tests/ds41_ref.py is the same model
in float64, written from DeepSeek's published code.

Not built: the picture encoder, the draft head ("dspark"), reading a prompt
several tokens at a time, the GPU. Rounding a layer's input to 8 bits before
each matrix, as the reference does, is left to the kernels' own rounding.
"""
from __future__ import annotations

import ctypes
import math
import os
import re
import time
from pathlib import Path
from typing import Optional

import numpy as np

from . import corelib
from .fast import Unsupported, _Experts, _Mat, _Rows
from .gguf_file import GGUFFile
from .model import ModelConfig
from .quants import dequantize
from .tokenizer import Tokenizer

ARCH = "deepseek41"
TABLE = "per_layer_token_embd.weight"
RING = 1024           # keys kept per layer: the window, and room to go back
SNAPS_KEPT = 8
BATCH_TAIL = 4
MULTI_MAX = 8         # tokens to one pass when the later ones are guesses
PROMPT_BATCH = 8      # tokens to one pass while a prompt is read
_EXPERT = re.compile(r"\.ffn_(gate|up|down)_exps\.weight$")

_LAYER = ("attn_kv", "attn_output_a", "attn_output_b", "attn_q_a", "attn_q_b",
          "ffn_down_exps", "ffn_down_shexp", "ffn_gate_exps", "ffn_gate_inp",
          "ffn_gate_shexp", "ffn_up_exps", "ffn_up_shexp", "attn_kv_a_norm",
          "attn_norm", "attn_q_a_norm", "attn_sinks", "ffn_norm", "hc_attn_base",
          "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale")
_KEYS = ("block_count", "embedding_length", "attention.head_count",
         "attention.key_length", "rope.dimension_count", "attention.q_lora_rank",
         "attention.sliding_window", "expert_count", "expert_used_count",
         "attention.output_group_count", "attention.output_lora_rank",
         "attention.compress_ratios", "hyper_connection.count")


def _ints(v) -> list[int]:
    return [int(x) for x in (v or [])]


def attach_table(g) -> bool:
    """Some builds keep the n-gram table in a file of its own beside the
    model ("...-Engram-IQ4_NL.gguf", or the last file of the full model's
    set, which is the same table). Find it: REVO_PLE names it, else any other
    GGUF file in the model's folder that holds it."""
    if g.has(TABLE):
        return True
    if not _ints(g.kv("ple.layers")):
        return False
    rows = sum(_ints(g.kv("ple.head_vocab_sizes")))

    def fits(p) -> bool:
        if not g.add_file(p, TABLE):
            return False
        if rows and int(g.info(TABLE).shape[0]) != rows:
            del g.tensors[TABLE]         # a table for another model
            return False
        return True

    named = os.environ.get("REVO_PLE", "")
    if named and fits(Path(named)):
        return True
    mine = {str(p.resolve()) for p in g.paths}
    try:
        others = [p for p in g.path.parent.glob("*.gguf") if str(p.resolve()) not in mine]
        others.sort(key=lambda p: (not re.search(r"engram|ple|table", p.name, re.I),
                                   -p.stat().st_size))
    except OSError:
        others = []
    return any(fits(p) for p in others)


def why_not(g) -> str:
    """Why this file cannot be run ("" when it can): header only."""
    attach_table(g)
    for k in _KEYS:
        if g.kv(k) is None:
            return f"the file does not say its {k}"
    L = int(g.kv("block_count"))
    E = int(g.kv("embedding_length"))
    hd, nh = int(g.kv("attention.key_length")), int(g.kv("attention.head_count"))
    if int(g.kv("attention.head_count_kv", 1) or 1) != 1:
        return "more than one key per position is not implemented"
    if int(g.kv("expert_gating_func", 4) or 4) != 4:
        return "this file scores its experts in a way that is not implemented"
    if int(g.kv("expert_shared_count", 1) or 1) != 1:
        return "more than one shared expert is not implemented"
    ratios = _ints(g.kv("attention.compress_ratios"))[:L]
    kv_src = _ints(g.kv("attention.kv_source_layers"))
    ix_src = _ints(g.kv("attention.indexer.source_layers"))
    if len(ratios) < L:
        return "the file gives fewer compression ratios than layers"
    for l in range(L):
        p = f"blk.{l}."
        for nm in _LAYER:
            ext = ".bias" if nm.startswith("exp_probs") else ".weight"
            if not g.has(p + nm + ext):
                return f"the file has no {p}{nm}{ext}"
        want = {"attn_q_a": (int(g.kv("attention.q_lora_rank")), E),
                "attn_q_b": (nh * hd, int(g.kv("attention.q_lora_rank"))),
                "attn_kv": (hd, E),
                "attn_output_b": (E, int(g.kv("attention.output_group_count"))
                                  * int(g.kv("attention.output_lora_rank"))),
                "hc_attn_fn": None}
        for nm, shape in want.items():
            got = tuple(int(x) for x in g.info(p + nm + ".weight").shape)
            if shape is not None and got != shape:
                return f"{p}{nm} has shape {got}, not {shape}"
        for nm in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            t = g.info(p + nm + ".weight").ggml_type
            if t not in corelib.ALL_TYPES and t not in (0, 1, 30):
                return f"{p}{nm} is stored in a format with no kernel (type {t})"
        if ratios[l]:
            if not any(s <= l and ratios[s] == ratios[l] for s in kv_src):
                return f"layer {l} has no layer before it that makes its compressed keys"
            if not any(s <= l for s in ix_src):
                return f"layer {l} has no indexer before it"
        if l in kv_src:
            for nm in ("attn_compressor_kv", "attn_compressor_norm", "indexer.attn_k",
                       "indexer.k_norm") + (("attn_compressor_gate",) if ratios[l] > 1 else ()):
                if not g.has(p + nm + ".weight"):
                    return f"the file has no {p}{nm}.weight"
        if l in ix_src:
            for nm in ("indexer.attn_q_b", "indexer.proj"):
                if not g.has(p + nm + ".weight"):
                    return f"the file has no {p}{nm}.weight"
    eng = _ints(g.kv("ple.layers"))
    if eng:
        if not g.has(TABLE):
            return ("the n-gram table is missing: it is the last of the model's files, "
                    "or a file of its own (...Engram....gguf) to put in the same folder")
        n, heads = int(g.kv("ple.ngram_size", 0) or 0), int(g.kv("ple.heads_per_ngram", 0) or 0)
        per = (n - 1) * heads
        if len(_ints(g.kv("ple.layer_multipliers"))) != len(eng) * n or \
                len(_ints(g.kv("ple.head_offsets"))) != len(eng) * per or \
                len(_ints(g.kv("ple.head_vocab_sizes"))) != len(eng) * per:
            return "the n-gram table's hashing is not described as expected"
        if not g.kv("engram.token_map"):
            return "the file has no token map for the n-gram table"
        for l in eng:
            for nm in ("engram_kv", "engram_gate"):
                if not g.has(f"blk.{l}.{nm}.weight"):
                    return f"the file has no blk.{l}.{nm}.weight"
    for nm in ("token_embd.weight", "output.weight", "output_norm.weight"):
        if not g.has(nm):
            return f"the file has no {nm}"
    return ""


def _rope_freqs(dim, base, original=0, factor=1.0, beta_fast=32.0, beta_slow=1.0):
    f = (1.0 / base ** (np.arange(0, dim, 2, dtype=np.float32) / dim)).astype(np.float32)
    f = f.astype(np.float64)
    if original > 0:
        def cd(rot):
            return dim * math.log(original / (rot * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(cd(beta_fast)), 0)
        high = min(math.ceil(cd(beta_slow)), dim - 1)
        ramp = np.clip((np.arange(dim // 2) - low) / max(high - low, 1e-3), 0, 1)
        f = f / factor * ramp + f * (1 - ramp)
    return f


def _mul(M, X: np.ndarray) -> np.ndarray:
    """M.mul(X). A matrix kept as plain floats goes a row at a time: several
    rows at once come out different in the last bit, and what this model
    keeps is rounded to 4 bits, where a last bit can change the result. (The
    packed formats give the same bits either way.)"""
    if M.dense is not None and len(X) > 1:
        return np.concatenate([M.mul(X[i:i + 1]) for i in range(len(X))], axis=0)
    return M.mul(X)


class Ds41Model:
    """A loaded DeepSeek V4.1, with the surface the engine uses of FastModel."""

    compiled = True
    on_gpu = False
    cache_in_file = False
    gpt_oss = False
    is_moe = True
    keep_cache_files = False

    def __init__(self, path: str | Path, *, n_ctx: int = 4096, on_progress=None,
                 n_threads: int = 0, ram_cap_gb: float = 0.0, device: str = "",
                 experts_used: int = 0, **_):
        lib = corelib.load()
        if lib is None:
            raise Unsupported(corelib.error())
        self.lib = lib
        self.file = g = GGUFFile(path)
        if g.arch != ARCH:
            raise Unsupported(f"architecture {g.arch!r} is not DeepSeek V4.1")
        why = why_not(g)
        if why:
            raise Unsupported(why)
        self.cfg = c = ModelConfig(g)
        self.tok = Tokenizer.from_gguf(g)
        if not c.n_vocab:
            c.n_vocab = self.tok.n_vocab
        self.device_wanted = device
        self.gpu_note = "DeepSeek V4.1 is not on the GPU yet"
        self.draft_notes: list[str] = []
        self.draft_note = ""
        self._drafter = None
        self._multi = None
        self._used = [0]
        self.batch = max(1, int(os.environ.get("REVO_DS_BATCH", PROMPT_BATCH)))
        if n_threads <= 0:
            n_threads = os.cpu_count() or 4
        lib.rc_set_threads(int(n_threads))
        self.blas_threads = int(n_threads)

        k = lambda key, d=0: g.kv(key, d)
        self.L, self.E = c.n_layer, c.hidden
        self.nh, self.hd = int(k("attention.head_count")), int(k("attention.key_length"))
        self.rd = int(k("rope.dimension_count"))
        self.W = int(k("attention.sliding_window"))
        self.R = max(RING, 2 * self.W)
        self.hc = int(k("hyper_connection.count"))
        self.hc_iters = int(k("hyper_connection.sinkhorn_iterations", 20) or 20)
        self.hc_eps = float(k("hyper_connection.epsilon", 1e-6) or 1e-6)
        self.eps = float(k("attention.layer_norm_rms_epsilon", 1e-20) or 1e-20)
        self.groups = int(k("attention.output_group_count"))
        self.o_rank = int(k("attention.output_lora_rank"))
        self.ratio = _ints(k("attention.compress_ratios"))[:self.L]
        self.kv_src = sorted(_ints(k("attention.kv_source_layers")))
        self.ix_src = sorted(_ints(k("attention.indexer.source_layers")))
        self.ix_nh = int(k("attention.indexer.head_count", 0) or 0)
        self.ix_hd = int(k("attention.indexer.key_length", 0) or 0)
        self.ix_topk = int(k("attention.indexer.top_k", 0) or 0)
        self.cand_src = int(k("attention.indexer.candidate_source_layer", -1))
        self.cand_blocks = int(k("attention.indexer.candidate_top_k_blocks", 0) or 0)
        self.cand_size = int(k("attention.indexer.candidate_block_size", 0) or 0)
        self.n_expert = int(k("expert_count"))
        self.n_used = int(k("expert_used_count"))
        self.w_scale = float(k("expert_weights_scale", 1.0) or 1.0)
        self.w_norm = bool(k("expert_weights_norm", True))
        lim = lambda key: [float(x) for x in (k(key, None) or [0.0] * self.L)]
        self.lim_exp, self.lim_sh = lim("swiglu_clamp_exp"), lim("swiglu_clamp_shexp")
        self.f_plain = _rope_freqs(self.rd, float(k("rope.freq_base", 10000.0)))
        self.f_comp = _rope_freqs(
            self.rd, float(k("attention.compress_rope_freq_base", 160000.0)),
            int(k("rope.scaling.original_context_length", 0) or 0),
            float(k("rope.scaling.factor", 1.0) or 1.0),
            float(k("rope.scaling.yarn_beta_fast", 32.0) or 32.0),
            float(k("rope.scaling.yarn_beta_slow", 1.0) or 1.0))
        self.n_ctx = min(int(n_ctx), max(512, c.n_ctx_train))

        # ---- the n-gram table ----
        self.eng_layers = _ints(k("ple.layers"))
        if self.eng_layers:
            self.eng_n = int(k("ple.ngram_size"))
            self.eng_heads = int(k("ple.heads_per_ngram"))
            self.eng_mult = _ints(k("ple.layer_multipliers"))
            self.eng_off = _ints(k("ple.head_offsets"))
            self.eng_prime = _ints(k("ple.head_vocab_sizes"))
            self.eng_map = np.asarray(k("engram.token_map"), dtype=np.int64)
            self.eng_pad = int(self.eng_map[int(k("engram.pad_token_id", 2))])

        # ---- what stays on the drive ----
        cap = float(ram_cap_gb or 0.0)
        exp_names = {n for n in g.tensors if _EXPERT.search(n)}
        idle = {n for n in g.tensors if n == TABLE or n.endswith("exp_probs_b_vl.bias")
                or (n.startswith("blk.") and int(n.split(".")[1]) >= self.L)}
        packed = all(g.info(n).ggml_type in corelib.ALL_TYPES for n in exp_names)
        force = os.environ.get("REVO_EXPERT_CACHE", "")
        model_bytes = g.total_bytes() - sum(g.info(n).nbytes for n in idle)
        self.xc_on = packed and force != "0" and (
            force == "1" or (cap > 0 and model_bytes > cap * (1 << 30)))
        self._xc_ids: dict[str, int] = {}
        self.xc_unmapped = False
        if self.xc_on:
            def read(path_, off, arr):
                if lib.rc_xc_load(self._xc_file(path_), int(off), arr.ctypes.data,
                                  arr.nbytes) != 0:
                    raise OSError(f"could not read {path_}")
            self.xc_unmapped = g.to_ram(exp_names | idle, read)

        # ---- weights ----
        def f32(name):
            t = g.info(name)
            return np.ascontiguousarray(
                dequantize(g.raw(name), t.ggml_type, t.shape), dtype=np.float32)
        self._f32 = f32
        self.embd = _Mat(lib, g, "token_embd.weight")
        self.out = _Mat(lib, g, "output.weight")
        self.out_norm = f32("output_norm.weight").reshape(-1)
        self.layers: list[dict] = []
        self._exp = []
        for l in range(self.L):
            p = f"blk.{l}."
            y: dict = {}
            for nm in ("attn_q_a", "attn_q_b", "attn_kv", "attn_output_b",
                       "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
                y[nm] = _Mat(lib, g, p + nm + ".weight")
            oa = _Mat(lib, g, p + "attn_output_a.weight")
            y["out_a"] = [oa.rows_part(i * self.o_rank, self.o_rank) for i in range(self.groups)]
            y["_oa"] = oa
            for nm in ("attn_norm", "ffn_norm", "attn_q_a_norm", "attn_kv_a_norm", "attn_sinks",
                       "hc_attn_base", "hc_attn_scale", "hc_ffn_base", "hc_ffn_scale"):
                y[nm] = f32(p + nm + ".weight").reshape(-1)
            for nm in ("hc_attn_fn", "hc_ffn_fn"):
                y[nm] = f32(p + nm + ".weight").reshape((2 + self.hc) * self.hc, self.hc * self.E)
            if l in self.kv_src:
                y["c_kv"] = _Mat(lib, g, p + "attn_compressor_kv.weight")
                y["c_norm"] = f32(p + "attn_compressor_norm.weight").reshape(-1)
                if self.ratio[l] > 1:
                    y["c_gate"] = _Mat(lib, g, p + "attn_compressor_gate.weight")
                y["i_k"] = _Mat(lib, g, p + "indexer.attn_k.weight")
                y["i_knorm"] = f32(p + "indexer.k_norm.weight").reshape(-1)
            if l in self.ix_src:
                y["i_q"] = _Mat(lib, g, p + "indexer.attn_q_b.weight")
                y["i_proj"] = _Mat(lib, g, p + "indexer.proj.weight")
            if l in self.eng_layers:
                y["e_kv"] = _Mat(lib, g, p + "engram_kv.weight")
                y["e_gate"] = f32(p + "engram_gate.weight").reshape(self.hc, self.E)
            e = _Experts(lib, g, p, self.E)
            if e.probs_b is None:
                e.probs_b = np.zeros(e.n_expert, np.float32)
            y["exp"] = e
            y["src"] = max((s for s in self.kv_src if s <= l), default=-1) if self.ratio[l] else -1
            y["freqs"] = self.f_comp if self.ratio[l] else self.f_plain
            self._exp.append(e)
            self.layers.append(y)
        self.n_ff = self._exp[0].n_ff
        self.table = _Rows(lib, g, TABLE, self._xc_file) if self.eng_layers else None

        # ---- a fixed amount of memory for the experts ----
        self.xc_slots, self.xc_gb, self.xc_note = 0, 0.0, ""
        self._xc: list = []
        if self.xc_on:
            self._make_expert_cache(cap, model_bytes)
        self.look = os.environ.get("REVO_LOOK", "") != "0"
        self.look_extra = max(2, self.n_used // 4)

        self.resident_bytes = model_bytes if not self.xc_on else int(
            model_bytes - sum(w[2] * e.n_expert for e in self._exp for w in e.where)
            + self.xc_gb * (1 << 30))
        self.prof = {k_: 0.0 for k_ in ("mix", "attn", "index", "experts", "shared",
                                        "engram", "out", "ahead")}
        self.tokens_run = self.experts_run = 0
        self._drafter = None
        self.reset(alloc=True)

    # -- files and the expert cache -------------------------------------------
    def _xc_file(self, path) -> int:
        key = str(path)
        if key not in self._xc_ids:
            self.lib.rc_xc_set_direct(
                0 if os.environ.get("REVO_IO", "") == "buffered" else 1)
            fid = self.lib.rc_xc_open(key.encode("utf-8"))
            if fid < 0:
                raise OSError(f"could not open {path}")
            self._xc_ids[key] = fid
        return self._xc_ids[key]

    def _make_expert_cache(self, cap: float, model_bytes: int) -> None:
        """Slots for experts: what is left of the limit after the parts every
        token uses, the same number for every layer. Layers whose experts
        are the same size share their slots, so a slot goes to whichever of
        them needs it."""
        exps = self._exp
        size = lambda e: tuple(w[2] for w in e.where)
        expert_bytes = sum(sum(size(e)) * e.n_expert for e in exps)
        per_slot = sum(sum(size(e)) for e in exps)            # one slot in every layer
        always = model_bytes - expert_bytes
        room = cap * (1 << 30) - always - (1 << 30)
        least = min(2 * self.n_used, self.n_expert)
        slots = int(room // per_slot) if room > 0 else 0
        if slots < least:
            self.xc_note = (
                f"a {cap:g} GB limit is below what this model needs at the least "
                f"({(always + least * per_slot) / (1 << 30) + 1:.0f} GB: "
                f"{always / (1 << 30):.0f} GB that every token uses plus {least} "
                f"experts a layer); using that")
            slots = least
        self.xc_slots = slots = min(slots, self.n_expert)
        self.xc_gb = slots * per_slot / (1 << 30)
        pool = slots < self.n_expert and os.environ.get("REVO_XC_POOL", "1") != "0"
        first: dict[tuple, object] = {}
        count: dict[tuple, int] = {}
        for e in exps:
            count[size(e)] = count.get(size(e), 0) + 1
        for l, e in enumerate(exps):
            ids = (ctypes.c_int32 * 3)(*[self._xc_file(w[0]) for w in e.where])
            offs = (ctypes.c_int64 * 3)(*[w[1] for w in e.where])
            szs = (ctypes.c_int64 * 3)(*size(e))
            if not pool or count[size(e)] == 1:
                xc = self.lib.rc_xc_new(e.n_expert, slots, ids, offs, szs)
            elif size(e) not in first:
                xc = first[size(e)] = self.lib.rc_xc_new_pool(
                    e.n_expert, slots * count[size(e)], ids, offs, szs)
            else:
                xc = self.lib.rc_xc_new_shared(first[size(e)], e.n_expert, ids, offs, szs)
            if not xc:
                raise MemoryError("could not set up the expert cache")
            self._xc.append(xc)
            self.layers[l]["xc"] = xc
        # pools are freed first-made first: keep that order
        self._xc_pooled = pool

    def hot_experts(self) -> list[list[int]]:
        out = []
        cap = max(self.xc_slots * self.L, 1)
        buf = (ctypes.c_int32 * cap)()
        for x in self._xc:
            n = self.lib.rc_xc_held(x, buf, cap)
            out.append([int(buf[i]) for i in range(n)])
        return out

    def warm(self, hot) -> None:
        if not self._xc or not isinstance(hot, list) or len(hot) != len(self._xc):
            return
        pending = ctypes.c_int32(0)
        for x, h in zip(self._xc, hot):
            part = [int(e) for e in h][:self.xc_slots]
            if part:
                arr = (ctypes.c_int32 * len(part))(*part)
                self.lib.rc_xc_warm(x, arr, len(part), ctypes.byref(pending))

    def expert_cache_stats(self) -> tuple[int, int]:
        h, m = ctypes.c_uint64(0), ctypes.c_uint64(0)
        hits = misses = 0
        for x in self._xc:
            self.lib.rc_xc_stats(x, ctypes.byref(h), ctypes.byref(m))
            hits += h.value
            misses += m.value
        return hits, misses

    def expert_io_stats(self) -> dict:
        sec, by = ctypes.c_double(0), ctypes.c_int64(0)
        self.lib.rc_xc_io(ctypes.byref(sec), ctypes.byref(by), 0)
        hits, misses = self.expert_cache_stats()
        return {"wait_seconds": sec.value, "waited_bytes": by.value,
                "hits": hits, "misses": misses}

    # -- state ------------------------------------------------------------------
    def reset(self, alloc: bool = False) -> None:
        if alloc:
            self.win = np.zeros((self.L, self.R, self.hd), np.float32)
            self.ckv, self.ik, self.craw, self.cscore = {}, {}, {}, {}
            for s in self.kv_src:
                n = self.n_ctx // self.ratio[s] + 1
                self.ckv[s] = np.zeros((n, self.hd), np.float32)     # costs RAM only where written
                self.ik[s] = np.zeros((n, self.ix_hd), np.float32)
                if self.ratio[s] > 1:
                    self.craw[s] = np.zeros((self.R, self.hd), np.float32)
                    self.cscore[s] = np.zeros((self.R, self.hd), np.float32)
        self.pos = 0
        self._multi = None
        if getattr(self, "_drafter", None) is not None:
            self._drafter.reset()
        self._from = 0                    # the ring is right for positions from here on
        self._ctok: list[int] = []        # tokens, as the n-gram table numbers them
        self._snaps: dict[int, tuple] = {}
        self._idx = np.zeros(0, np.int64)
        self._cand = None

    def snapshot(self) -> None:
        """A copy of what going back to here needs: each layer's last keys."""
        p = self.pos
        lo = max(self._from, p - self.W)
        slots = np.arange(lo, p) % self.R
        self._snaps[p] = (lo, self.win[:, slots].copy(),
                          {s: (self.craw[s][slots].copy(), self.cscore[s][slots].copy())
                           for s in self.craw})
        for old in sorted(self._snaps)[:-SNAPS_KEPT]:
            del self._snaps[old]

    def truncate(self, n: int) -> int:
        """Forget everything after the first n tokens. Returns how many are
        kept: fewer than n when the keys of the tokens just before n have
        been written over, in which case it goes back to a copy."""
        n = max(0, min(int(n), self.pos))
        self._multi = None
        if n == self.pos:
            return n
        if max(0, n - self.W) < self._from:
            at = max((p for p in self._snaps if p <= n), default=0)
            if at > 0:
                lo, win, raw = self._snaps[at]
                slots = np.arange(lo, at) % self.R
                self.win[:, slots] = win
                for s, (a, b) in raw.items():
                    self.craw[s][slots], self.cscore[s][slots] = a, b
                self._from = lo
            else:
                self._from = 0
            n = at
        self._snaps = {p: v for p, v in self._snaps.items() if p <= n}
        self.pos = n
        del self._ctok[n:]
        if self._drafter is not None:
            self._drafter.truncate(n)
        return n

    def max_window(self) -> int:
        return max(512, self.cfg.n_ctx_train)

    def cache_bytes_per_token(self) -> int:
        return int(sum((self.hd + self.ix_hd) * 4 / self.ratio[s] for s in self.kv_src))

    @property
    def kv_bytes_per_token(self) -> int:
        return self.cache_bytes_per_token()

    def recache(self, n_ctx: int, folder=None) -> int:
        if folder is not None:
            raise Unsupported("DeepSeek V4.1 keeps its conversation in memory "
                              "(it is about 6 KB a token)")
        n_ctx = min(int(n_ctx), self.max_window())
        if n_ctx <= self.pos:
            raise ValueError("the conversation is longer than that window")
        self.n_ctx = n_ctx
        for s in self.kv_src:
            n = n_ctx // self.ratio[s] + 1
            for d in (self.ckv, self.ik):
                new = np.zeros((n, d[s].shape[1]), np.float32)
                keep = min(n, self.pos // self.ratio[s] + 1, len(d[s]))
                new[:keep] = d[s][:keep]
                d[s] = new
        return n_ctx

    def flush_cache(self) -> None:
        pass

    def attach_cache(self, folder, pos: int) -> bool:
        return False

    def save_state(self, path, tokens) -> int:
        raise Unsupported("saving a conversation is not built for DeepSeek V4.1")

    def load_state(self, path):
        raise Unsupported("saving a conversation is not built for DeepSeek V4.1")

    def hidden_last(self, token_ids):
        raise Unsupported("DeepSeek V4.1 gives no embeddings here")

    # -- the pieces ---------------------------------------------------------------
    def _rms(self, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32, copy=False)
        r = 1.0 / math.sqrt(float(np.dot(x, x)) / x.size + self.eps)
        return (x * np.float32(r) * w).astype(np.float32, copy=False)

    def _rot(self, v: np.ndarray, pos: int, freqs, inverse: bool = False) -> None:
        """Rotate the last rd values of each row of v, in place."""
        a = pos * freqs
        c, s = np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)
        if inverse:
            s = -s
        t = v[..., -self.rd:]
        x, y = t[..., 0::2].copy(), t[..., 1::2].copy()
        t[..., 0::2] = x * c - y * s
        t[..., 1::2] = x * s + y * c

    def _round(self, x: np.ndarray, group: int, bits: int, scale8: bool = False) -> None:
        self.lib.rc_ds_round(x.ctypes.data, x.size, group, bits, 1 if scale8 else 0)

    def _mix(self, y: dict, which: str, h: np.ndarray):
        pre = np.empty(self.hc, np.float32)
        post = np.empty(self.hc, np.float32)
        comb = np.empty((self.hc, self.hc), np.float32)
        fn = y[f"hc_{which}_fn"]
        rc = self.lib.rc_ds_mix(fn.ctypes.data, h.ctypes.data, self.hc, self.E,
                                y[f"hc_{which}_scale"].ctypes.data,
                                y[f"hc_{which}_base"].ctypes.data, self.hc_iters,
                                self.hc_eps, self.eps, pre.ctypes.data, post.ctypes.data,
                                comb.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"rc_ds_mix failed: {rc}")
        return pre, post, comb

    def _engram_rows(self, k: int) -> list[int]:
        n, heads, p = self.eng_n, self.eng_heads, self.pos
        toks = [self._ctok[p - s] if p - s >= 0 else self.eng_pad for s in range(n)]
        mult = self.eng_mult[k * n:(k + 1) * n]
        per = (n - 1) * heads
        prime = self.eng_prime[k * per:(k + 1) * per]
        off = self.eng_off[k * per:(k + 1) * per]
        rows, rolling = [], toks[0] * mult[0]
        for i in range(1, n):
            rolling ^= toks[i] * mult[i]
            for hd in range(heads):
                j = (i - 1) * heads + hd
                rows.append(rolling % prime[j] + off[j])
        return rows

    def _engram(self, y: dict, l: int, h: np.ndarray) -> np.ndarray:
        k = self.eng_layers.index(l)
        e = self.table.get(self._engram_rows(k)).reshape(1, -1)
        kv = _mul(y["e_kv"], e)[0]
        key = kv[: self.hc * self.E].reshape(self.hc, self.E)
        value = kv[self.hc * self.E:]
        r = 1.0 / np.sqrt((h * h).mean(-1) + self.eps) / np.sqrt((key * key).mean(-1) + self.eps)
        dot = (h * y["e_gate"] * key).sum(-1) * r * self.E ** -0.5
        g = 1.0 / (1.0 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(dot), 1e-6)), dot)))
        return np.ascontiguousarray(h + g[:, None].astype(np.float32) * value[None, :])

    def _compress(self, y: dict, l: int, kv: np.ndarray, gate) -> Optional[np.ndarray]:
        """kv, gate: this token's rows of the compressor's two matrices."""
        p, ratio = self.pos, self.ratio[l]
        if ratio > 1:
            self.craw[l][p % self.R] = kv
            self.cscore[l][p % self.R] = gate
            if (p + 1) % ratio:
                return None
            slots = np.arange(p + 1 - ratio, p + 1) % self.R
            S = self.cscore[l][slots]
            e = np.exp(S - S.max(0, keepdims=True))
            kv = (self.craw[l][slots] * e / e.sum(0, keepdims=True)).sum(0)
        return self._rms(kv, y["c_norm"])

    def _index(self, y: dict, l: int, iq, iw, latent, n_comp: int) -> np.ndarray:
        """iq, iw: this token's rows of the indexer's query and weight matrices."""
        p, ratio, src = self.pos, self.ratio[l], y["src"]
        if l in self.kv_src and latent is not None:
            k = self._rms(self.layers[l]["i_k"].mul(latent[None])[0], y["i_knorm"])
            k = np.ascontiguousarray(k)
            self._rot(k, p + 1 - ratio, y["freqs"])
            self._round(k, 32, 4)
            self.ik[l][n_comp - 1] = k
        q = np.ascontiguousarray(iq.reshape(self.ix_nh, self.ix_hd))
        self._rot(q, p, y["freqs"])
        self._round(q, 32, 4)
        w = iw * np.float32(self.ix_hd ** -0.5 * self.ix_nh ** -0.5)
        K = self.ik[src][:n_comp]
        score = w @ np.maximum(q @ K.T, 0.0)
        if l == self.cand_src and self.cand_size:
            bs = self.cand_size
            nb = -(-n_comp // bs)
            pad = np.full(nb * bs, -np.inf, np.float32)
            pad[:n_comp] = score
            blk = pad.reshape(nb, bs).max(1)
            blk[(n_comp - 1) // bs] = np.inf
            if nb > self.cand_blocks:
                keep = np.argsort(-blk, kind="stable")[: self.cand_blocks]
                mask = np.zeros(nb, bool)
                mask[keep] = True
                self._cand = np.repeat(mask, bs)[:n_comp]
            else:
                self._cand = None
        elif 0 <= self.cand_src < l and self._cand is not None:
            score = np.where(self._cand[:n_comp], score, -np.inf)
        if n_comp > self.ix_topk:
            # the best top_k; of equal scores (many are exactly 0) the earlier
            kth = np.partition(score, n_comp - self.ix_topk)[n_comp - self.ix_topk]
            above = np.nonzero(score > kth)[0]
            if kth > -np.inf and len(above) < self.ix_topk:
                level = np.nonzero(score == kth)[0][: self.ix_topk - len(above)]
                return np.sort(np.concatenate([above, level]))
            return above
        return np.nonzero(score > -np.inf)[0]

    def _attention(self, y: dict, l: int, X: np.ndarray) -> np.ndarray:
        """X [B, E]: the tokens at positions pos .. pos+B-1. Each matrix is
        gone through once for all of them; what a token keeps and looks at
        is then done token by token, in order, so that a later one sees the
        keys of the earlier ones."""
        p0, ratio, freqs, B = self.pos, self.ratio[l], y["freqs"], len(X)
        t0 = time.perf_counter()
        QR = _mul(y["attn_q_a"], X)
        for i in range(B):
            QR[i] = self._rms(QR[i], y["attn_q_a_norm"])
        Q = np.ascontiguousarray(_mul(y["attn_q_b"], QR)).reshape(B, self.nh, self.hd)
        KV = _mul(y["attn_kv"], X)
        makes = bool(ratio) and l in self.kv_src
        CK = _mul(y["c_kv"], X) if makes else None
        CG = _mul(y["c_gate"], X) if makes and ratio > 1 else None
        looks = bool(ratio) and l in self.ix_src
        IQ = _mul(y["i_q"], QR) if looks else None
        IW = _mul(y["i_proj"], X) if looks else None
        O = np.empty((B, self.nh, self.hd), np.float32)
        try:
            for i in range(B):
                self.pos = p = p0 + i
                self._idx, self._cand = self._tok_idx[i], self._tok_cand[i]
                q = Q[i]
                self._rot(q, p, freqs)
                kv = np.ascontiguousarray(self._rms(KV[i], y["attn_kv_a_norm"]))
                self._rot(kv, p, freqs)
                self._round(kv, 32, 8)
                self.win[l, p % self.R] = kv
                K = self.win[l, np.arange(max(0, p - self.W + 1), p + 1) % self.R]
                if ratio:
                    src, n_comp = y["src"], (p + 1) // ratio
                    latent = (self._compress(y, l, CK[i], CG[i] if CG is not None else None)
                              if makes else None)
                    if looks:
                        t1 = time.perf_counter()
                        self._idx = (self._index(y, l, IQ[i], IW[i], latent, n_comp)
                                     if n_comp else np.zeros(0, np.int64))
                        self.prof["index"] += time.perf_counter() - t1
                    if latent is not None:
                        latent = np.ascontiguousarray(latent)
                        self._rot(latent, p + 1 - ratio, freqs)
                        self._round(latent, 16, 4, scale8=True)
                        self.ckv[l][n_comp - 1] = latent
                    if len(self._idx):
                        K = np.concatenate([K, self.ckv[src][self._idx]], 0)
                K = np.ascontiguousarray(K, dtype=np.float32)
                o = O[i]
                self.lib.rc_ds_attn(q.ctypes.data, K.ctypes.data, len(K), self.nh, self.hd,
                                    self.hd ** -0.5, y["attn_sinks"].ctypes.data,
                                    o.ctypes.data)
                self._rot(o, p, freqs, inverse=True)
                self._round(o, 32, 8)
                self._tok_idx[i], self._tok_cand[i] = self._idx, self._cand
        finally:
            self.pos = p0
        O = O.reshape(B, self.groups, -1)
        Z = np.concatenate([_mul(y["out_a"][g], np.ascontiguousarray(O[:, g]))
                            for g in range(self.groups)], axis=1)
        out = _mul(y["attn_output_b"], np.ascontiguousarray(Z))
        self.prof["attn"] += time.perf_counter() - t0
        return out

    def _route(self, y: dict, x: np.ndarray, extra: int = 0):
        e = y["exp"]
        z = e.router @ x
        sc = np.sqrt(np.logaddexp(0.0, z))
        k = self.n_used + extra
        pick = sc + e.probs_b
        idx = np.argpartition(-pick, k - 1)[:k]
        idx = idx[np.argsort(-pick[idx], kind="stable")]
        return idx, sc

    def _ahead(self, y: dict, h: np.ndarray, pre: np.ndarray) -> None:
        """Start reading the experts this layer will probably pick, while its
        attention is worked out: guessed from the state before attention."""
        t0 = time.perf_counter()
        idx, _ = self._route(y, self._rms(pre @ h, y["ffn_norm"]), self.look_extra)
        ex = np.ascontiguousarray(idx, dtype=np.int32)
        self.lib.rc_xc_want(y["xc"], ex.ctypes.data, len(ex))
        self.prof["ahead"] += time.perf_counter() - t0

    def _moe(self, y: dict, l: int, X: np.ndarray) -> np.ndarray:
        """X [B, E]. Each token has its own experts; the shared one is a
        matrix gone through once for all of them."""
        e = y["exp"]
        B = len(X)
        t0 = time.perf_counter()
        X = np.ascontiguousarray(X, dtype=np.float32)
        out = np.empty((B, self.E), np.float32)
        for i in range(B):
            idx, sc = self._route(y, X[i])
            w = sc[idx].astype(np.float32)
            if self.w_norm and len(idx) > 1:
                w = w / (w.sum() + np.float32(1e-20))
            w = np.ascontiguousarray(w * np.float32(self.w_scale), dtype=np.float32)
            ex = np.ascontiguousarray(idx, dtype=np.int32)
            if i == 0:
                self.last_experts[l] = ex
            rc = self.lib.rc_ds_experts(e.t[0], e.p[0], e.t[1], e.p[1], e.t[2], e.p[2],
                                        y.get("xc"), e.n_expert, e.n_ff, self.E,
                                        X[i].ctypes.data, ex.ctypes.data, w.ctypes.data,
                                        len(ex), self.lim_exp[l], out[i].ctypes.data)
            if rc != 0:
                raise RuntimeError(f"the experts of layer {l} failed: {rc}")
            self._used[i] += len(ex)
        t1 = time.perf_counter()
        self.prof["experts"] += t1 - t0
        lim = self.lim_sh[l]
        g = _mul(y["ffn_gate_shexp"], X)
        u = _mul(y["ffn_up_shexp"], X)
        if lim > 0:
            u = np.clip(u, -lim, lim)
            g = np.minimum(g, lim)
        a = (g / (1.0 + np.exp(-np.clip(g, -60.0, 60.0))) * u).astype(np.float32)
        out += _mul(y["ffn_down_shexp"], np.ascontiguousarray(a))
        self.prof["shared"] += time.perf_counter() - t1
        return out

    # -- one token ----------------------------------------------------------------
    def _decode(self, tokens: list[int], want: str = "last"):
        """tokens at positions pos .. pos+B-1, in one pass. want: "last",
        "all" or "" for which scores to return ([n, n_vocab] or None)."""
        B, p0 = len(tokens), self.pos
        if p0 + B > self.n_ctx:
            raise ValueError(f"the window of {self.n_ctx} tokens is full")
        if self.eng_layers:
            del self._ctok[p0:]
            self._ctok.extend(int(self.eng_map[t]) for t in tokens)
        e = self.embd.rows_as_float(np.asarray(tokens, dtype=np.int64))
        H = np.ascontiguousarray(np.repeat(e[:, None, :], self.hc, axis=1), dtype=np.float32)
        PRE = np.zeros((B, self.hc), np.float32)
        PRE[:, 0] = 1.0
        self._tok_idx = [np.zeros(0, np.int64)] * B
        self._tok_cand = [None] * B
        self._used = [0] * B
        self.last_experts = [None] * self.L
        pc = time.perf_counter
        rng = range(B)
        for l, y in enumerate(self.layers):
            if l in self.eng_layers:
                t0 = pc()
                try:
                    for i in rng:
                        self.pos = p0 + i
                        H[i] = self._engram(y, l, H[i])
                finally:
                    self.pos = p0
                self.prof["engram"] += pc() - t0
            if self.look and y.get("xc"):
                for i in rng:
                    self._ahead(y, H[i], PRE[i])
            t0 = pc()
            mix = [self._mix(y, "attn", H[i]) for i in rng]
            self.prof["mix"] += pc() - t0
            X = np.stack([self._rms(PRE[i] @ H[i], y["attn_norm"]) for i in rng])
            A = self._attention(y, l, X)
            for i in rng:
                H[i] = mix[i][1][:, None] * A[i][None, :] + mix[i][2].T @ H[i]
            t0 = pc()
            fmix = [self._mix(y, "ffn", H[i]) for i in rng]
            self.prof["mix"] += pc() - t0
            X = np.stack([self._rms(mix[i][0] @ H[i], y["ffn_norm"]) for i in rng])
            M = self._moe(y, l, X)
            for i in rng:
                H[i] = fmix[i][1][:, None] * M[i][None, :] + fmix[i][2].T @ H[i]
                PRE[i] = fmix[i][0]
        self.pos = p0 + B
        self._from = max(self._from, self.pos - self.R)
        self.tokens_run += B
        self.experts_run += sum(self._used)
        if not want:
            return None
        t0 = pc()
        rows = rng if want == "all" else [B - 1]
        X = np.stack([self._rms(PRE[i] @ H[i], self.out_norm) for i in rows])
        logits = _mul(self.out, np.ascontiguousarray(X))
        self.prof["out"] += pc() - t0
        return logits

    def _decode_one(self, token: int, want_logits: bool = True):
        return self._decode([int(token)], "last" if want_logits else "")

    def _told(self, tokens, at: int) -> None:
        if self._drafter is not None:
            for i, t in enumerate(tokens):
                self._drafter.advance(int(t), at + i, None)

    def forward(self, token_ids: list[int], *, all_logits: bool = False,
                on_progress=None) -> np.ndarray:
        if not token_ids:
            raise ValueError("no tokens to run")
        n = len(token_ids)
        if self.pos + n > self.n_ctx:
            raise ValueError(f"context full: {self.pos} cached + {n} new "
                             f"exceeds {self.n_ctx}")
        self._multi = None
        ids = [int(t) for t in token_ids]
        outs = []
        # a prompt goes through several tokens to a pass (each matrix is read
        # once for all of them); its last few one by one, with a copy of the
        # keys before them, so that going back a little is cheap
        body = n - BATCH_TAIL if n > BATCH_TAIL else 0
        step = self.batch if not all_logits else 1
        i = 0
        while i < n:
            if i == body and i > 0:
                self.snapshot()
            k = min(step, body - i) if i < body else 1
            last = i + k == n
            at = self.pos
            lg = self._decode(ids[i:i + k], "all" if all_logits else "last" if last else "")
            self._told(ids[i:i + k], at)
            if lg is not None:
                outs.append(lg)
            i += k
            if on_progress:
                on_progress(i, n)
        if n > 1:
            self.snapshot()
        return np.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]

    # -- several tokens in one pass, the later ones guesses -----------------------
    def can_multi(self) -> bool:
        return os.environ.get("REVO_MULTI", "1") != "0"

    def multi_max(self) -> int:
        return MULTI_MAX if self.can_multi() else 1

    def multi_pending(self) -> int:
        mp = self._multi
        return len(mp["tokens"]) - 1 - mp["done"] if mp else 0

    def multi_drop(self) -> None:
        """Forget the tokens decoded ahead: what they wrote lies past the
        position and is written again by whatever comes there."""
        self._multi = None

    def decode_multi(self, tokens: list[int]) -> np.ndarray:
        """tokens[0] at the current position and the rest after it, in one
        pass: the scores after each, [len(tokens), n_vocab]. The model is
        left where forward([tokens[0]]) would leave it; the others are
        pending (multi_accept / multi_drop)."""
        tokens = [int(t) for t in tokens]
        if not self.can_multi() or len(tokens) > self.multi_max():
            raise ValueError("this many tokens cannot go in one pass")
        p0, run, used = self.pos, self.tokens_run, self.experts_run
        rows = self._decode(tokens, "all")
        self.pos = p0 + 1
        self.tokens_run, self.experts_run = run + 1, used + self._used[0]
        self._multi = {"tokens": tokens, "done": 0, "used": list(self._used)}
        self._told(tokens[:1], p0)
        return rows

    def multi_accept(self) -> None:
        mp = self._multi
        if not mp or mp["done"] + 1 >= len(mp["tokens"]):
            raise ValueError("no token is pending")
        j = mp["done"] + 1
        self._told([mp["tokens"][j]], self.pos)
        self.pos += 1
        self.tokens_run += 1
        self.experts_run += mp["used"][j]
        mp["done"] = j
        if j + 1 >= len(mp["tokens"]):
            self._multi = None

    def make_drafter(self, path=None, draft_model=None, lookup: bool = True,
                     threads: int = 0):
        """What guesses tokens ahead for this model: what followed the same
        tokens earlier in the conversation, then a small model. (Its own
        draft head is not built.)"""
        from . import draft
        self.draft_note, self.draft_notes = "", []
        if self._drafter is not None:
            return self._drafter
        if not self.can_multi():
            return None
        parts: list = []
        if lookup:
            parts.append(draft.LookupDrafter(self))
        if draft_model:
            try:
                parts.append(draft.small_model_drafter(self, draft_model, threads=threads))
            except (Unsupported, OSError, KeyError, ValueError, MemoryError) as e:
                self.draft_notes.append(f"the draft model cannot be used: {e}")
        self.draft_note = "; ".join(self.draft_notes)
        if not parts:
            return None
        self._drafter = parts[0] if len(parts) == 1 else draft.ChainDrafter(parts)
        return self._drafter

    def attach_drafter(self, d) -> None:
        self._multi = None
        self._drafter = d

    def close(self) -> None:
        d, self._drafter = getattr(self, "_drafter", None), None
        if d is not None:
            try:
                d.close()
            except Exception:
                pass
        for x in getattr(self, "_xc", []):
            self.lib.rc_xc_free(x)
        self._xc = []
        self.layers = []
        self._exp = []
        self.table = None
        for fid in getattr(self, "_xc_ids", {}).values():
            self.lib.rc_xc_close(fid)
        self._xc_ids = {}
        self.embd = self.out = None
        try:
            self.file.close()
        except Exception:
            pass
