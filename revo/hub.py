"""HuggingFace GGUF resolution: real file sizes, quant ranking, downloads.

We never hardcode filenames -- repos get re-cut and renamed. Instead we read the
repo tree, which gives exact byte sizes, and rank what is actually there. That
also means the planner reasons about real sizes instead of bits-per-weight
arithmetic.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import models_dir, revo_home

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
MANIFEST_TTL = 7 * 24 * 3600

# The planner asks about many repos in one go. If the network is down, each
# lookup would otherwise burn its full timeout -- 28 models x 25 s is a
# ten-minute hang before we fall back to arithmetic we could have used
# immediately. One failure trips this breaker for the rest of the process.
_OFFLINE = False
_OFFLINE_AFTER_FAILURES = 2
_failures = 0


def offline() -> bool:
    return _OFFLINE or os.environ.get("REVO_OFFLINE", "") not in ("", "0")


def _note_failure() -> None:
    global _failures, _OFFLINE
    _failures += 1
    if _failures >= _OFFLINE_AFTER_FAILURES:
        _OFFLINE = True


def _note_success() -> None:
    global _failures
    _failures = 0


# Vision projectors (CLIP towers) ship in the same repo as the language model
# but are a separate file passed via --mmproj. Treating "mmproj-F16.gguf" as a
# 1 GB F16 copy of a 30B model makes the planner pick nonsense, so they are
# filtered out of the weight list and surfaced on their own.
_PROJ_RE = re.compile(r"(mmproj|^proj|projector|vision[-_]?tower|clip)", re.IGNORECASE)

# "-00001-of-00002" before the extension marks one piece of a split model.
# Deliberately a different name from _SHARD_RE further down, which captures the
# counters for a different purpose; two module globals with one name would
# silently resolve to whichever was defined last.
_SHARD_SUFFIX_RE = re.compile(r"-\d{4,6}-of-\d{4,6}(?=\.gguf$)", re.IGNORECASE)

# Multi-token-prediction / speculative-decoding heads. Qwen3.5 and Qwen4 ship
# these beside the weights, in an MTP/ folder and named mtp-* or dflash-*.
# They are 0.2-4 GB next to a 20 GB model and are NOT runnable on their own:
# counted as a quant they look like a free tiny model, and merged into a real
# shard set they inflate its size. They belong to --model-draft instead.
_DRAFT_RE = re.compile(r"^(mtp|dflash|draft|eagle|medusa)[-_.]", re.IGNORECASE)


def is_draft_head(path: str) -> bool:
    parts = path.lower().split("/")
    if any(p in ("mtp", "draft", "speculative") for p in parts[:-1]):
        return True
    return bool(_DRAFT_RE.match(parts[-1]))


# DeepSeek V4.1's n-gram table ("engram") is 110 GB or more and is read from
# the drive a few rows at a time. Cut-down builds publish it as a file of its
# own beside the model. It is not a model and not a quant of one: it is
# downloaded with whichever file is chosen.
_TABLE_RE = re.compile(r"(^|[-_.])(engram|ple)([-_.]|$)", re.IGNORECASE)


def is_table(path: str) -> bool:
    name = path.rsplit("/", 1)[-1]
    return bool(_TABLE_RE.search(name)) and not is_draft_head(path)


def shard_group(path: str) -> str:
    """Key that identifies one model, so shards collapse but nothing else does.

    Keyed on the full path with the shard counter removed, because repos now
    put each quant in its own folder. Keying on the quant alone merged
    MTP/dflash-...-Q8_0.gguf into the real Q8_0/ shard set.
    """
    return _SHARD_SUFFIX_RE.sub("", path)


def is_projector(path: str) -> bool:
    return bool(_PROJ_RE.search(path.rsplit("/", 1)[-1]))


# Full/half precision is for converting and fine-tuning, never for serving: an
# f16 copy is 2x the size of q8_0 for no measurable quality gain. Excluded from
# automatic selection, still reachable by asking for it explicitly.
SERVING_EXCLUDED = {"f32", "f16", "bf16", "ud-f32", "ud-f16", "ud-bf16"}


@dataclass
class GGUFFile:
    repo: str
    path: str                 # path inside the repo
    size: int                 # bytes (total across shards for a shard set)
    quant: str                # normalised, e.g. "ud-iq3_xxs"
    shards: list[str] = None  # all files if split
    table: str = ""           # a lookup table in a file of its own, if any
    table_size: int = 0       # its bytes (counted in `size`, never in memory)

    def __post_init__(self):
        if self.shards is None:
            self.shards = [self.path]

    @property
    def size_gb(self) -> float:
        return self.size / 1e9

    @property
    def is_ud(self) -> bool:
        return self.quant.startswith("ud-")

    @property
    def base_quant(self) -> str:
        return self.quant[3:] if self.is_ud else self.quant


# Publishers do not agree on how to name a GGUF, and the old pattern only
# understood Unsloth's "Name-QUANT.gguf". Real examples that it could not read:
#
#   TwIL-8B-Q4_K_M-balanced.gguf      quant is mid-name, a variant follows
#   TwIL-8B.Q4_K_M.gguf               mradermacher / bartowski use dots
#   TwIL-8B.i1-IQ4_XS.gguf            imatrix quants carry an i1- prefix
#   Qwen3-30B-A3B-UD-IQ2_M-00001-of-00002.gguf   Unsloth, sharded
#
# So the quant token is now matched anywhere in the name, as long as it sits on
# a separator boundary. Where several tokens match, the most specific one wins
# (then the last), which keeps "-Q4-draft-Q8_0.gguf" from reading as Q4.
_QUANT_RE = re.compile(
    r"(?:^|[-._])(UD[-_])?((?:IQ|Q|TQ)\d+(?:_[A-Z0-9]+)*|BF16|F16|F32)"
    r"(?=$|[-._])", re.IGNORECASE)

_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

# same thing without the extension anchor, for use on a bare stem
_SHARD_COUNTER_RE = re.compile(r"-\d{4,6}-of-\d{4,6}$", re.IGNORECASE)


def parse_quant(filename: str) -> Optional[str]:
    """The quant of a GGUF, from any publisher's naming convention."""
    name = filename.rsplit("/", 1)[-1]
    if name.lower().endswith(".gguf"):
        name = name[:-5]
    # drop a shard counter so it cannot be mistaken for part of a token
    name = _SHARD_COUNTER_RE.sub("", name)

    best = None
    for m in _QUANT_RE.finditer(name):
        ud = "ud-" if m.group(1) else ""
        q = ud + m.group(2).lower()
        # most specific first, then latest in the name
        key = (len(m.group(2)), m.start())
        if best is None or key > best[0]:
            best = (key, q)
    return best[1] if best else None


def manifest_path(repo: str) -> Path:
    return revo_home() / "manifests" / (repo.replace("/", "__") + ".json")


def fetch_tree(repo: str, refresh: bool = False, timeout: float = 12.0,
               allow_network: bool = True) -> list[dict]:
    """Repo file tree with sizes, cached on disk."""
    p = manifest_path(repo)
    stale: Optional[list[dict]] = None
    if p.exists():
        try:
            d = json.loads(p.read_text())
            if not refresh and time.time() - d.get("fetched", 0) < MANIFEST_TTL:
                return d["files"]
            stale = d.get("files")      # usable if the network has gone away
        except Exception:
            pass
    if not allow_network or offline():
        # A stale manifest beats no sizes at all: published GGUF files are
        # immutable, so old entries stay correct.
        if stale is not None:
            return stale
        raise RuntimeError("offline and no cached manifest")

    url = f"{HF_ENDPOINT}/api/models/{repo}/tree/main?recursive=true"
    headers = {}
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    try:
        files = _fetch_tree_http(headers, url, timeout)
    except Exception:
        _note_failure()
        if stale is not None:
            return stale
        raise
    _note_success()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"fetched": time.time(), "repo": repo,
                             "files": files}))
    return files


def _fetch_tree_http(headers: dict, url: str, timeout: float) -> list[dict]:
    import httpx
    files: list[dict] = []
    with httpx.Client(timeout=timeout, follow_redirects=True) as c:
        cursor = None
        for _ in range(20):               # paginate
            u = url + (f"&cursor={cursor}" if cursor else "")
            r = c.get(u, headers=headers)
            r.raise_for_status()
            batch = r.json()
            files.extend([f for f in batch if f.get("type") == "file"])
            link = r.headers.get("link", "")
            m = re.search(r'cursor=([^&>;"]+)[^>]*>;\s*rel="next"', link)
            if not m:
                break
            cursor = m.group(1)
    return files


def list_projectors(repo: str, refresh: bool = False) -> list[GGUFFile]:
    """Vision projector (--mmproj) files in a repo, best precision first."""
    try:
        files = fetch_tree(repo, refresh=refresh)
    except Exception:
        return []
    out = []
    for f in files:
        path = f.get("path", "")
        if not path.lower().endswith(".gguf") or not is_projector(path):
            continue
        size = int(f.get("size") or (f.get("lfs") or {}).get("size") or 0)
        out.append(GGUFFile(repo=repo, path=path, size=size,
                            quant=parse_quant(path) or "f16"))
    # f16 is the sane default: f32 doubles the size for nothing, bf16 is not
    # supported by every backend.
    order = {"f16": 0, "bf16": 1, "f32": 2}
    out.sort(key=lambda f: order.get(f.quant, 3))
    return out


def prefetch(repos: list[str], workers: int = 8) -> None:
    """Warm the manifest cache for several repos at once.

    The planner prices every candidate model, so a cold cache costs one HTTP
    round trip per model. Serially that dominates startup; in parallel it is
    about one round trip in total.
    """
    todo = [r for r in dict.fromkeys(repos) if not manifest_path(r).exists()]
    if not todo or offline():
        return
    from concurrent.futures import ThreadPoolExecutor

    def one(r):
        try:
            fetch_tree(r)
        except Exception:
            pass

    with ThreadPoolExecutor(max_workers=min(workers, len(todo))) as ex:
        list(ex.map(one, todo))


def list_ggufs(repo: str, refresh: bool = False,
               allow_network: bool = True,
               variant: str = "") -> list[GGUFFile]:
    """All GGUF variants in a repo, shard sets collapsed into one entry.

    `variant` selects one tune where a repo publishes several side by side
    (TwIL-8B-Q4_K_M-balanced.gguf beside TwIL-8B-Q4_K_M-verbose.gguf). It has
    to be applied here rather than by the caller: two tunes share a quant
    name, and the de-duplication below keeps one file per quant, so filtering
    afterwards would find the wrong tune already discarded.

    It is ignored in a repo where no file mentions it, because a repo holding
    a single tune does not label its filenames.
    """
    try:
        files = fetch_tree(repo, refresh=refresh, allow_network=allow_network)
    except Exception:
        return []

    usable = [f for f in files
              if str(f.get("path", "")).lower().endswith(".gguf")
              and not is_projector(str(f.get("path", "")))
              and not is_draft_head(str(f.get("path", "")))]
    tables = [f for f in usable if is_table(str(f.get("path", "")))]
    usable = [f for f in usable if f not in tables]
    v = (variant or "").lower()
    if v and any(v in str(f.get("path", "")).lower() for f in usable):
        usable = [f for f in usable if v in str(f.get("path", "")).lower()]

    groups: dict[str, dict] = {}
    for f in usable:
        path = f.get("path", "")
        q = parse_quant(path)
        if not q:
            continue
        size = int(f.get("size") or (f.get("lfs") or {}).get("size") or 0)
        g = groups.setdefault(shard_group(path),
                              {"size": 0, "paths": [], "quant": q})
        g["size"] += size
        g["paths"].append(path)

    # One quant should name one model. If a repo still yields two groups for
    # the same quant, the real weights are the larger set.
    best: dict[str, GGUFFile] = {}
    for g in groups.values():
        paths = sorted(g["paths"])
        cand = GGUFFile(repo=repo, path=paths[0], size=g["size"],
                        quant=g["quant"], shards=paths)
        if tables:
            t = max(tables, key=lambda f: int(f.get("size") or (f.get("lfs") or {}).get("size") or 0))
            cand.table = str(t.get("path", ""))
            cand.table_size = int(t.get("size") or (t.get("lfs") or {}).get("size") or 0)
            cand.shards = paths + [cand.table]
            cand.size += cand.table_size
        cur = best.get(cand.quant)
        if cur is None or cand.size > cur.size:
            best[cand.quant] = cand
    out = sorted(best.values(), key=lambda f: -f.size)
    return out


def list_draft_heads(repo: str, refresh: bool = False) -> list[GGUFFile]:
    """MTP / speculative-decoding heads published alongside the weights.

    Paired with its parent, one drafts several tokens per step for the model
    to verify in a single pass. revo's engine uses the ones it has a drafter
    for (see revo.native.draft); all are listed so that none is ever
    mistaken for the model itself.
    """
    try:
        files = fetch_tree(repo, refresh=refresh)
    except Exception:
        return []
    out = []
    for f in files:
        path = f.get("path", "")
        if not path.lower().endswith(".gguf") or not is_draft_head(path):
            continue
        if is_projector(path):
            continue
        size = int(f.get("size") or (f.get("lfs") or {}).get("size") or 0)
        q = parse_quant(path) or "unknown"
        out.append(GGUFFile(repo=repo, path=path, size=size, quant=q))
    # prefer a mid-size head: q4/q5/q6 draft quality is plenty and it is the
    # smallest thing to keep resident
    out.sort(key=lambda f: f.size)
    return out


# Where a model's draft head is kept: models/<repo name>/draft/. The folder
# name alone marks what is in it as a draft head (is_draft_head), whatever
# the file is called, and the engine looks there (draft.find_draft_file).
DRAFT_DIR = "draft"


def draft_dir(repo: str) -> Path:
    return models_dir() / repo.split("/")[-1] / DRAFT_DIR


def best_draft_head(heads: list[GGUFFile], want: str = "q8_0") -> Optional[GGUFFile]:
    """The draft head to fetch: the one stored at `want`, else the most
    exact. A drafter is a small file run on every token, so unlike the
    model it is taken at high precision; only "MTP" heads count, the kind
    the engine has a drafter for."""
    mtp = [h for h in heads if h.path.lower().split("/")[-1].startswith("mtp")] or list(heads)
    if not mtp:
        return None
    for h in mtp:
        if h.quant == want.lower():
            return h
    return sorted(mtp, key=lambda h: (-quality(h.quant), h.size))[0]


# ---------------------------------------------------------------------------
# quant ranking
# ---------------------------------------------------------------------------
# Quality score per quant, calibrated against published Qwen3 perplexity deltas.
# UD (Unsloth Dynamic) variants keep attention / router / first+last layers at
# higher precision and squeeze only the expert FFNs, which is exactly the right
# trade for an MoE -- so they outrank their nominal bit-width.
_QUALITY = {
    "f32": 1.00, "f16": 1.00, "bf16": 1.00,
    "q8_0": 0.999, "ud-q8_k_xl": 0.999,
    "q6_k": 0.996, "ud-q6_k_xl": 0.997,
    "q5_k_m": 0.991, "q5_k_s": 0.988, "ud-q5_k_xl": 0.993,
    "q4_k_m": 0.980, "q4_k_s": 0.973, "ud-q4_k_xl": 0.984,
    "iq4_nl": 0.975, "iq4_xs": 0.972,
    "q4_1": 0.968, "q4_0": 0.958,
    "q3_k_m": 0.940, "ud-q3_k_xl": 0.957, "q3_k_s": 0.915, "q3_k_l": 0.946,
    # The IQ ladder, listed in full. Leaving entries out was not harmless: the
    # fallback handed anything unknown a flat 0.95, so iq1_s -- a 1-bit quant
    # -- scored above q3_k_m, and the planner duly reached for it. Values
    # follow the published bits-per-weight order, with IQ ahead of a k-quant
    # of the same size because its importance matrix earns that.
    "iq4_nl": 0.975, "iq4_xs": 0.972,
    "iq3_m": 0.930, "iq3_s": 0.920, "iq3_xs": 0.912, "iq3_xxs": 0.905,
    "iq2_m": 0.860, "iq2_s": 0.835, "iq2_xs": 0.810, "iq2_xxs": 0.775,
    "iq1_m": 0.660, "iq1_s": 0.600,
    "tq1_0": 0.520, "tq2_0": 0.620,
    "ud-iq4_nl": 0.978, "ud-iq4_xs": 0.976,
    "ud-iq3_s": 0.935, "ud-iq3_xxs": 0.933,
    "ud-q2_k_xl": 0.900, "q2_k_l": 0.870, "q2_k": 0.830, "q2_k_s": 0.800,
    "ud-iq2_m": 0.876, "ud-iq2_s": 0.855, "ud-iq2_xs": 0.835,
    "ud-iq2_xxs": 0.800, "ud-q2_0": 0.820,
    "ud-iq1_m": 0.680, "ud-iq1_s": 0.620, "ud-tq1_0": 0.500,
}

# Bits per weight by quant family, for scoring a name the table has never seen.
_BPW_HINT = {"1": 1.7, "2": 2.5, "3": 3.4, "4": 4.4, "5": 5.5, "6": 6.6,
             "8": 8.5}

RISKY = {"q2_k", "iq2_xxs", "ud-iq2_xxs", "ud-iq1_m", "ud-iq1_s",
         "ud-tq1_0", "iq1_m", "iq1_s"}


def quality(quant: str) -> float:
    """Relative output quality of a quant, 0-1. Never guesses upward."""
    q = quant.lower()
    if q in _QUALITY:
        return _QUALITY[q]
    base = q[3:] if q.startswith("ud-") else q
    if base in _QUALITY:
        return min(1.0, _QUALITY[base] * (1.01 if q.startswith("ud-") else 1.0))

    # Unknown name: infer from the bit-width in it rather than assuming the
    # quant is good. An optimistic default is dangerous here -- it makes the
    # planner pick the cheapest file on the shelf.
    m = re.search(r"(?:iq|q|tq)(\d)", base)
    if m:
        bpw = _BPW_HINT.get(m.group(1), 3.0)
        # same shape as the known entries: ~1.0 by 8 bpw, falling away below 4
        est = max(0.45, min(0.995, 1.0 - 0.80 * (max(0.0, 4.6 - bpw) / 4.6) ** 0.9))
        return round(est * (1.01 if q.startswith("ud-") else 1.0), 3)
    return 0.90


def best_fit(files: list[GGUFFile], budget_gb: float, min_quality: float = 0.86,
             want: str = "") -> Optional[GGUFFile]:
    """Highest-quality GGUF that fits the budget."""
    if want:
        w = want.lower().replace("_", "_")
        for f in files:
            if f.quant == w or f.base_quant == w:
                return f
        return None
    pool = [f for f in files if f.quant not in SERVING_EXCLUDED]
    ok = [f for f in pool if f.size_gb <= budget_gb and f.quant not in RISKY
          and quality(f.quant) >= min_quality]
    if not ok:
        ok = [f for f in pool if f.size_gb <= budget_gb and f.quant not in RISKY]
    if not ok:
        ok = [f for f in pool if f.size_gb <= budget_gb]
    if not ok:
        return None
    ok.sort(key=lambda f: (-quality(f.quant), f.size))
    return ok[0]


# The owner's rule for what a download may take from the disk: a file over
# 100 GB must leave 30 GB free; a smaller one may use whatever is free.
BIG_FILE_GB, BIG_FILE_RESERVE_GB = 100.0, 30.0


# Which class of computer a file is for, by the RAM it needs to sit in memory
# (the file plus under a gigabyte of working space).
TIERS = ((5.5, "low end", "8 GB RAM"), (12.5, "mid range", "16 GB RAM"),
         (52.0, "high end", "32-64 GB RAM"))


def tier(size_gb: float) -> str:
    """"low end", "mid range", "high end" or "workstation" for a file size."""
    need = size_gb + 0.7
    for limit, name, _ in TIERS:
        if need <= limit:
            return name
    return "workstation"


def disk_room_gb(size_gb: float, free_gb: float) -> float:
    """GB left after downloading a file this size (negative: not allowed)."""
    reserve = BIG_FILE_RESERVE_GB if size_gb > BIG_FILE_GB else 0.0
    return free_gb - size_gb - reserve


def best_for_disk(files: list[GGUFFile], free_gb: float,
                  runnable=None) -> Optional[GGUFFile]:
    """The best-quality file the disk can take: the default download.

    Chosen by quality alone, not by RAM -- a file larger than memory still
    runs, read from the SSD. `runnable(quant)` filters to what the engine can
    read. Of equal-quality files the smaller wins.
    """
    ok = [f for f in files if f.quant not in SERVING_EXCLUDED
          and disk_room_gb(f.size_gb, free_gb) >= 0
          and (runnable is None or runnable(f.quant))]
    if not ok:
        return None
    ok.sort(key=lambda f: (-quality(f.quant), f.size))
    return ok[0]


# ---------------------------------------------------------------------------
# local store
# ---------------------------------------------------------------------------
def local_path(repo: str, quant: str) -> Path:
    name = repo.split("/")[-1]
    return models_dir() / name / quant


def find_local_spec(spec, quant: str = "") -> Optional[Path]:
    """find_local over a model's own repo and then its mirrors."""
    for repo in (spec.repo,) + tuple(getattr(spec, "alt_repos", ()) or ()):
        p = find_local(repo, quant)
        if p is not None:
            return p
    return None


def find_local(repo: str, quant: str = "",
               draft_head: bool = False) -> Optional[Path]:
    """First shard of a locally present GGUF for this repo/quant.

    With draft_head, look for the repo's MTP / speculative head instead of its
    weights -- the two live in the same repo, so they have to be told apart.
    """
    base = models_dir() / repo.split("/")[-1]
    if not base.exists():
        return None
    cands = []
    for p in base.rglob("*.gguf"):
        rel = p.relative_to(base).as_posix()
        if is_draft_head(rel) != draft_head:
            continue
        if is_projector(rel) or is_table(rel):
            continue
        q = parse_quant(p.name)
        if quant and q != quant.lower():
            continue
        m = _SHARD_RE.search(p.name)
        if m and m.group(1) != "00001":
            continue                      # a split model is opened by its first shard
        cands.append((q or "", p))
    if not cands:
        return None
    cands.sort(key=lambda t: -quality(t[0]))
    return cands[0][1]


def installed() -> list[tuple[str, str, Path, float]]:
    """(model_dir_name, quant, path, size_gb) for everything downloaded."""
    out = []
    base = models_dir()
    if not base.exists():
        return out
    for p in base.rglob("*.gguf"):
        m = _SHARD_RE.search(p.name)
        if m and m.group(1) != "00001":
            continue
        if is_draft_head(p.relative_to(base).as_posix()):
            continue                      # a model's draft head is not a model
        if is_table(p.name):
            continue                      # nor is its lookup table
        q = parse_quant(p.name) or "?"
        size = p.stat().st_size
        size += sum(s.stat().st_size for s in p.parent.glob("*.gguf") if is_table(s.name))
        if m:
            for s in p.parent.glob("*.gguf"):
                if s != p and _SHARD_RE.search(s.name):
                    size += s.stat().st_size
        out.append((p.parent.parent.name if p.parent.name == q else p.parent.name,
                    q, p, size / 1e9))
    return sorted(out)


def download(repo: str, gguf: GGUFFile, on_progress=None, dest: Optional[Path] = None) -> Path:
    """Download a (possibly sharded) GGUF into the revo model store (or
    into `dest`: a draft head goes into draft_dir)."""
    from huggingface_hub import hf_hub_download
    dest = Path(dest) if dest is not None else local_path(repo, gguf.quant)
    dest.mkdir(parents=True, exist_ok=True)
    first: Optional[Path] = None
    for i, rel in enumerate(gguf.shards):
        if on_progress:
            on_progress(i, len(gguf.shards), rel)
        p = hf_hub_download(
            repo_id=repo, filename=rel, local_dir=str(dest),
            revision="main",
        )
        # flatten subdirectories (repos sometimes nest by quant)
        pp = Path(p)
        if pp.parent != dest:
            target = dest / pp.name
            if not target.exists():
                try:
                    pp.replace(target)
                except Exception:
                    target = pp
            pp = target
        if first is None or _SHARD_RE.search(pp.name) and "00001" in pp.name:
            if first is None:
                first = pp
    return first or dest
