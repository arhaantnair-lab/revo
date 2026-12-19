"""Durable memory: an artifact store plus hybrid (keyword + vector) retrieval.

This is the half of "infinite context" that survives compaction. When the live
window is squeezed, nothing is lost -- the full text lands here, and the model
pulls pieces back with the `recall` and `read_artifact` tools.

Retrieval is hybrid on purpose. Pure vector search misses exact identifiers
(a function name, an error code), and pure keyword search misses paraphrase.
Scores are combined with reciprocal rank fusion, which needs no calibration
between two very differently-scaled scorers.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .config import state_dir

SCHEMA_VERSION = 1


def _now() -> float:
    return time.time()


def _ago(ts: float) -> str:
    d = max(0.0, _now() - ts)
    for unit, n in (("d", 86400), ("h", 3600), ("m", 60)):
        if d >= n:
            return f"{int(d // n)}{unit} ago"
    return "just now"


# ---------------------------------------------------------------------------
# artifact store
# ---------------------------------------------------------------------------
class ArtifactStore:
    """Content-addressed text blobs on disk.

    Large tool output is the main consumer of a context window in agentic use.
    Spilling it here and handing the model a short id plus a preview keeps the
    window small while leaving the full text one tool call away.
    """

    def __init__(self, root: Optional[Path] = None):
        self.root = Path(root or (state_dir() / "artifacts"))
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, aid: str) -> Path:
        return self.root / f"{aid}.txt"

    def put(self, text: str, label: str = "") -> str:
        h = hashlib.blake2b(text.encode("utf-8", "replace"), digest_size=5).hexdigest()
        aid = f"art_{h}"
        p = self._path(aid)
        if not p.exists():
            p.write_text(text, encoding="utf-8")
            if label:
                (self.root / f"{aid}.label").write_text(label, encoding="utf-8")
        return aid

    def read(self, aid: str) -> Optional[str]:
        if not re.fullmatch(r"art_[0-9a-f]{4,16}", aid or ""):
            return None
        p = self._path(aid)
        if not p.exists():
            return None
        return p.read_text(encoding="utf-8", errors="replace")

    def label(self, aid: str) -> str:
        p = self.root / f"{aid}.label"
        return p.read_text(encoding="utf-8").strip() if p.exists() else ""

    def spill(self, text: str, keep_head: int = 1800, keep_tail: int = 600,
              label: str = "") -> tuple[str, str]:
        """Store `text`, return (short_form, artifact_id)."""
        aid = self.put(text, label)
        lines = text.splitlines()
        head = text[:keep_head]
        tail = text[-keep_tail:] if len(text) > keep_head + keep_tail else ""
        body = head
        if tail:
            hidden = len(text) - keep_head - keep_tail
            body += (f"\n\n... [{hidden:,} characters / ~{len(lines):,} lines held in "
                     f"{aid}; read_artifact('{aid}') for any part] ...\n\n{tail}")
        else:
            body += f"\n\n[full text in {aid}]"
        return body, aid

    def stats(self) -> dict:
        files = list(self.root.glob("art_*.txt"))
        return {"count": len(files),
                "bytes": sum(f.stat().st_size for f in files)}


# ---------------------------------------------------------------------------
# hybrid retrieval store
# ---------------------------------------------------------------------------
@dataclass
class Hit:
    id: int
    text: str
    kind: str
    score: float
    ts: float
    session: str

    @property
    def when(self) -> str:
        return _ago(self.ts)


_DDL = """
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
CREATE TABLE IF NOT EXISTS entries (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    session   TEXT NOT NULL,
    kind      TEXT NOT NULL,
    role      TEXT,
    text      TEXT NOT NULL,
    tokens    INTEGER DEFAULT 0,
    ts        REAL NOT NULL,
    artifact  TEXT,
    pinned    INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_entries_session ON entries(session, ts);
CREATE INDEX IF NOT EXISTS idx_entries_kind ON entries(kind, ts);
CREATE TABLE IF NOT EXISTS vectors (
    entry_id INTEGER PRIMARY KEY REFERENCES entries(id) ON DELETE CASCADE,
    dim      INTEGER NOT NULL,
    norm     REAL NOT NULL,
    vec      BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id       TEXT PRIMARY KEY,
    started  REAL,
    updated  REAL,
    cwd      TEXT,
    model    TEXT,
    title    TEXT
);
"""

_FTS_DDL = """
CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
    text, content='entries', content_rowid='id', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
    INSERT INTO entries_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
    INSERT INTO entries_fts(entries_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO entries_fts(rowid, text) VALUES (new.id, new.text);
END;
"""


class Memory:
    def __init__(self, session: str, path: Optional[Path] = None,
                 embedder=None, cwd: str = "", model: str = "",
                 register: bool = True):
        self.session = session
        self.path = Path(path or (state_dir() / "memory.db"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder          # async callable: list[str] -> list[list[float]]
        self.has_fts = False
        self._lock = asyncio.Lock()
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(_DDL)
        try:
            self.db.executescript(_FTS_DDL)
            self.has_fts = True
        except sqlite3.OperationalError:
            self.has_fts = False          # sqlite built without FTS5
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        # Read-only callers (`revo sessions`) pass register=False so that
        # merely listing sessions does not create one.
        if register:
            self.db.execute(
                "INSERT OR IGNORE INTO sessions(id, started, updated, cwd, model) "
                "VALUES (?,?,?,?,?)", (session, _now(), _now(), cwd, model))
        self.db.commit()

    # -- writing -------------------------------------------------------
    def _insert(self, text: str, kind: str, role: str = "", tokens: int = 0,
                artifact: str = "", pinned: bool = False) -> int:
        cur = self.db.execute(
            "INSERT INTO entries(session, kind, role, text, tokens, ts, artifact, pinned) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (self.session, kind, role, text, tokens, _now(), artifact, int(pinned)))
        self.db.execute("UPDATE sessions SET updated=? WHERE id=?",
                        (_now(), self.session))
        self.db.commit()
        return int(cur.lastrowid)

    async def add(self, text: str, kind: str = "turn", role: str = "",
                  tokens: int = 0, artifact: str = "",
                  embed: bool = True) -> int:
        text = (text or "").strip()
        if not text:
            return 0
        async with self._lock:
            eid = self._insert(text, kind, role, tokens, artifact)
        if embed and self.embedder is not None:
            await self._embed_entry(eid, text)
        return eid

    async def remember(self, text: str, kind: str = "project") -> str:
        eid = await self.add(text, kind=f"fact:{kind}", role="system")
        async with self._lock:
            self.db.execute("UPDATE entries SET pinned=1 WHERE id=?", (eid,))
            self.db.commit()
        return f"mem_{eid}"

    async def _embed_entry(self, eid: int, text: str) -> None:
        try:
            vecs = await self.embedder([text[:6000]])
        except Exception:
            return
        if not vecs or not vecs[0]:
            return
        import struct
        v = vecs[0]
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        blob = struct.pack(f"<{len(v)}f", *v)
        async with self._lock:
            self.db.execute(
                "INSERT OR REPLACE INTO vectors(entry_id, dim, norm, vec) VALUES (?,?,?,?)",
                (eid, len(v), norm, blob))
            self.db.commit()

    # -- reading -------------------------------------------------------
    def _fts_query(self, q: str) -> str:
        """Turn free text into a safe FTS5 MATCH expression."""
        terms = re.findall(r"[A-Za-z0-9_./-]{2,}", q)
        terms = [t for t in terms if t.lower() not in _STOP][:12]
        if not terms:
            return ""
        return " OR ".join(f'"{t}"' for t in terms)

    def _keyword(self, q: str, limit: int, session_only: bool) -> list[tuple[int, float]]:
        rows = []
        if self.has_fts:
            expr = self._fts_query(q)
            if not expr:
                return []
            sql = ("SELECT e.id, bm25(entries_fts) AS s FROM entries_fts "
                   "JOIN entries e ON e.id = entries_fts.rowid "
                   "WHERE entries_fts MATCH ? ")
            args: list = [expr]
            if session_only:
                sql += "AND e.session = ? "
                args.append(self.session)
            sql += "ORDER BY s LIMIT ?"
            args.append(limit * 4)
            try:
                rows = [(int(r["id"]), -float(r["s"]))
                        for r in self.db.execute(sql, args)]
            except sqlite3.OperationalError:
                rows = []
        if not rows:
            # LIKE fallback when FTS5 is unavailable
            terms = [t for t in re.findall(r"[A-Za-z0-9_./-]{3,}", q)
                     if t.lower() not in _STOP][:6]
            if not terms:
                return []
            where = " OR ".join("text LIKE ?" for _ in terms)
            args = [f"%{t}%" for t in terms]
            sql = f"SELECT id FROM entries WHERE ({where})"
            if session_only:
                sql += " AND session = ?"
                args.append(self.session)
            sql += " ORDER BY ts DESC LIMIT ?"
            args.append(limit * 4)
            rows = [(int(r["id"]), 1.0) for r in self.db.execute(sql, args)]
        return rows

    async def _vector(self, q: str, limit: int,
                      session_only: bool) -> list[tuple[int, float]]:
        if self.embedder is None:
            return []
        try:
            vecs = await self.embedder([q])
        except Exception:
            return []
        if not vecs or not vecs[0]:
            return []
        import struct
        qv = vecs[0]
        qn = math.sqrt(sum(x * x for x in qv)) or 1.0
        sql = ("SELECT v.entry_id, v.dim, v.norm, v.vec FROM vectors v "
               "JOIN entries e ON e.id = v.entry_id")
        args: list = []
        if session_only:
            sql += " WHERE e.session = ?"
            args.append(self.session)
        out = []
        for r in self.db.execute(sql, args):
            if r["dim"] != len(qv):
                continue
            v = struct.unpack(f"<{r['dim']}f", r["vec"])
            dot = sum(a * b for a, b in zip(qv, v))
            out.append((int(r["entry_id"]), dot / (qn * (r["norm"] or 1.0))))
        out.sort(key=lambda t: -t[1])
        return out[:limit * 4]

    async def search(self, query: str, limit: int = 5,
                     session_only: bool = False) -> list[Hit]:
        """Reciprocal-rank fusion of keyword and vector results."""
        kw = self._keyword(query, limit, session_only)
        vec = await self._vector(query, limit, session_only)
        K = 60.0
        fused: dict[int, float] = {}
        for rank, (eid, _) in enumerate(kw):
            fused[eid] = fused.get(eid, 0.0) + 1.0 / (K + rank + 1)
        for rank, (eid, _) in enumerate(vec):
            fused[eid] = fused.get(eid, 0.0) + 1.0 / (K + rank + 1)
        if not fused:
            return []
        top = sorted(fused.items(), key=lambda t: -t[1])[:limit]
        ids = [t[0] for t in top]
        ph = ",".join("?" * len(ids))
        rows = {int(r["id"]): r for r in
                self.db.execute(f"SELECT * FROM entries WHERE id IN ({ph})", ids)}
        hits = []
        best = top[0][1] or 1.0
        for eid, score in top:
            r = rows.get(eid)
            if not r:
                continue
            hits.append(Hit(id=eid, text=r["text"], kind=r["kind"],
                            score=score / best, ts=r["ts"], session=r["session"]))
        return hits

    def facts(self, limit: int = 40) -> list[Hit]:
        rows = self.db.execute(
            "SELECT * FROM entries WHERE pinned=1 ORDER BY ts DESC LIMIT ?", (limit,))
        return [Hit(int(r["id"]), r["text"], r["kind"], 1.0, r["ts"], r["session"])
                for r in rows]

    def session_entries(self, kind: str = "", limit: int = 500) -> list[Hit]:
        sql = "SELECT * FROM entries WHERE session=?"
        args: list = [self.session]
        if kind:
            sql += " AND kind=?"
            args.append(kind)
        sql += " ORDER BY ts ASC LIMIT ?"
        args.append(limit)
        return [Hit(int(r["id"]), r["text"], r["kind"], 1.0, r["ts"], r["session"])
                for r in self.db.execute(sql, args)]

    def replay(self, limit: int = 400) -> list[tuple[str, str]]:
        """This session's user and assistant turns, oldest first.

        Only the conversation itself. Tool calls are deliberately not replayed:
        their call ids are not stored, and a tool message without the
        assistant tool_call that produced it is a malformed exchange that most
        chat templates reject outright. The content is still reachable through
        `recall`, which is the honest way to offer it.
        """
        rows = self.db.execute(
            "SELECT role, text FROM entries "
            "WHERE session=? AND kind='turn' AND role IN ('user','assistant') "
            "ORDER BY ts ASC, id ASC LIMIT ?", (self.session, limit))
        return [(r["role"], r["text"]) for r in rows]

    def latest_session(self, cwd: str = "") -> str:
        """The most recently updated real session, optionally for one folder."""
        sql = ("SELECT s.id FROM sessions s "
               "WHERE s.id NOT LIKE '\_%' ESCAPE '\\' ")
        args: list = []
        if cwd:
            sql += "AND s.cwd=? "
            args.append(cwd)
        sql += "ORDER BY s.updated DESC LIMIT 1"
        row = self.db.execute(sql, args).fetchone()
        return str(row["id"]) if row else ""

    def sessions(self, limit: int = 30) -> list[dict]:
        # ids beginning with "_" are revo's own internal handles, never real
        # conversations, so they are hidden even if an older build wrote one.
        rows = self.db.execute(
            "SELECT s.*, (SELECT COUNT(*) FROM entries e WHERE e.session=s.id) n "
            "FROM sessions s WHERE s.id NOT LIKE '\_%' ESCAPE '\\' "
            "ORDER BY updated DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        n = self.db.execute("SELECT COUNT(*) c FROM entries").fetchone()["c"]
        nv = self.db.execute("SELECT COUNT(*) c FROM vectors").fetchone()["c"]
        ns = self.db.execute("SELECT COUNT(*) c FROM sessions").fetchone()["c"]
        return {"entries": n, "vectors": nv, "sessions": ns,
                "fts": self.has_fts, "db_mb": self.path.stat().st_size / 1e6
                if self.path.exists() else 0.0}

    def close(self) -> None:
        try:
            self.db.commit()
        except Exception:
            pass
        try:
            self.db.close()
        except Exception:
            pass

    def __enter__(self) -> "Memory":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        # On Windows an open sqlite handle keeps the file locked, which breaks
        # anything that tries to remove the directory afterwards.
        self.close()


_STOP = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "for", "of", "to",
    "in", "on", "at", "by", "with", "from", "as", "is", "are", "was", "were",
    "be", "been", "being", "do", "does", "did", "have", "has", "had", "i", "you",
    "it", "this", "that", "these", "those", "what", "which", "who", "how", "why",
    "when", "where", "can", "could", "would", "should", "will", "shall", "my",
    "me", "we", "us", "our", "your", "they", "them", "their", "not", "no", "yes",
    "so", "about", "into", "than", "too", "very", "just", "also", "any", "all",
}
