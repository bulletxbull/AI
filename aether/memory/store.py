"""Multi-level memory.

Working memory  — `WorkingMemory`: bounded, in-process, per task; never persisted.
Long-term memory — `MemoryStore`: SQLite with three kinds of record:
    semantic    facts, definitions, relations between concepts
    episodic    what was done, what was decided, how it turned out
    procedural  learned procedures with a success/failure track record

Knowledge is never silently overwritten: a correction `supersede`s the old
record (kept for provenance), a wrong record is `retract`ed with a reason,
and time-limited facts `expire`. Search uses SQLite FTS5 (BM25) weighted by
confidence. Vector search is NOT implemented yet (needs an embedding model).
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable


class Kind(StrEnum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"
    PROCEDURAL = "procedural"


class Status(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    RETRACTED = "retracted"
    EXPIRED = "expired"


@dataclass
class Memory:
    id: int
    kind: Kind
    content: str
    subject: str
    confidence: float
    sources: list[str]
    created: float
    updated: float
    valid_until: float | None
    status: Status
    superseded_by: int | None
    meta: dict[str, Any] = field(default_factory=dict)


SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL CHECK (kind IN ('semantic','episodic','procedural')),
    content TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    sources TEXT NOT NULL DEFAULT '[]',
    created REAL NOT NULL,
    updated REAL NOT NULL,
    valid_until REAL,
    status TEXT NOT NULL DEFAULT 'active',
    superseded_by INTEGER REFERENCES memories(id),
    meta TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_mem_kind_status ON memories(kind, status);
CREATE INDEX IF NOT EXISTS idx_mem_subject ON memories(subject);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
    content, subject, content='memories', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS mem_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, content, subject) VALUES (new.id, new.content, new.subject);
END;
CREATE TRIGGER IF NOT EXISTS mem_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, subject) VALUES ('delete', old.id, old.content, old.subject);
END;
CREATE TRIGGER IF NOT EXISTS mem_au AFTER UPDATE OF content, subject ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, content, subject) VALUES ('delete', old.id, old.content, old.subject);
    INSERT INTO memories_fts(rowid, content, subject) VALUES (new.id, new.content, new.subject);
END;
"""


def _fts_query(text: str) -> str:
    terms = re.findall(r"\w+", text, flags=re.UNICODE)
    return " OR ".join(f'"{t}"' for t in terms)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


class MemoryStore:
    def __init__(self, path: str | Path = ":memory:"):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # ---------- basic CRUD ----------

    def add(self, kind: Kind | str, content: str, *, subject: str = "", confidence: float = 0.5,
            sources: Iterable[str] = (), valid_until: float | None = None, meta: dict | None = None) -> int:
        if not content.strip():
            raise ValueError("empty memory content")
        now = time.time()
        with self.db:
            cur = self.db.execute(
                "INSERT INTO memories (kind, content, subject, confidence, sources, created, updated, valid_until, meta)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (Kind(kind), content.strip(), subject, float(confidence), json.dumps(sorted(set(sources))),
                 now, now, valid_until, json.dumps(meta or {}, ensure_ascii=False)),
            )
        return cur.lastrowid

    def get(self, memory_id: int) -> Memory | None:
        row = self.db.execute("SELECT * FROM memories WHERE id = ?", (memory_id,)).fetchone()
        return self._row(row) if row else None

    def _row(self, r: sqlite3.Row) -> Memory:
        return Memory(id=r["id"], kind=Kind(r["kind"]), content=r["content"], subject=r["subject"],
                      confidence=r["confidence"], sources=json.loads(r["sources"]), created=r["created"],
                      updated=r["updated"], valid_until=r["valid_until"], status=Status(r["status"]),
                      superseded_by=r["superseded_by"], meta=json.loads(r["meta"]))

    def search(self, query: str, *, kinds: Iterable[Kind | str] | None = None, subject: str | None = None,
               include_inactive: bool = False, limit: int = 10) -> list[Memory]:
        q = _fts_query(query)
        if not q:
            return []
        sql = ["SELECT m.*, bm25(memories_fts) AS rank FROM memories_fts JOIN memories m ON m.id = memories_fts.rowid",
               "WHERE memories_fts MATCH ?"]
        args: list[Any] = [q]
        if not include_inactive:
            sql.append("AND m.status = 'active' AND (m.valid_until IS NULL OR m.valid_until > ?)")
            args.append(time.time())
        if kinds:
            ks = [Kind(k).value for k in kinds]
            sql.append(f"AND m.kind IN ({','.join('?' * len(ks))})")
            args += ks
        if subject is not None:
            sql.append("AND m.subject = ?")
            args.append(subject)
        # bm25() is lower-is-better (negative); scale relevance by confidence.
        sql.append("ORDER BY rank * (0.5 + m.confidence) LIMIT ?")
        args.append(limit)
        return [self._row(r) for r in self.db.execute(" ".join(sql), args)]

    # ---------- knowledge maintenance ----------

    def supersede(self, old_id: int, new_content: str, *, reason: str, confidence: float | None = None,
                  sources: Iterable[str] = ()) -> int:
        old = self.get(old_id)
        if old is None:
            raise KeyError(old_id)
        if old.status is not Status.ACTIVE:
            raise ValueError(f"memory {old_id} is {old.status}, cannot supersede")
        new_id = self.add(old.kind, new_content, subject=old.subject,
                          confidence=old.confidence if confidence is None else confidence,
                          sources=sources, valid_until=None,
                          meta={**old.meta, "supersedes": old_id, "reason": reason})
        with self.db:
            self.db.execute("UPDATE memories SET status='superseded', superseded_by=?, updated=? WHERE id=?",
                            (new_id, time.time(), old_id))
        return new_id

    def retract(self, memory_id: int, reason: str) -> None:
        m = self.get(memory_id)
        if m is None:
            raise KeyError(memory_id)
        with self.db:
            self.db.execute("UPDATE memories SET status='retracted', meta=?, updated=? WHERE id=?",
                            (json.dumps({**m.meta, "retracted_reason": reason}, ensure_ascii=False),
                             time.time(), memory_id))

    def update_confidence(self, memory_id: int, confidence: float, source: str | None = None) -> None:
        m = self.get(memory_id)
        if m is None:
            raise KeyError(memory_id)
        sources = sorted(set(m.sources) | ({source} if source else set()))
        with self.db:
            self.db.execute("UPDATE memories SET confidence=?, sources=?, updated=? WHERE id=?",
                            (max(0.0, min(1.0, confidence)), json.dumps(sources), time.time(), memory_id))

    def expire_stale(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        with self.db:
            cur = self.db.execute("UPDATE memories SET status='expired', updated=? "
                                  "WHERE status='active' AND valid_until IS NOT NULL AND valid_until <= ?", (now, now))
        return cur.rowcount

    def consolidate(self) -> int:
        """Merge active records with identical kind/subject/normalized content. Returns how many were merged away."""
        groups: dict[tuple, list[Memory]] = {}
        for r in self.db.execute("SELECT * FROM memories WHERE status='active' ORDER BY id"):
            m = self._row(r)
            groups.setdefault((m.kind, m.subject, _norm(m.content)), []).append(m)
        merged = 0
        for dupes in groups.values():
            if len(dupes) < 2:
                continue
            keep, rest = dupes[0], dupes[1:]
            sources = set(keep.sources)
            conf = keep.confidence
            for d in rest:
                sources |= set(d.sources)
                conf = max(conf, d.confidence)
            with self.db:
                self.db.execute("UPDATE memories SET sources=?, confidence=?, updated=? WHERE id=?",
                                (json.dumps(sorted(sources)), conf, time.time(), keep.id))
                for d in rest:
                    self.db.execute("UPDATE memories SET status='superseded', superseded_by=?, updated=? WHERE id=?",
                                    (keep.id, time.time(), d.id))
            merged += len(rest)
        return merged

    def forget(self, memory_id: int) -> None:
        """Hard delete. Prefer retract(); use this for data that must not be kept at all."""
        with self.db:
            self.db.execute("UPDATE memories SET superseded_by=NULL WHERE superseded_by=?", (memory_id,))
            self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,))

    # ---------- episodic & procedural helpers ----------

    def record_episode(self, task: str, decision: str, outcome: str, success: bool,
                       subject: str = "", details: dict | None = None) -> int:
        content = f"Zadanie: {task}\nDecyzja: {decision}\nWynik: {outcome}"
        return self.add(Kind.EPISODIC, content, subject=subject, confidence=1.0,
                        meta={"task": task, "decision": decision, "outcome": outcome,
                              "success": success, **(details or {})})

    def record_procedure(self, name: str, steps: list[str], subject: str = "") -> int:
        content = name + "\n" + "\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps))
        return self.add(Kind.PROCEDURAL, content, subject=subject, confidence=0.5,
                        meta={"name": name, "steps": steps, "successes": 0, "failures": 0})

    def report_procedure_result(self, memory_id: int, success: bool) -> float:
        """Update a procedure's track record; confidence is the Beta(1,1) posterior mean of its success rate."""
        m = self.get(memory_id)
        if m is None or m.kind is not Kind.PROCEDURAL:
            raise KeyError(memory_id)
        s = m.meta.get("successes", 0) + (1 if success else 0)
        f = m.meta.get("failures", 0) + (0 if success else 1)
        conf = (s + 1) / (s + f + 2)
        with self.db:
            self.db.execute("UPDATE memories SET confidence=?, meta=?, updated=? WHERE id=?",
                            (conf, json.dumps({**m.meta, "successes": s, "failures": f}, ensure_ascii=False),
                             time.time(), memory_id))
        return conf

    def stats(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for r in self.db.execute("SELECT kind, status, COUNT(*) AS n FROM memories GROUP BY kind, status"):
            out.setdefault(r["kind"], {})[r["status"]] = r["n"]
        return out


class WorkingMemory:
    """Bounded scratchpad for the current task. Oldest items fall out first; pinned items never do."""

    def __init__(self, max_items: int = 50):
        self.max_items = max_items
        self.pinned: list[str] = []
        self.items: deque[str] = deque(maxlen=max_items)

    def pin(self, item: str) -> None:
        self.pinned.append(item)

    def add(self, item: str) -> None:
        self.items.append(item)

    def clear(self) -> None:
        self.pinned.clear()
        self.items.clear()

    def render(self) -> str:
        return "\n".join([*self.pinned, *self.items])
