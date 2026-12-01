"""Append-only, hash-chained action log.

Every entry contains the hash of the previous one, so editing or deleting a past
entry is detectable with `verify()`. This is tamper-evidence, not tamper-proofing:
a process with write access can rewrite the whole chain, which is why the log
should eventually be mirrored somewhere AETHER cannot write.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterator

GENESIS = "0" * 64


def _normalize(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str, ensure_ascii=False))


def _digest(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    raw = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._seq, self._prev = self._load_tail()

    def _load_tail(self) -> tuple[int, str]:
        last = None
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        last = line
        if last is None:
            return 0, GENESIS
        entry = json.loads(last)
        return entry["seq"], entry["hash"]

    def record(self, actor: str, action: str, **details: Any) -> dict[str, Any]:
        with self._lock:
            entry = {
                "seq": self._seq + 1,
                "ts": time.time(),
                "actor": actor,
                "action": action,
                "details": _normalize(details),
                "prev": self._prev,
            }
            entry["hash"] = _digest(entry)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._seq, self._prev = entry["seq"], entry["hash"]
            return entry

    def entries(self) -> Iterator[dict[str, Any]]:
        if not self.path.exists():
            return
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def verify(self) -> tuple[bool, int | None]:
        """Return (ok, seq of the first broken entry or None)."""
        prev, expected_seq = GENESIS, 1
        for entry in self.entries():
            if entry.get("seq") != expected_seq or entry.get("prev") != prev or _digest(entry) != entry.get("hash"):
                return False, entry.get("seq", expected_seq)
            prev, expected_seq = entry["hash"], expected_seq + 1
        return True, None
