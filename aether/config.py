"""Runtime configuration. Everything AETHER writes lives under AETHER_HOME (default ~/.aether)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Config:
    home: Path
    # Extra directories tools may read (never write). The workspace is always readable and writable.
    readable_roots: tuple[Path, ...] = field(default_factory=tuple)

    @classmethod
    def load(cls, home: str | Path | None = None) -> "Config":
        root = Path(home or os.environ.get("AETHER_HOME") or Path.home() / ".aether").expanduser().resolve()
        cfg = cls(home=root)
        cfg.ensure_dirs()
        return cfg

    @property
    def data_dir(self) -> Path:
        return self.home / "data"

    @property
    def workspace(self) -> Path:
        return self.home / "workspace"

    @property
    def memory_db(self) -> Path:
        return self.data_dir / "memory.sqlite3"

    @property
    def audit_log(self) -> Path:
        return self.data_dir / "audit.jsonl"

    @property
    def killswitch_file(self) -> Path:
        return self.home / "STOP"

    @property
    def models_file(self) -> Path:
        return self.home / "models.toml"

    @property
    def knowledge_db(self) -> Path:
        return self.data_dir / "knowledge.sqlite3"

    @property
    def corpus_dir(self) -> Path:
        return self.home / "corpus"

    @property
    def tokenizer_path(self) -> Path:
        return self.home / "tokenizer" / "aether-bpe.json"

    @property
    def datasets_dir(self) -> Path:
        return self.home / "datasets"

    @property
    def runs_dir(self) -> Path:
        return self.home / "runs"

    def ensure_dirs(self) -> None:
        for d in (self.home, self.data_dir, self.workspace):
            d.mkdir(parents=True, exist_ok=True)
