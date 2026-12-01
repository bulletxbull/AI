"""Registry backend for AETHER's own model. Importing this module does not import torch."""
from __future__ import annotations

from pathlib import Path
from typing import Any


class LocalLMBackend:
    """Implements the LLMBackend protocol (aether.models.backend) with AETHER's own model."""

    def __init__(self, name: str, run_dir: str | Path, checkpoint: str = "best.pt"):
        self.name, self.run_dir, self.checkpoint = name, Path(run_dir), checkpoint
        self._lm = None

    def _get(self):
        if self._lm is None:
            from .inference import LocalLM  # torch is imported only when the model is first used
            self._lm = LocalLM(self.run_dir, self.checkpoint)
        return self._lm

    def available(self) -> bool:
        return (self.run_dir / self.checkpoint).exists() and (self.run_dir / "tokenizer.json").exists()

    def chat(self, messages: list[dict[str, Any]], **params: Any) -> dict[str, Any]:
        return {"role": "assistant", "content": self._get().chat(messages, **params)}

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._get().embed(texts)
