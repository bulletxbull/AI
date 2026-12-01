"""Specialist model registry. Roles map to backends; a missing specialist falls back to the core model.

The core model is AETHER's own (aether.lm), by default the training run in AETHER_HOME/runs/main.
Example models.toml:

    [core]
    type = "local"
    run_dir = "/home/user/.aether/runs/main"
    checkpoint = "best.pt"

    [code]               # another AETHER model trained as a specialist
    type = "local"
    run_dir = "/home/user/.aether/runs/code"

    [teacher]            # optional external model, OpenAI-compatible API
    base_url = "https://example.invalid/v1"
    model = "..."
    api_key_env = "TEACHER_API_KEY"
"""
from __future__ import annotations

import os
import tomllib
from enum import StrEnum
from pathlib import Path

from .backend import LLMBackend, OpenAICompatibleBackend


class Role(StrEnum):
    CORE = "core"
    MATH = "math"
    CODE = "code"
    VISION = "vision"
    EMBEDDING = "embedding"
    CLASSIFIER = "classifier"
    DOCUMENT = "document"
    TEACHER = "teacher"


# Roles that produce text and may stand in for one another. Embedding/vision/classifier are not interchangeable.
_FALLS_BACK_TO_CORE = {Role.MATH, Role.CODE, Role.DOCUMENT}


class ModelRegistry:
    def __init__(self):
        self._backends: dict[Role, LLMBackend] = {}

    def register(self, role: Role | str, backend: LLMBackend) -> None:
        self._backends[Role(role)] = backend

    def get(self, role: Role | str) -> LLMBackend:
        role = Role(role)
        if role in self._backends:
            return self._backends[role]
        if role in _FALLS_BACK_TO_CORE and Role.CORE in self._backends:
            return self._backends[Role.CORE]
        raise LookupError(f"no model configured for role '{role}'")

    def roles(self) -> dict[str, str]:
        return {r.value: getattr(b, "name", "?") for r, b in self._backends.items()}

    @classmethod
    def from_toml(cls, path: str | Path, default_core_run: str | Path | None = None) -> "ModelRegistry":
        reg = cls()
        p = Path(path)
        conf = tomllib.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        if "core" not in conf and default_core_run:
            conf["core"] = {"type": "local", "run_dir": str(default_core_run)}
        for role, spec in conf.items():
            if spec.get("type") == "local":
                from ..lm.backend import LocalLMBackend
                reg.register(role, LocalLMBackend(f"{role}:aether-local", spec["run_dir"],
                                                  spec.get("checkpoint", "best.pt")))
                continue
            key = spec.get("api_key_env")
            reg.register(role, OpenAICompatibleBackend(
                name=f"{role}:{spec.get('model', 'default')}",
                base_url=spec["base_url"],
                model=spec.get("model", "default"),
                api_key=os.environ.get(key) if key else None,
                timeout=float(spec.get("timeout", 300)),
            ))
        return reg
