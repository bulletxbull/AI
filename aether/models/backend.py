"""Model backends.

AETHER talks to every model through the OpenAI-compatible HTTP API, which
llama.cpp's `llama-server`, Ollama (`/v1`), vLLM and most hosted providers
expose. Swapping a model means changing a URL / model name in models.toml —
no code changes.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol


class BackendError(RuntimeError):
    pass


class LLMBackend(Protocol):
    name: str

    def available(self) -> bool: ...
    def chat(self, messages: list[dict[str, Any]], **params: Any) -> dict[str, Any]: ...
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass
class OpenAICompatibleBackend:
    name: str
    base_url: str
    model: str = "default"
    api_key: str | None = None
    timeout: float = 300.0

    def _request(self, method: str, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        req = urllib.request.Request(self.base_url.rstrip("/") + path, method=method,
                                     data=json.dumps(body).encode() if body is not None else None)
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise BackendError(f"{self.name}: HTTP {e.code}: {e.read()[:500]!r}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise BackendError(f"{self.name}: unreachable at {self.base_url}: {e}") from e

    def available(self) -> bool:
        try:
            self._request("GET", "/models", timeout=2)
            return True
        except BackendError:
            return False

    def chat(self, messages: list[dict[str, Any]], **params: Any) -> dict[str, Any]:
        """Returns the assistant message dict (with 'content' and possibly 'tool_calls')."""
        data = self._request("POST", "/chat/completions", {"model": self.model, "messages": messages, **params})
        try:
            return data["choices"][0]["message"]
        except (KeyError, IndexError) as e:
            raise BackendError(f"{self.name}: unexpected response: {str(data)[:300]}") from e

    def embed(self, texts: list[str]) -> list[list[float]]:
        data = self._request("POST", "/embeddings", {"model": self.model, "input": texts})
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
