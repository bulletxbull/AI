"""Tool interface and registry. Every invocation goes through: kill switch → permission policy → audit log."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..config import Config
from ..core.audit import AuditLog
from ..core.killswitch import Halted, KillSwitch
from ..core.permissions import ActionRequest, PermissionDenied, PermissionPolicy, Risk


@dataclass
class ToolResult:
    ok: bool
    output: str = ""
    error: str = ""
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolContext:
    config: Config
    audit: AuditLog
    policy: PermissionPolicy
    killswitch: KillSwitch


class Tool(ABC):
    name: str
    description: str
    # JSON-schema-like description of parameters, used later for model tool-calling.
    parameters: dict[str, Any] = {}

    @abstractmethod
    def risk(self, ctx: ToolContext, **kwargs: Any) -> Risk:
        """Risk can depend on the arguments (e.g. writing a new file vs overwriting one)."""

    @abstractmethod
    def summarize(self, **kwargs: Any) -> str:
        """Human-readable one-liner shown in approval prompts and the audit log."""

    @abstractmethod
    def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult: ...


class ToolRegistry:
    def __init__(self, ctx: ToolContext):
        self.ctx = ctx
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self._tools)

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def invoke(self, name: str, actor: str = "aether", **kwargs: Any) -> ToolResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, error=f"unknown tool: {name}")
        audit = self.ctx.audit
        try:
            self.ctx.killswitch.check()
            req = ActionRequest(tool=name, risk=tool.risk(self.ctx, **kwargs),
                                summary=tool.summarize(**kwargs), params=kwargs)
            self.ctx.policy.authorize(req, actor=actor)
        except (Halted, PermissionDenied, ValueError) as e:
            audit.record(actor, "tool_refused", tool=name, reason=str(e))
            return ToolResult(False, error=str(e))

        start = time.monotonic()
        try:
            result = tool.run(self.ctx, **kwargs)
        except Halted as e:
            result = ToolResult(False, error=str(e))
        except Exception as e:  # a tool failure must never crash the agent
            result = ToolResult(False, error=f"{type(e).__name__}: {e}")
        audit.record(actor, "tool_result", tool=name, ok=result.ok,
                     seconds=round(time.monotonic() - start, 3),
                     error=result.error[:500], output_chars=len(result.output))
        return result
