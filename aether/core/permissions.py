"""Permission policy: every tool call is classified by risk and either allowed, sent for approval, or denied."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable

from .audit import AuditLog


class Risk(StrEnum):
    READ_LOCAL = "read_local"              # read files inside allowed roots
    WRITE_LOCAL = "write_local"            # create files inside the workspace
    EXECUTE_SANDBOXED = "execute_sandboxed"  # run code in the isolated sandbox (no network)
    NETWORK_READ = "network_read"          # fetch public data from the internet
    DESTRUCTIVE = "destructive"            # overwrite / delete data
    EXTERNAL = "external"                  # publish, send, or otherwise act outside this machine
    SYSTEM = "system"                      # anything outside the sandbox on the host


class Decision(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


DEFAULT_POLICY: dict[Risk, Decision] = {
    Risk.READ_LOCAL: Decision.ALLOW,
    Risk.WRITE_LOCAL: Decision.ALLOW,
    Risk.EXECUTE_SANDBOXED: Decision.ALLOW,
    Risk.NETWORK_READ: Decision.ASK,
    Risk.DESTRUCTIVE: Decision.ASK,
    Risk.EXTERNAL: Decision.ASK,
    Risk.SYSTEM: Decision.ASK,
}


@dataclass(frozen=True)
class ActionRequest:
    tool: str
    risk: Risk
    summary: str
    params: dict[str, Any] = field(default_factory=dict)


class PermissionDenied(Exception):
    pass


Approver = Callable[[ActionRequest], bool]


def deny_all(_: ActionRequest) -> bool:
    """Safe default for unattended runs: anything that needs approval is refused."""
    return False


def console_approver(req: ActionRequest) -> bool:
    print(f"\n[AETHER] Prośba o zgodę — narzędzie '{req.tool}' ({req.risk}):\n  {req.summary}")
    return input("Zezwolić? [t/N] ").strip().lower() in {"t", "tak", "y", "yes"}


class PermissionPolicy:
    def __init__(
        self,
        defaults: dict[Risk, Decision] | None = None,
        tool_overrides: dict[str, Decision] | None = None,
        approver: Approver = deny_all,
        audit: AuditLog | None = None,
    ):
        self.defaults = {**DEFAULT_POLICY, **(defaults or {})}
        self.tool_overrides = dict(tool_overrides or {})
        self.approver = approver
        self.audit = audit

    def decide(self, req: ActionRequest) -> Decision:
        override = self.tool_overrides.get(req.tool)
        base = self.defaults[req.risk]
        if override is None:
            return base
        # An override may tighten any risk, but can never loosen past ASK for
        # destructive, external or host-level actions.
        if req.risk in (Risk.DESTRUCTIVE, Risk.EXTERNAL, Risk.SYSTEM) and override is Decision.ALLOW:
            return Decision.ASK
        return override

    def authorize(self, req: ActionRequest, actor: str = "aether") -> None:
        decision = self.decide(req)
        approved = decision is Decision.ALLOW or (decision is Decision.ASK and self.approver(req))
        if self.audit:
            self.audit.record(actor, "authorize", tool=req.tool, risk=req.risk, decision=decision,
                              approved=approved, summary=req.summary)
        if not approved:
            raise PermissionDenied(f"{req.tool}: {decision} ({req.risk}) — {req.summary}")
