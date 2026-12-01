"""Wires the subsystems together."""
from __future__ import annotations

from dataclasses import dataclass

from .config import Config
from .core.audit import AuditLog
from .core.killswitch import KillSwitch
from .core.permissions import Approver, PermissionPolicy, deny_all
from .memory.store import MemoryStore
from .models.registry import ModelRegistry
from .tools.base import ToolContext, ToolRegistry
from .tools.builtin import register_builtins


@dataclass
class Runtime:
    config: Config
    audit: AuditLog
    killswitch: KillSwitch
    policy: PermissionPolicy
    tools: ToolRegistry
    memory: MemoryStore
    models: ModelRegistry

    @classmethod
    def create(cls, config: Config | None = None, approver: Approver = deny_all) -> "Runtime":
        config = config or Config.load()
        audit = AuditLog(config.audit_log)
        killswitch = KillSwitch(config.killswitch_file)
        policy = PermissionPolicy(approver=approver, audit=audit)
        tools = ToolRegistry(ToolContext(config, audit, policy, killswitch))
        register_builtins(tools)
        return cls(config, audit, killswitch, policy, tools, MemoryStore(config.memory_db),
                   ModelRegistry.from_toml(config.models_file, default_core_run=config.runs_dir / "main"))
