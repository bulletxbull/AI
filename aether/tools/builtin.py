"""Built-in tools: sandboxed code execution and workspace-scoped file access."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from ..core.permissions import Risk
from .base import Tool, ToolContext, ToolRegistry, ToolResult
from .sandbox import Limits, Sandbox


def _resolve_inside(path: str, roots: list[Path]) -> Path:
    """Resolve `path` (relative paths are relative to the first root) and require it to stay inside a root.
    resolve() follows symlinks, so a link pointing outside the roots is rejected too."""
    p = Path(path)
    if not p.is_absolute():
        p = roots[0] / p
    p = p.resolve()
    for root in roots:
        if p.is_relative_to(root.resolve()):
            return p
    raise ValueError(f"path outside allowed roots: {path}")


def _sandbox_result(res) -> ToolResult:
    parts = [res.stdout]
    if res.stderr:
        parts.append(f"[stderr]\n{res.stderr}")
    status = "timed out" if res.timed_out else "halted" if res.halted else f"exit {res.returncode}"
    return ToolResult(res.ok, output="\n".join(p for p in parts if p),
                      error="" if res.ok else status, meta={"returncode": res.returncode})


class PythonExec(Tool):
    name = "python_exec"
    description = "Run a Python 3 script in an isolated sandbox without network access. Working dir is the workspace."
    parameters = {"code": {"type": "string"}, "timeout": {"type": "number", "default": 60}}

    def risk(self, ctx, **kw):
        return Risk.EXECUTE_SANDBOXED

    def summarize(self, code: str = "", **kw):
        first = code.strip().splitlines()[0] if code.strip() else ""
        return f"Python w sandboxie ({len(code)} znaków): {first[:80]}"

    def run(self, ctx: ToolContext, code: str, timeout: float = 60, **kw) -> ToolResult:
        script = ctx.config.workspace / f".run_{uuid.uuid4().hex[:8]}.py"
        script.write_text(code, encoding="utf-8")
        try:
            res = Sandbox(ctx.config.workspace, ctx.killswitch).run(
                ["python3", "-I", f"/work/{script.name}"], Limits(wall_seconds=timeout))
        finally:
            script.unlink(missing_ok=True)
        return _sandbox_result(res)


class ShellExec(Tool):
    name = "shell_exec"
    description = "Run a shell command in an isolated sandbox without network access. Working dir is the workspace."
    parameters = {"command": {"type": "string"}, "timeout": {"type": "number", "default": 60}}

    def risk(self, ctx, **kw):
        return Risk.EXECUTE_SANDBOXED

    def summarize(self, command: str = "", **kw):
        return f"Powłoka w sandboxie: {command[:120]}"

    def run(self, ctx: ToolContext, command: str, timeout: float = 60, **kw) -> ToolResult:
        res = Sandbox(ctx.config.workspace, ctx.killswitch).run(["/bin/sh", "-c", command], Limits(wall_seconds=timeout))
        return _sandbox_result(res)


class ReadFile(Tool):
    name = "read_file"
    description = "Read a text file from the workspace or another configured readable directory."
    parameters = {"path": {"type": "string"}, "max_chars": {"type": "integer", "default": 50_000}}

    def _roots(self, ctx):
        return [ctx.config.workspace, *ctx.config.readable_roots]

    def risk(self, ctx, path: str = "", **kw):
        _resolve_inside(path, self._roots(ctx))
        return Risk.READ_LOCAL

    def summarize(self, path: str = "", **kw):
        return f"Odczyt pliku {path}"

    def run(self, ctx, path: str, max_chars: int = 50_000, **kw):
        p = _resolve_inside(path, self._roots(ctx))
        text = p.read_text(encoding="utf-8", errors="replace")
        return ToolResult(True, output=text[:max_chars], meta={"truncated": len(text) > max_chars})


class ListDir(Tool):
    name = "list_dir"
    description = "List a directory inside the workspace or another readable directory."
    parameters = {"path": {"type": "string", "default": "."}}

    def risk(self, ctx, path: str = ".", **kw):
        _resolve_inside(path, [ctx.config.workspace, *ctx.config.readable_roots])
        return Risk.READ_LOCAL

    def summarize(self, path: str = ".", **kw):
        return f"Lista katalogu {path}"

    def run(self, ctx, path: str = ".", **kw):
        p = _resolve_inside(path, [ctx.config.workspace, *ctx.config.readable_roots])
        lines = [f"{c.name}{'/' if c.is_dir() else ''}" for c in sorted(p.iterdir()) if not c.name.startswith(".run_")]
        return ToolResult(True, output="\n".join(lines))


class WriteFile(Tool):
    name = "write_file"
    description = "Write a text file inside the workspace. Overwriting an existing file requires approval."
    parameters = {"path": {"type": "string"}, "content": {"type": "string"}}

    def risk(self, ctx, path: str = "", **kw):
        p = _resolve_inside(path, [ctx.config.workspace])
        return Risk.DESTRUCTIVE if p.exists() else Risk.WRITE_LOCAL

    def summarize(self, path: str = "", content: str = "", **kw):
        return f"Zapis {len(content)} znaków do {path}"

    def run(self, ctx, path: str, content: str, **kw):
        p = _resolve_inside(path, [ctx.config.workspace])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return ToolResult(True, output=f"wrote {p.relative_to(ctx.config.workspace)}")


class DeleteFile(Tool):
    name = "delete_file"
    description = "Delete a file inside the workspace (requires approval)."
    parameters = {"path": {"type": "string"}}

    def risk(self, ctx, path: str = "", **kw):
        _resolve_inside(path, [ctx.config.workspace])
        return Risk.DESTRUCTIVE

    def summarize(self, path: str = "", **kw):
        return f"Usunięcie pliku {path}"

    def run(self, ctx, path: str, **kw):
        p = _resolve_inside(path, [ctx.config.workspace])
        if p == ctx.config.workspace.resolve() or p.is_dir():
            return ToolResult(False, error="refusing to delete a directory")
        p.unlink()
        return ToolResult(True, output=f"deleted {p.relative_to(ctx.config.workspace)}")


BUILTIN_TOOLS: tuple[type[Tool], ...] = (PythonExec, ShellExec, ReadFile, ListDir, WriteFile, DeleteFile)


def register_builtins(registry: ToolRegistry) -> None:
    for cls in BUILTIN_TOOLS:
        registry.register(cls())
