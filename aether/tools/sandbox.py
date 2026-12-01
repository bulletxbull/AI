"""Isolated code execution with bubblewrap.

The child gets: read-only /usr, a private writable workspace mounted at /work,
fresh pid/net/ipc/uts/user namespaces (so no network at all), no capabilities,
an empty environment, and CPU / memory / file-size limits via prlimit.
Wall-clock timeout and the kill switch are enforced by polling from the parent.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from ..core.killswitch import KillSwitch, kill_tree


@dataclass(frozen=True)
class Limits:
    cpu_seconds: int = 30
    wall_seconds: float = 60.0
    memory_mb: int = 1024
    max_file_mb: int = 64        # largest file the child may write (also caps stdout/stderr)
    max_output_chars: int = 20_000


@dataclass
class SandboxResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    halted: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out and not self.halted


def sandbox_available() -> bool:
    return shutil.which("bwrap") is not None and shutil.which("prlimit") is not None


class Sandbox:
    def __init__(self, workspace: str | Path, killswitch: KillSwitch | None = None):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.killswitch = killswitch

    def _command(self, argv: list[str], limits: Limits) -> list[str]:
        mb = 1024 * 1024
        prlimit = [
            "prlimit",
            f"--cpu={limits.cpu_seconds}",
            f"--as={limits.memory_mb * mb}",
            f"--fsize={limits.max_file_mb * mb}",
            "--core=0",
            "--",
        ]
        bwrap = [
            "bwrap",
            "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/bin", "/bin",
            "--symlink", "usr/sbin", "/sbin",
            "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib64", "/lib64",
            "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
            "--ro-bind-try", "/etc/ld.so.cache", "/etc/ld.so.cache",
            "--proc", "/proc",
            "--dev", "/dev",
            "--tmpfs", "/tmp",
            "--bind", str(self.workspace), "/work",
            "--chdir", "/work",
            "--unshare-all",
            "--cap-drop", "ALL",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--setenv", "PATH", "/usr/bin:/bin",
            "--setenv", "HOME", "/work",
            "--setenv", "LANG", "C.UTF-8",
            "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
            "--",
        ]
        return prlimit + bwrap + argv

    def run(self, argv: list[str], limits: Limits = Limits(), stdin: str | None = None) -> SandboxResult:
        if not sandbox_available():
            raise RuntimeError("bubblewrap (bwrap) and prlimit are required for sandboxed execution")
        if self.killswitch:
            self.killswitch.check()

        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(
                self._command(argv, limits),
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=out,
                stderr=err,
                start_new_session=True,
            )
            if self.killswitch:
                self.killswitch.register(proc)
            timed_out = halted = False
            try:
                if stdin is not None:
                    try:
                        proc.stdin.write(stdin.encode())
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass
                deadline = time.monotonic() + limits.wall_seconds
                while proc.poll() is None:
                    if self.killswitch and self.killswitch.engaged():
                        halted = True
                        break
                    if time.monotonic() > deadline:
                        timed_out = True
                        break
                    time.sleep(0.05)
            finally:
                kill_tree(proc)
                proc.wait()
                if self.killswitch:
                    self.killswitch.unregister(proc)
                    # engage() in this process kills registered children directly, before the loop notices
                    halted = halted or (proc.returncode != 0 and self.killswitch.engaged())

            return SandboxResult(
                returncode=proc.returncode,
                stdout=_read_capped(out, limits.max_output_chars),
                stderr=_read_capped(err, limits.max_output_chars),
                timed_out=timed_out,
                halted=halted,
            )


def _read_capped(f, max_chars: int) -> str:
    f.seek(0)
    data = f.read(max_chars * 4 + 1).decode("utf-8", errors="replace")
    if len(data) > max_chars:
        return data[:max_chars] + f"\n…[output truncated at {max_chars} chars]"
    return data
