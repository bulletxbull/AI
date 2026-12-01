"""Emergency stop.

The switch is a file (`AETHER_HOME/STOP`) so it can be engaged from another
process — `python -m aether stop` — while an agent is running. Every tool call
checks it, and sandboxed processes are polled and killed when it appears.
"""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path


class Halted(Exception):
    pass


class KillSwitch:
    def __init__(self, flag_path: str | Path):
        self.flag_path = Path(flag_path)
        self._procs: set[subprocess.Popen] = set()
        self._lock = threading.Lock()

    def engaged(self) -> bool:
        return self.flag_path.exists()

    def engage(self, reason: str = "") -> None:
        self.flag_path.write_text(f"{time.time()}\n{reason}\n", encoding="utf-8")
        with self._lock:
            procs = list(self._procs)
        for p in procs:
            kill_tree(p)

    def release(self) -> None:
        self.flag_path.unlink(missing_ok=True)

    def check(self) -> None:
        if self.engaged():
            raise Halted(f"Kill switch engaged ({self.flag_path})")

    def register(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.add(proc)

    def unregister(self, proc: subprocess.Popen) -> None:
        with self._lock:
            self._procs.discard(proc)


def kill_tree(proc: subprocess.Popen) -> None:
    """Kill a process started with start_new_session=True together with its group."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()
