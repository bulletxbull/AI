"""Command line: python -m aether <command>"""
from __future__ import annotations

import argparse
import json
import sys

from .config import Config
from .core.audit import AuditLog
from .core.capabilities import CAPABILITIES, Status, probe
from .core.killswitch import KillSwitch
from .core.permissions import console_approver


def cmd_status(cfg: Config, _args) -> int:
    marks = {Status.IMPLEMENTED: "✔", Status.PARTIAL: "◐", Status.NOT_IMPLEMENTED: "✘"}
    print(f"AETHER_HOME: {cfg.home}")
    print("STOP: " + ("ZAŁĄCZONY" if KillSwitch(cfg.killswitch_file).engaged() else "nie"))
    for k, v in probe().items():
        print(f"{k}: {v}")
    print("\nMożliwości:")
    for c in CAPABILITIES:
        print(f"  {marks[c.status]} {c.key:32} {c.note}")
    return 0


def cmd_stop(cfg: Config, args) -> int:
    KillSwitch(cfg.killswitch_file).engage(args.reason)
    AuditLog(cfg.audit_log).record("user", "killswitch_engaged", reason=args.reason)
    print("STOP załączony. Wszystkie wywołania narzędzi będą odrzucane do `resume`.")
    return 0


def cmd_resume(cfg: Config, _args) -> int:
    KillSwitch(cfg.killswitch_file).release()
    AuditLog(cfg.audit_log).record("user", "killswitch_released")
    print("STOP zwolniony.")
    return 0


def cmd_audit(cfg: Config, args) -> int:
    log = AuditLog(cfg.audit_log)
    ok, bad = log.verify()
    if args.tail:
        for e in list(log.entries())[-args.tail:]:
            print(json.dumps({k: e[k] for k in ("seq", "actor", "action", "details")}, ensure_ascii=False))
    print("Łańcuch dziennika: " + ("OK" if ok else f"USZKODZONY od wpisu {bad}"))
    return 0 if ok else 1


def cmd_memory(cfg: Config, args) -> int:
    from .memory.store import MemoryStore
    store = MemoryStore(cfg.memory_db)
    if args.query:
        for m in store.search(" ".join(args.query)):
            print(f"#{m.id} [{m.kind} conf={m.confidence:.2f}] {m.content[:200]}")
    else:
        print(json.dumps(store.stats(), indent=1))
    return 0


def cmd_tool(cfg: Config, args) -> int:
    from .runtime import Runtime
    rt = Runtime.create(cfg, approver=console_approver)
    res = rt.tools.invoke(args.name, actor="user", **json.loads(args.params))
    print(res.output)
    if not res.ok:
        print(f"[błąd] {res.error}", file=sys.stderr)
    return 0 if res.ok else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="aether")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="profil możliwości i stan systemu")
    s = sub.add_parser("stop", help="awaryjne zatrzymanie")
    s.add_argument("reason", nargs="?", default="manual stop")
    sub.add_parser("resume", help="zwolnienie STOP")
    a = sub.add_parser("audit", help="weryfikacja dziennika działań")
    a.add_argument("--tail", type=int, default=0)
    m = sub.add_parser("memory", help="statystyki lub wyszukiwanie w pamięci")
    m.add_argument("query", nargs="*")
    t = sub.add_parser("tool", help='wywołanie narzędzia, np. tool python_exec \'{"code":"print(1)"}\'')
    t.add_argument("name")
    t.add_argument("params", nargs="?", default="{}")
    args = p.parse_args(argv)
    cfg = Config.load()
    handler = {"status": cmd_status, "stop": cmd_stop, "resume": cmd_resume,
               "audit": cmd_audit, "memory": cmd_memory, "tool": cmd_tool}[args.cmd]
    return handler(cfg, args)


if __name__ == "__main__":
    sys.exit(main())
