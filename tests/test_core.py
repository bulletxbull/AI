import json
import tempfile
import unittest
from pathlib import Path

from aether.core.audit import AuditLog
from aether.core.capabilities import CAPABILITIES, Status
from aether.core.killswitch import Halted, KillSwitch
from aether.core.permissions import ActionRequest, Decision, PermissionDenied, PermissionPolicy, Risk


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "audit.jsonl"

    def tearDown(self):
        self.dir.cleanup()

    def test_chain_verifies_and_survives_reopen(self):
        log = AuditLog(self.path)
        log.record("aether", "a", x=1)
        log.record("aether", "b", obj=Path("/x"))  # non-JSON value is normalized
        log2 = AuditLog(self.path)
        e = log2.record("user", "c")
        self.assertEqual(e["seq"], 3)
        self.assertEqual(log2.verify(), (True, None))

    def test_tampering_detected(self):
        log = AuditLog(self.path)
        for i in range(3):
            log.record("aether", "step", i=i)
        lines = self.path.read_text().splitlines()
        entry = json.loads(lines[1])
        entry["details"]["i"] = 99
        lines[1] = json.dumps(entry)
        self.path.write_text("\n".join(lines) + "\n")
        self.assertEqual(log.verify(), (False, 2))

    def test_deletion_detected(self):
        log = AuditLog(self.path)
        for i in range(3):
            log.record("aether", "step", i=i)
        lines = self.path.read_text().splitlines()
        self.path.write_text("\n".join([lines[0], lines[2]]) + "\n")
        self.assertFalse(log.verify()[0])


class PermissionTest(unittest.TestCase):
    def req(self, risk, tool="t"):
        return ActionRequest(tool=tool, risk=risk, summary="s")

    def test_defaults(self):
        pol = PermissionPolicy()
        self.assertIs(pol.decide(self.req(Risk.READ_LOCAL)), Decision.ALLOW)
        self.assertIs(pol.decide(self.req(Risk.DESTRUCTIVE)), Decision.ASK)
        self.assertIs(pol.decide(self.req(Risk.EXTERNAL)), Decision.ASK)

    def test_ask_uses_approver_and_default_denies(self):
        with self.assertRaises(PermissionDenied):
            PermissionPolicy().authorize(self.req(Risk.DESTRUCTIVE))
        PermissionPolicy(approver=lambda r: True).authorize(self.req(Risk.DESTRUCTIVE))

    def test_override_cannot_auto_allow_dangerous(self):
        pol = PermissionPolicy(tool_overrides={"rm": Decision.ALLOW, "cat": Decision.DENY})
        self.assertIs(pol.decide(self.req(Risk.DESTRUCTIVE, "rm")), Decision.ASK)
        self.assertIs(pol.decide(self.req(Risk.READ_LOCAL, "cat")), Decision.DENY)


class KillSwitchTest(unittest.TestCase):
    def test_engage_release(self):
        with tempfile.TemporaryDirectory() as d:
            ks = KillSwitch(Path(d) / "STOP")
            ks.check()
            ks.engage("test")
            with self.assertRaises(Halted):
                ks.check()
            ks.release()
            ks.check()


class CapabilityProfileTest(unittest.TestCase):
    def test_claimed_capabilities_exist(self):
        import importlib
        for c in CAPABILITIES:
            if c.status in (Status.IMPLEMENTED, Status.PARTIAL):
                self.assertIsNotNone(c.module, c.key)
                try:
                    importlib.import_module(c.module)
                except ModuleNotFoundError as e:
                    # an optional dependency (torch, numpy, aether_native) missing in this Python is fine;
                    # a missing AETHER module is not
                    if e.name == c.module or (e.name or "").startswith("aether."):
                        self.fail(f"{c.key} claims {c.status} but {c.module} does not exist")
            else:
                self.assertIsNone(c.module, f"{c.key} is not implemented but names a module")


if __name__ == "__main__":
    unittest.main()
