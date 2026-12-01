import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

from aether.config import Config
from aether.runtime import Runtime
from aether.tools.sandbox import Limits, Sandbox, sandbox_available


def make_runtime(home, approver=lambda r: False):
    return Runtime.create(Config.load(home), approver=approver)


@unittest.skipUnless(sandbox_available(), "bubblewrap/prlimit not installed")
class SandboxTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.rt = make_runtime(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def py(self, code, **kw):
        return self.rt.tools.invoke("python_exec", code=code, **kw)

    def test_runs_code_in_workspace(self):
        r = self.py("open('out.txt','w').write('hi'); print(2+2)")
        self.assertTrue(r.ok, r.error)
        self.assertEqual(r.output.strip(), "4")
        self.assertEqual((self.rt.config.workspace / "out.txt").read_text(), "hi")

    def test_no_network(self):
        r = self.py("import socket\ntry:\n socket.create_connection(('1.1.1.1',53),timeout=2); print('OPEN')\n"
                    "except OSError: print('BLOCKED')")
        self.assertEqual(r.output.strip(), "BLOCKED")

    def test_cannot_see_home(self):
        r = self.py(f"import os; print(os.path.exists({str(Path.home())!r}))")
        self.assertEqual(r.output.strip(), "False")

    def test_wall_timeout(self):
        t = time.monotonic()
        r = self.py("import time; time.sleep(30)", timeout=1)
        self.assertFalse(r.ok)
        self.assertIn("timed out", r.error)
        self.assertLess(time.monotonic() - t, 5)

    def test_memory_limit(self):
        res = Sandbox(self.rt.config.workspace).run(["python3", "-c", "x = bytearray(600*1024*1024)"],
                                                    Limits(memory_mb=256))
        self.assertFalse(res.ok)
        self.assertIn("MemoryError", res.stderr)

    def test_killswitch_stops_running_process(self):
        threading.Timer(0.5, self.rt.killswitch.engage).start()
        t = time.monotonic()
        r = self.py("import time; time.sleep(30)")
        self.assertFalse(r.ok)
        self.assertLess(time.monotonic() - t, 5)
        self.assertFalse(self.rt.tools.invoke("list_dir").ok)  # refused while engaged
        self.rt.killswitch.release()
        self.assertTrue(self.rt.tools.invoke("list_dir").ok)


class FileToolTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.approvals = []
        self.allow = False
        self.rt = make_runtime(self.dir.name, approver=lambda r: (self.approvals.append(r), self.allow)[1])

    def tearDown(self):
        self.dir.cleanup()

    def test_write_new_without_asking_overwrite_needs_approval(self):
        self.assertTrue(self.rt.tools.invoke("write_file", path="a.txt", content="1").ok)
        self.assertEqual(self.approvals, [])
        r = self.rt.tools.invoke("write_file", path="a.txt", content="2")
        self.assertFalse(r.ok)
        self.assertEqual(len(self.approvals), 1)
        self.assertEqual(self.rt.tools.invoke("read_file", path="a.txt").output, "1")
        self.allow = True
        self.assertTrue(self.rt.tools.invoke("write_file", path="a.txt", content="2").ok)

    def test_path_escape_blocked(self):
        for p in ("../outside.txt", "/etc/passwd", str(Path.home() / ".bashrc")):
            self.assertFalse(self.rt.tools.invoke("read_file", path=p).ok, p)
        os.symlink("/etc", self.rt.config.workspace / "link")
        self.assertFalse(self.rt.tools.invoke("read_file", path="link/passwd").ok)

    def test_delete_requires_approval(self):
        self.rt.tools.invoke("write_file", path="d.txt", content="x")
        self.assertFalse(self.rt.tools.invoke("delete_file", path="d.txt").ok)
        self.assertTrue((self.rt.config.workspace / "d.txt").exists())

    def test_every_call_is_audited(self):
        self.rt.tools.invoke("list_dir")
        self.rt.tools.invoke("delete_file", path="nope.txt")
        actions = [e["action"] for e in self.rt.audit.entries()]
        self.assertIn("tool_result", actions)
        self.assertIn("tool_refused", actions)
        self.assertEqual(self.rt.audit.verify(), (True, None))


if __name__ == "__main__":
    unittest.main()
