"""Bunny's bundled tasks and release checks, offline."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tools import bunny, bunny_service as service


class PackagedTasks(unittest.TestCase):
    owner = ["--ae", "unused", "--weights", "unused", "--gpu", "0", "--cores", "2",
             "--vram-mib", "4096", "--ram-mib", "8192", "--seconds", "30"]

    def test_relocated_tools_keep_the_same_tasks_without_git(self):
        def tasks(*mode):
            args = bunny.arguments(["plan", *mode, *self.owner])
            return service.workflow_cases(args)[1]

        modes = [("--workflow",), ("--session",), ("--session", "--extra")]
        originals = [tasks(*mode) for mode in modes]
        with tempfile.TemporaryDirectory() as temp:
            tools = Path(temp) / "独立 安装" / "tools"
            tools.mkdir(parents=True)
            for path in service.workflow.HERE.glob("*.py"):
                shutil.copyfile(path, tools / path.name)
            with (patch.object(service.workflow, "HERE", tools),
                  patch.object(service.subprocess, "check_output", side_effect=AssertionError("unexpected git"))):
                self.assertEqual(originals, [tasks(*mode) for mode in modes])
                self.assertEqual(len({key for doc in originals for key in doc["scenarios"]}), 9)
                (tools / "local_service.py").write_text("# new selection text", encoding="utf-8")
                after = tasks("--session")["scenarios"]
                before = originals[1]["scenarios"]
                self.assertNotEqual(before[0], after[0])
                self.assertEqual(before[1:], after[1:])
                with self.assertRaisesRegex(ValueError, "Git checkout"):
                    service.checkout_revision("HEAD")

    def test_preview_rejects_the_same_unusable_budget_as_trial(self):
        for action in ("plan", "trial"):
            with redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                bunny.arguments([action, "--v2", *self.owner, "--context", "4096"])
            self.assertIn("allow 4096 input tokens", errors.getvalue())

    def test_empty_failure_map_does_not_override_a_truncation(self):
        self.assertEqual(service.issues(dict(turns=[dict(reason="length")], failures={})),
                         {"fresh": "truncated"})
