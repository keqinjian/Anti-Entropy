"""Offline Windows launch checks. Never change affinity or start a child."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import local_service, studio_runtime


class HostTests(unittest.TestCase):
    def test_linked_worktrees(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder).resolve()
            main, a, b = base / "main", base / "a", base / "b"
            for checkout in (a, b):
                entry = main / ".git" / "worktrees" / checkout.name
                entry.mkdir(parents=True)
                checkout.mkdir()
                (checkout / ".git").write_text(f"gitdir: {entry}\n", encoding="utf8")
                (entry / "commondir").write_text("../..\n")
                (entry / "gitdir").write_text(f"{checkout / '.git'}\n", encoding="utf8")
            for start in (main, a):
                self.assertEqual(set(local_service._checkout_roots(start)), {main, a, b})
            with (patch.object(local_service, "os", SimpleNamespace(name="nt")),
                  patch.object(local_service, "__file__", a / "tools" / "local_service.py"),
                  patch.object(Path, "exists", lambda p: p == b / ".local" / "PAUSE-CUDA"),
                  patch.object(local_service, "_process_mask") as mask):
                with self.assertRaisesRegex(RuntimeError, "PAUSE-CUDA"):
                    local_service.check_benchmark_host()
                mask.assert_not_called()

    def test_inherited_mask(self):
        with (patch.object(local_service, "os", SimpleNamespace(name="nt")),
              patch.object(local_service, "_checkout_roots", return_value=[]),
              patch.object(local_service, "_process_mask", side_effect=[0, 1 << 47, 1 << 47 | 8])):
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "logical CPUs"):
                    local_service.check_benchmark_host()
            local_service.check_benchmark_host()

    def test_studio_pause_allows_control_and_cpu(self):
        with patch.object(local_service, "check_benchmark_host", side_effect=RuntimeError("paused")):
            for args in (["devices"], ["serve", "--gpu", "0"], ["control", "load"]):
                with self.assertRaisesRegex(studio_runtime.Error, "paused"):
                    studio_runtime.check_cuda_command(["ae", *args])
            for args in (["--version"], ["run", "--cpu"], ["control", "unload"], ["control", "status"]):
                studio_runtime.check_cuda_command(["ae", *args])
