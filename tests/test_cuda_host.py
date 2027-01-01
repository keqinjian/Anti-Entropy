"""Offline Windows launch checks. No GPU children or affinity changes."""
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import cuda_pause, local_service, studio_runtime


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
            (b / ".local").mkdir()
            (b / cuda_pause.MARKER).write_text("incident", encoding="utf-8")
            with (patch.object(local_service, "os", SimpleNamespace(name="nt")),
                  patch.object(local_service, "__file__", a / "tools" / "local_service.py"),
                  patch.object(local_service, "_process_mask") as mask):
                with self.assertRaisesRegex(RuntimeError, "PAUSE-CUDA"):
                    local_service.check_benchmark_host()
                mask.assert_not_called()

    def test_direct_update_predecessor_blocks_before_affinity(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            old, new, unrelated = (base / name for name in ("旧版", "新版", "独立安装"))
            for root in (old, new, unrelated):
                (root / ".local").mkdir(parents=True)
                (root / "tools").mkdir()
                (root / "Install.cmd").touch()
                (root / "tools/studio_update.py").touch()
            (new / cuda_pause.SOURCE).write_text(old.name, encoding="utf-8")
            (unrelated / cuda_pause.MARKER).touch()
            self.assertIsNone(cuda_pause.block_reason(new))
            (old / cuda_pause.MARKER).touch()
            with (patch.object(local_service, "os", SimpleNamespace(name="nt")),
                  patch.object(local_service, "_checkout_roots", return_value=[new]),
                  patch.object(local_service, "_process_mask") as mask):
                with self.assertRaisesRegex(RuntimeError, "PAUSE-CUDA"):
                    local_service.check_benchmark_host()
                mask.assert_not_called()
            self.assertFalse((new / cuda_pause.MARKER).exists())
            old.rename(base / "归档")
            self.assertIn("UPDATE-SOURCE", cuda_pause.block_reason(new))
            self.assertTrue((base / "归档" / cuda_pause.MARKER).is_file())
            self.assertEqual((new / cuda_pause.SOURCE).read_text(encoding="utf-8"), old.name)
            old.mkdir()  # Merely recreating the pathname is not recovery.
            self.assertIn("UPDATE-SOURCE", cuda_pause.block_reason(new))

    def test_invalid_or_linked_update_source_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "new"
            (root / ".local").mkdir(parents=True)
            record = root / cuda_pause.SOURCE
            for invalid in ("", "..", "../other", "..\\other", "C:\\old", "CON", "new", "other\n", "x" * 1025):
                record.write_text(invalid, encoding="utf-8")
                self.assertIn("UPDATE-SOURCE", cuda_pause.block_reason(root))
                self.assertEqual(record.read_text(encoding="utf-8"), invalid)
            (Path(folder) / "old").mkdir()
            link = Path(folder) / "alias"
            try:
                link.symlink_to(Path(folder) / "old", target_is_directory=True)
            except (OSError, NotImplementedError):
                return  # Windows accounts may not have symlink privileges.
            record.write_text(link.name, encoding="utf-8")
            self.assertIn("UPDATE-SOURCE", cuda_pause.block_reason(root))

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell is required")
    def test_windows_powershell_guard_on_temporary_installations(self):
        # Only the guard script and synthetic directories; no GPU commands.
        helper = Path(__file__).resolve().parents[1] / "tools/cuda-pause.ps1"
        powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder)
            old, new, unrelated = (base / name for name in ("旧版", "新版", "独立安装"))
            for root in (old, new, unrelated):
                (root / ".local").mkdir(parents=True)
                (root / "tools").mkdir()
                (root / "Install.cmd").touch()
                (root / "tools/studio_update.py").touch()
            env = dict(os.environ, AE_PAUSE_PROBE_HELPER=str(helper), AE_PAUSE_PROBE_ROOT=str(new))
            command = ('. $env:AE_PAUSE_PROBE_HELPER; '
                       '$reason = Get-StudioCudaBlockReason $env:AE_PAUSE_PROBE_ROOT; '
                       'if ($reason) { Write-Output "BLOCKED" } else { Write-Output "CLEAR" }')

            def probe(expected):
                completed = subprocess.run([str(powershell), "-NoLogo", "-NoProfile", "-NonInteractive",
                                            "-ExecutionPolicy", "Bypass", "-Command", command],
                                           env=env, capture_output=True, text=True, check=True, timeout=15)
                self.assertEqual(completed.stdout.strip(), expected)
                self.assertEqual(bool(cuda_pause.block_reason(new)), expected == "BLOCKED")

            (unrelated / cuda_pause.MARKER).touch()
            probe("CLEAR")
            record = new / cuda_pause.SOURCE
            record.write_text(old.name, encoding="utf-8")
            probe("CLEAR")
            (old / cuda_pause.MARKER).touch()
            probe("BLOCKED")
            old.rename(base / "归档")
            probe("BLOCKED")
            old.mkdir()
            probe("BLOCKED")
            record.write_text("../归档", encoding="utf-8")
            probe("BLOCKED")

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
