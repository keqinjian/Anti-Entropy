"""Offline portable update tests using the public Windows archive structure."""
import hashlib
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools import cuda_pause, studio_update as update


class UpdateTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.old = Path(temp.name) / "旧版"
        (self.old / ".local").mkdir(parents=True)
        (self.old / ".local/model.gguf").write_bytes(b"old")
        (self.old / "tools").mkdir()
        (self.old / "Install.cmd").touch()
        (self.old / "tools/studio_update.py").touch()
        self.urls = []
        for obj in (patch.object(update, "ROOT", self.old), patch.object(update, "ENGINE", "0.1.0-preview.6"),
                    patch.object(update, "urlopen", self.fetch)):
            obj.start()
            self.addCleanup(obj.stop)
        self.latest = "0.1.0-preview.10"
        self.target = self.old.parent / f"Anti-Entropy-v{self.latest}"
        self.name = f"Anti-Entropy-v{self.latest}-windows-x64.zip"
        self.base = f"{update.RELEASES}/download/v{self.latest}/"
        self.package()

    def package(self, extra=None, missing=None):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as bundle:
            for path in ("Install.cmd", "bin/ae.exe", "tools/install.ps1", "tools/start-studio.ps1",
                         "tools/studio_server.py", "tools/studio_runtime.py", "studio/index.html",
                         "tools/cuda-pause.ps1", "tools/cuda_pause.py", "tools/studio_update.py"):
                if path != missing:
                    bundle.writestr("Anti-Entropy/" + path, b"new")
            bundle.writestr("Anti-Entropy/tools/observation.py", f'ENGINE = "{self.latest}"\n')
            if extra:
                bundle.writestr(extra, "invalid")
        self.zip = data.getvalue()
        digest = hashlib.sha256(self.zip).hexdigest()
        self.sums = f"{'0' * 64}  source.zip\r\n{digest}  {self.name}\r\n".encode()
        self.asset = dict(name=self.name, size=len(self.zip), digest=f"sha256:{digest}",
                          browser_download_url="https://invalid.example/other")
        self.releases = [dict(tag_name=f"v{self.latest}", prerelease=True,
                              assets=[self.asset, dict(name=update.SUMS)])]

    def fetch(self, request, timeout):
        self.urls.append(request.full_url)
        return io.BytesIO({update.API: json.dumps(self.releases).encode(),
                           self.base + update.SUMS: self.sums, self.base + self.name: self.zip}[request.full_url])

    def test_preview_order_and_check_without_download(self):
        self.releases.extend([dict(tag_name="v0.1.0-preview.9", assets=[
            dict(name="Anti-Entropy-v0.1.0-preview.9-windows-x64.zip", size=1), dict(name=update.SUMS)]),
            dict(tag_name="v0.2.0", draft=True, assets=[dict(name="Anti-Entropy-v0.2.0-windows-x64.zip")])])
        result = update.check()
        self.assertEqual((result["available"], result["latest"], result["size_bytes"]),
                         (True, self.latest, len(self.zip)))
        with patch.object(update, "ENGINE", "0.1.0"):
            self.assertFalse(update.install()["available"])
        with self.assertRaisesRegex(ValueError, "重新检查"):
            update.install("0.1.0-preview.9")
        self.assertEqual(self.urls, [update.API] * 3)

    def test_unnumbered_preview_follows_preview_six(self):
        versions = ("0.1.0-preview.6", "0.1.0-preview", "0.1.0-preview.7", "0.1.0", "0.1.1-preview")
        for earlier, later in zip(versions, versions[1:]):
            self.assertLess(update._version(earlier), update._version(later))

    def test_install_once_json_and_reuse(self):
        out = io.StringIO()
        with patch.object(update, "_show") as show, redirect_stdout(out):
            self.assertEqual(update.main(["--install", self.latest, "--json"]), 0)
            show.assert_not_called()
        self.assertEqual(json.loads(out.getvalue())["folder"], str(self.target))
        self.assertEqual((self.old / ".local/model.gguf").read_bytes(), b"old")
        self.assertEqual((self.target / cuda_pause.SOURCE).read_text(encoding="utf-8"), self.old.name)
        self.assertFalse((self.target / cuda_pause.MARKER).exists())
        self.assertEqual((self.target / "Install.cmd").read_bytes(), b"new")
        result = update.check()
        self.assertTrue(result["installed"])
        self.assertFalse(result["available"])
        self.assertNotIn(str(self.target), result["message"])
        self.assertEqual(self.urls, [update.API, self.base + update.SUMS, self.base + self.name, update.API])

    def test_existing_folder_preserved(self):
        self.target.mkdir()
        sentinel = self.target / "Install.cmd"
        sentinel.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "同名目录"):
            update.install()
        self.assertEqual(sentinel.read_bytes(), b"keep")
        self.assertEqual(self.urls, [update.API])

    def test_prepared_directory_missing_runtime_is_not_reused(self):
        update.install()
        runtime = self.target / "tools/studio_runtime.py"
        runtime.unlink()
        for command in (update.check, update.install):
            with self.assertRaisesRegex(ValueError, "同名目录"):
                command()
        self.assertFalse(runtime.exists())
        self.assertEqual((self.target / "Install.cmd").read_bytes(), b"new")
        runtime.touch()
        with self.assertRaisesRegex(ValueError, "同名目录"):
            update.check()  # Empty/truncated mandatory entry is not ready.
        self.assertEqual(self.urls, [update.API, self.base + update.SUMS, self.base + self.name] + [update.API] * 3)

    def test_digest_verified_zip_missing_runtime_is_not_published(self):
        self.package(missing="tools/install.ps1")
        with self.assertRaisesRegex(ValueError, "缺少启动文件"):
            update.install()
        self.assertFalse(self.target.exists())
        self.assertEqual(list(self.old.parent.iterdir()), [self.old])

    def test_interactive_install_selects_launcher_but_check_does_not(self):
        (self.old / ".local/PAUSE-CUDA").touch()
        with patch.object(update, "_show") as show, redirect_stdout(io.StringIO()):
            self.assertEqual(update.main([]), 0)
            self.assertEqual(update.main(["--check"]), 0)
            show.assert_called_once_with(str(self.target))
        self.assertTrue((self.target / ".local/PAUSE-CUDA").is_file())
        self.assertFalse((self.target / ".local/model.gguf").exists())

    def test_start_only_a_freshly_verified_install(self):
        with patch.object(update.os, "startfile", create=True) as start, patch.object(update, "_show") as show, \
                patch("builtins.input", return_value=""), redirect_stdout(io.StringIO()):
            self.assertEqual(update.main(["--pause"]), 0)
            start.assert_called_once_with(str(self.target / "Install.cmd"), cwd=str(self.target))
            show.assert_not_called()
            self.assertEqual(update.main(["--pause"]), 0)
            start.assert_called_once()
            show.assert_called_once_with(str(self.target))

    def test_already_prepared_late_pause_and_read_only_check(self):
        update.install()
        source = self.old / cuda_pause.MARKER
        target = self.target / cuda_pause.MARKER
        source.write_text("old incident", encoding="utf-8")
        # Manual launch of the prepared replacement must consult the direct
        # source, even if the old updater has never been opened again.
        self.assertIn("升级来源已暂停", cuda_pause.block_reason(self.target))
        result = update.check()
        self.assertTrue(result["paused"])
        self.assertIn("请勿启动", result["message"])
        self.assertFalse(target.exists())
        reused = update.install(self.latest)
        self.assertTrue(reused["paused"])
        self.assertNotIn("fresh", reused)
        self.assertTrue(target.is_file())
        self.assertEqual(source.read_text(encoding="utf-8"), "old incident")
        # A concurrently recorded local incident is never overwritten.
        target.write_text("other incident", encoding="utf-8")
        update.install(self.latest)
        self.assertEqual(target.read_text(encoding="utf-8"), "other incident")
        self.assertEqual(self.urls, [update.API, self.base + update.SUMS, self.base + self.name] + [update.API] * 3)

    def test_late_pause_during_interactive_wait_blocks_start(self):
        def pause(*_):
            (self.old / cuda_pause.MARKER).write_text("late incident", encoding="utf-8")
            return ""

        with patch.object(update.os, "startfile", create=True) as start, patch.object(update, "_show"), \
                patch("builtins.input", side_effect=pause), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(update.main(["--pause"]), 0)
            start.assert_not_called()
        self.assertIn("请勿启动", out.getvalue())
        self.assertTrue((self.target / cuda_pause.MARKER).is_file())

    def test_existing_prepared_without_source_is_linked_only_on_install(self):
        update.install()
        record = self.target / cuda_pause.SOURCE
        record.unlink()  # Emulate preparation by an older updater, fixture only.
        result = update.check()
        self.assertTrue(result["installed"])
        self.assertIn("确认升级来源", result["message"])
        self.assertFalse(record.exists())
        update.install(self.latest)
        self.assertEqual(record.read_text(encoding="utf-8"), self.old.name)

    def test_conflicting_source_and_existing_marker_are_preserved(self):
        update.install()
        other = self.old.parent / "另一目录"
        other.mkdir()
        (other / "tools").mkdir()
        (other / "Install.cmd").touch()
        (other / "tools/studio_update.py").touch()
        record = self.target / cuda_pause.SOURCE
        record.write_text(other.name, encoding="utf-8")
        (self.old / cuda_pause.MARKER).write_text("incident", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "另一升级来源"):
            update.install(self.latest)
        self.assertEqual(record.read_text(encoding="utf-8"), other.name)
        self.assertTrue((self.target / cuda_pause.MARKER).is_file())

    def test_upgrade_again_while_direct_predecessor_is_paused(self):
        update.install()
        second = self.target
        (self.old / cuda_pause.MARKER).write_text("original incident", encoding="utf-8")
        prior = self.latest
        self.latest = "0.1.0-preview.11"
        self.target = second.parent / f"Anti-Entropy-v{self.latest}"
        self.name = f"Anti-Entropy-v{self.latest}-windows-x64.zip"
        self.base = f"{update.RELEASES}/download/v{self.latest}/"
        self.package()
        with patch.object(update, "ROOT", second), patch.object(update, "ENGINE", prior):
            result = update.install(self.latest)
        self.assertTrue(result["paused"])
        self.assertTrue((self.target / cuda_pause.MARKER).is_file())
        self.assertEqual((self.target / cuda_pause.SOURCE).read_text(encoding="utf-8"), second.name)

    def test_source_named_like_extraction_folder(self):
        source = self.old.rename(self.old.parent / "Anti-Entropy")
        with patch.object(update, "ROOT", source):
            update.install()
        self.assertEqual((self.target / cuda_pause.SOURCE).read_text(encoding="utf-8"), source.name)
        self.assertIsNone(cuda_pause.block_reason(self.target))

    def test_linked_target_local_directory_is_not_written(self):
        update.install()
        local = self.target / ".local"
        local.rename(self.target / ".local-old")
        outside = self.old.parent / "outside"
        outside.mkdir()
        try:
            local.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("directory symlinks are unavailable")
        (self.old / cuda_pause.MARKER).touch()
        with self.assertRaisesRegex(ValueError, "升级来源"):
            update.install(self.latest)
        self.assertEqual(list(outside.iterdir()), [])
        self.assertTrue((self.target / ".local-old/UPDATE-SOURCE").is_file())

    def test_wrong_sha_traversal_and_ambiguous_sums_leave_no_files(self):
        self.zip = b"x" * len(self.zip)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            update.install()
        self.package("Anti-Entropy/../../../escaped")
        with self.assertRaisesRegex(ValueError, "无效路径"):
            update.install()
        self.package()
        self.sums += self.sums
        with self.assertRaisesRegex(ValueError, "唯一"):
            update.install()
        self.assertEqual(list(self.old.parent.iterdir()), [self.old])
