import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import cuda_images


class CudaImagesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.artifact = Path(folder.name) / "带空格 ae"
        self.artifact.touch()

    def test_generic_not_architecture_specific(self):
        data = ("ELF file 1: ae.1.sm_100.cubin\n"
                "ELF file 2: ae.2.sm_120a.cubin\n"
                "ELF file 3: ae.3.sm_100.cubin\n"
                "PTX file 1: ae.1.sm_120.ptx\n"
                "metadata mentions sm_120 but is not an image\n")
        self.assertEqual(cuda_images.images(data, "ELF"), {"100": 2, "120a": 1})
        self.assertEqual(cuda_images.images(data, "PTX"), {"120": 1})
        run = Mock(return_value=subprocess.CompletedProcess([], 0, data))
        with self.assertRaisesRegex(ValueError, "missing ELF targets sm_120"):
            cuda_images.inspect(self.artifact, "cuobjdump", ["120"], run=run)

    def test_exact_commands_and_optional_ptx(self):
        run = Mock(side_effect=[
            subprocess.CompletedProcess([], 0, "ELF file 1: a.sm_100.cubin\nELF file 2: a.sm_120.cubin\n"),
            subprocess.CompletedProcess([], 0, "PTX file 1: a.sm_100.ptx\nPTX file 2: a.sm_120.ptx\n"),
        ])
        row = cuda_images.inspect(self.artifact, "tool path", ["100", "120"], ptx=True, run=run)
        self.assertEqual(row["artifact"], self.artifact.name)
        self.assertEqual(row["size_bytes"], 0)
        self.assertEqual(row["sha256"], hashlib.sha256(b"").hexdigest())
        self.assertEqual(row["cubin"], {"100": 1, "120": 1})
        self.assertEqual(row["ptx"], {"100": 1, "120": 1})
        self.assertEqual([c.args[0] for c in run.call_args_list],
                         [["tool path", "--list-elf", str(self.artifact.resolve())],
                          ["tool path", "--list-ptx", str(self.artifact.resolve())]])
        self.assertTrue(all(c.kwargs["check"] for c in run.call_args_list))

    def test_missing_artifact_and_incomplete_ptx_fail(self):
        run = Mock()
        with self.assertRaisesRegex(ValueError, "not found"):
            cuda_images.inspect(self.artifact.with_suffix(".missing"), "cuobjdump", ["120"], run=run)
        run.assert_not_called()
        run.side_effect = [
            subprocess.CompletedProcess([], 0, "ELF file 1: a.sm_120.cubin\n"),
            subprocess.CompletedProcess([], 0, ""),
        ]
        with self.assertRaisesRegex(ValueError, "missing PTX"):
            cuda_images.inspect(self.artifact, "cuobjdump", ["120"], ptx=True, run=run)

    def test_changed_artifact_cannot_receive_a_receipt(self):
        def change(*args, **kwargs):
            self.artifact.write_bytes(b"replaced")
            return subprocess.CompletedProcess([], 0, "ELF file 1: a.sm_120.cubin\n")
        with self.assertRaisesRegex(ValueError, "changed during"):
            cuda_images.inspect(self.artifact, "cuobjdump", ["120"], run=change)

    def test_report_is_written_only_after_all_artifacts_pass(self):
        ok = dict(artifact=str(self.artifact), cubin={"120": 1})
        args = ["--sm", "120", str(self.artifact), str(self.artifact)]
        old_tool = subprocess.CalledProcessError(1, "cuobjdump", output="unsupported architecture")
        for failure in (ValueError("missing"), old_tool, OSError("missing tool")):
            with self.subTest(failure=failure), patch.object(cuda_images, "inspect", side_effect=[ok, failure]), \
                    contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(cuda_images.main(args), 1)
                self.assertEqual(out.getvalue(), "")
                self.assertIn("failed", err.getvalue())
                if failure is old_tool:
                    self.assertIn(old_tool.stdout, err.getvalue())
                    self.assertIn("--cuobjdump", err.getvalue())
        with patch.object(cuda_images, "inspect", return_value=ok), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(cuda_images.main(args), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["schema"], "ae.cuda.images/1")
            self.assertEqual(report["required"], ["120"])
            self.assertEqual(len(report["artifacts"]), 2)
