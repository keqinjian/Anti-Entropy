import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from tools import cuda_build_evidence as evidence


class CudaBuildEvidenceTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.source = root / "source dir"
        self.build = root / "build dir"
        self.source.mkdir()
        self.build.mkdir()
        self.db = self.build / "compile_commands.json"
        self.first = dict(directory=str(self.build), file=str(self.source / "kernel.cu"), output="dir/kernel.cu.o")
        self.second = dict(directory=str(self.build), file=str(self.source / "more/kernel.cu"), output="other/kernel.cu.o")

    def objects(self, entries):
        self.db.write_text(json.dumps(entries), encoding="utf-8")
        return evidence.compiled_objects(self.db, self.source, self.build)

    def test_compile_db_preserves_source_and_object_identity(self):
        host = dict(directory=str(self.build), file=str(self.source / "host.cpp"))
        self.assertEqual(self.objects([self.first, self.second, host]),
                         {"dir/kernel.cu.o": "kernel.cu", "other/kernel.cu.o": "more/kernel.cu"})

    def test_compile_db_fails_on_missing_or_duplicate_output(self):
        missing = dict(self.first)
        missing.pop("output")
        with self.assertRaisesRegex(ValueError, "No output"):
            self.objects([missing])
        with self.assertRaisesRegex(ValueError, "Duplicate CUDA object"):
            self.objects([self.first, self.first])
        outside = dict(self.first, output="../outside.o")
        with self.assertRaises(ValueError):
            self.objects([outside])
        with self.assertRaisesRegex(ValueError, "No CUDA objects"):
            self.objects([])
        with self.assertRaisesRegex(ValueError, "Malformed compilation"):
            self.objects([None])
        with self.assertRaisesRegex(ValueError, "directory must be absolute"):
            self.objects([dict(self.first, directory="relative")])

    def test_verify_checks_every_planned_object_and_both_binaries(self):
        self.objects([self.first, self.second])
        def inspect(path, tool, sm, *, ptx, run):
            self.assertEqual(tool, "cuobjdump")
            self.assertEqual(sm, ["61", "75"])
            self.assertTrue(ptx)
            self.assertTrue(callable(run))
            return dict(artifact=path.name)
        with patch.object(evidence.cuda_images, "inspect", side_effect=inspect) as check:
            objects, executables = evidence.verify(self.source, self.build, "cuobjdump", ["61", "75"], time.monotonic() + 60)
        self.assertEqual([row["artifact"] for row in objects], ["dir/kernel.cu.o", "other/kernel.cu.o"])
        self.assertEqual([row["source"] for row in objects], ["kernel.cu", "more/kernel.cu"])
        self.assertEqual([row["artifact"] for row in executables], ["ae", "ae_calibrate"])
        self.assertEqual(check.call_count, 4)
        # Missing planned object cannot be silently skipped.
        with patch.object(evidence.cuda_images, "inspect", side_effect=[{}, ValueError("Artifact not found")]):
            with self.assertRaisesRegex(ValueError, "Artifact not found"):
                evidence.verify(self.source, self.build, "cuobjdump", ["61", "75"], time.monotonic() + 60)

    def test_configure_is_explicit_and_does_not_inherit_defaults(self):
        cmd = evidence.configure(self.source, self.build, Path("/cuda"), "cmake", "ninja", "c++",
                                 ["60", "75"], None, None)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=60;75", cmd)
        self.assertIn("-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", cmd)
        for setting in ("AE_CUBLAS", "AE_SERVER", "AE_DS41", "AE_DESKTOP", "AE_HTTP_TESTS",
                        "AE_DFLASH_PROBE", "AE_DFLASH_CUDA", "BUILD_TESTING"):
            self.assertIn(f"-D{setting}=OFF", cmd)

    def test_dirty_checkout_refused_for_provenance(self):
        with patch.object(evidence, "capture", side_effect=["revision", " M kernel.cu"]):
            with self.assertRaisesRegex(ValueError, "Source checkout must be clean"):
                evidence.source_state(self.source)
        with patch.object(evidence, "capture", side_effect=["revision", ""]):
            self.assertEqual(evidence.source_state(self.source), {"commit": "revision", "dirty": False})

    def test_nvcc_targets_ignore_architecture_specific_targets(self):
        self.assertEqual(evidence.advertised_targets("sm_90\nsm_100a\nsm_100\nsm_90\nsm_120f\n"), ["90", "100"])

    def test_only_target_specific_rejection_counts(self):
        log = self.build / "reject.log"
        log.write_text("/private/local/path: nvcc fatal : Unsupported gpu architecture 'compute_999'\n", encoding="utf-8")
        self.assertEqual("compute_999: Unsupported", evidence.rejected_architecture(log, "999"))
        log.write_text("Pascal (SM60/61) requires CUDA Toolkit 12.x; CUDA 13 removed these offline targets.\n", encoding="utf-8")
        self.assertIn("SM60", evidence.rejected_architecture(log, "60"))
        self.assertIn("SM60", evidence.rejected_architecture(log, "61"))
        for error in ("icu not found", "Unsupported gpu architecture compute_99", "error on line 999: permission denied", "unsupported compiler host 999",
                      "Unsupported gpu architecture sm_999a", "unsupported compiler host /tmp/sm_999",
                      "unsupported compiler host /tmp/sm_999/architecture",
                      "/tmp/unsupported-architecture/nvcc -forward-unknown-to-host-compiler "
                      "--generate-code=arch=compute_999,code=[compute_999,sm_999]"):
            log.write_text(error, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "No target-specific rejection"):
                evidence.rejected_architecture(log, "999")

    def test_verification_budget_is_shared_and_late_hashing_fails(self):
        self.objects([self.first, self.second])
        deadline = time.monotonic() + 10
        def inspect(path, tool, sm, *, ptx, run):
            if path.name == "kernel.cu.o":
                with patch.object(evidence.subprocess, "run", return_value=None) as process:
                    run([tool, "--list-elf"], timeout=120)
                    self.assertLessEqual(process.call_args.kwargs["timeout"], 10)
            return dict(artifact=path.name)
        with patch.object(evidence.cuda_images, "inspect", side_effect=inspect):
            evidence.verify(self.source, self.build, "cuobjdump", ["75"], deadline)
        with patch.object(evidence.cuda_images, "inspect", return_value={}):
            with self.assertRaises(TimeoutError):
                evidence.verify(self.source, self.build, "cuobjdump", ["75"], time.monotonic() - 1)

    @unittest.skipUnless(sys.platform == "linux", "uses Linux process groups")
    def test_logged_subprocess_exit_and_timeout(self):
        log = self.build / "build.log"
        code = evidence.run_logged([sys.executable, "-c", "print('probe');raise SystemExit(7)"], log, 5)
        self.assertEqual(code, 7)
        self.assertIn("probe", log.read_text())
        with self.assertRaises(subprocess.TimeoutExpired):
            evidence.run_logged([sys.executable, "-c", "import time;time.sleep(30)"], log, 0.1)

    @unittest.skipUnless(sys.platform == "linux", "Linux-only entrypoint")
    def test_cli_no_receipt_on_failure(self):
        argv = ["--cuda-root", "/cuda", "--work-dir", "/new", "--sm", "75"]
        with patch.object(evidence, "evidence", side_effect=ValueError("incomplete")), \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(evidence.main(argv), 1)
            self.assertEqual(out.getvalue(), "")
            self.assertIn("incomplete", err.getvalue())
        with patch.object(evidence, "evidence", return_value={"schema": evidence.SCHEMA}), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(evidence.main(argv), 0)
            self.assertEqual(json.loads(out.getvalue()), {"schema": evidence.SCHEMA})


if __name__ == "__main__":
    unittest.main()
