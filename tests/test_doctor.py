"""Synthetic files and mocked command output only. Never start a native process."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import doctor


PRIVATE = "PRIVATE_SENTINEL"
VERSION = b"Anti-Entropy 0.1.0 preview +cuda +cublas +server PRIVATE_SENTINEL"
GGUF = struct.pack("<4sIQQ", b"GGUF", 3, 1, 1) + bytes(64)


class DoctorTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / PRIVATE
        self.engine = self.root / "out/studio" / ("ae.exe" if os.name == "nt" else "ae")
        self.engine.parent.mkdir(parents=True)
        self.engine.touch()
        self.model = self.root / f"{PRIVATE}-00001-of-00002.gguf"
        self.second = self.root / f"{PRIVATE}-00002-of-00002.gguf"
        self.use(patch.object(doctor, "ROOT", self.root))
        self.guard = self.use(patch.object(doctor.local_service, "check_benchmark_host"))
        self.run = self.use(patch.object(doctor.subprocess, "run"))

    def use(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def test_report_allows_only_public_device_fields_and_fixed_commands(self):
        card = dict(gpu=0, name="NVIDIA GeForce RTX 4090", pci=PRIVATE, uuid=PRIVATE,
                    sm=89, vram_bytes=24 << 30, free_bytes=None)
        host = dict(physical_cores=8, ram_bytes=64 << 30, available_bytes=32 << 30, username=PRIVATE,
                    devices=[card, dict(card, gpu=1, name=PRIVATE, free_bytes=4 << 30)])
        self.run.side_effect = [subprocess.CompletedProcess([], 0, data) for data in (VERSION, json.dumps(host).encode())]
        keys = {name: PRIVATE for name in ("AE_API_KEY", "AE_CONTROL_KEY", "AE_CLIENT_KEYS")}
        with patch.dict(os.environ, keys):
            report = doctor.diagnose()
        self.assertNotIn(PRIVATE, json.dumps(report))
        self.assertEqual(self.guard.call_count, 2)
        self.assertEqual([call.args[0] for call in self.run.call_args_list],
                         [[str(self.engine), "--version"], [str(self.engine), "devices"]])
        for call in self.run.call_args_list:
            self.assertFalse(keys.keys() & call.kwargs["env"].keys())
            self.assertLessEqual(call.kwargs["timeout"], 10)
            self.assertEqual(call.kwargs["stderr"], subprocess.DEVNULL)
        rows = {row["name"]: row for row in report["checks"]}
        self.assertEqual(rows["engine"]["version"], "0.1.0")
        self.assertEqual(rows["devices"]["ram_mib"], 65536)
        self.assertEqual(rows["devices"]["available_mib"], 32768)
        first, second = rows["devices"]["devices"]
        self.assertEqual(first, dict(gpu=0, sm=89, model=card["name"], vram_mib=24576, free_mib=None))
        self.assertNotIn("model", second)
        self.assertEqual(second["free_mib"], 4096)

    def test_pause_blocks_commands_even_when_it_arrives_after_version(self):
        hold = self.root / ".local/PAUSE-CUDA"
        hold.parent.mkdir()

        def version(*args, **kwargs):
            hold.write_text(PRIVATE)
            return subprocess.CompletedProcess([], 0, VERSION)

        self.run.side_effect = version
        self.assertEqual(doctor.diagnose()["status"], "blocked")
        self.assertEqual(doctor.diagnose()["status"], "blocked")
        self.run.assert_called_once()
        hold.unlink()
        self.guard.side_effect = RuntimeError(PRIVATE)
        self.assertNotIn(PRIVATE, json.dumps(doctor.diagnose()))
        self.run.assert_called_once()

    def test_unresolved_update_source_blocks_without_disclosing_paths(self):
        record = self.root / ".local/UPDATE-SOURCE"
        record.parent.mkdir()
        record.write_text(PRIVATE + "_retired", encoding="utf-8")
        report = doctor.diagnose()
        self.assertEqual(report["status"], "blocked")
        self.assertIn("UPDATE-SOURCE", json.dumps(report))
        self.assertNotIn(PRIVATE, json.dumps(report))
        self.run.assert_not_called()

    def test_native_errors_never_copy_raw_output_or_retry(self):
        for error in (FileNotFoundError(PRIVATE), subprocess.TimeoutExpired(PRIVATE, 1),
                      subprocess.CalledProcessError(1, PRIVATE, stderr=PRIVATE)):
            with self.subTest(error=type(error)):
                self.run.reset_mock()
                self.run.side_effect = error
                report = doctor.diagnose()
                self.assertEqual(report["status"], "blocked")
                self.assertNotIn(PRIVATE, json.dumps(report))
                self.run.assert_called_once()

    def test_incomplete_installation_stops_before_any_native_command(self):
        with patch.object(doctor, "local_service", None):
            report = doctor.diagnose()
        self.assertEqual(report["status"], "blocked")
        self.assertNotIn(PRIVATE, json.dumps(report))
        self.run.assert_not_called()

    def test_inventory_warns_about_pressure_before_downloading(self):
        host = dict(physical_cores=8, ram_bytes=32 << 30, available_bytes=12 << 30,
                    devices=[dict(gpu=0, sm=89, vram_bytes=12 << 30)])
        advice = doctor.inventory(json.dumps(host))
        self.assertEqual(advice["status"], "warning")
        self.assertIn("锁页", advice["message"])
        self.assertIn("IQ3_XXS", doctor.inventory(json.dumps(host), variant="iq3_xxs")["message"])

    def test_missing_gpu_and_invalid_inventory_are_blocked_without_driver_output(self):
        host = dict(physical_cores=4, ram_bytes=32 << 30, available_bytes=16 << 30, cuda=PRIVATE, devices=[])
        for raw in (json.dumps(host).encode(), PRIVATE.encode()):
            self.run.side_effect = [subprocess.CompletedProcess([], 0, data) for data in (VERSION, raw)]
            report = doctor.diagnose()
            self.assertEqual(report["status"], "blocked")
            self.assertNotIn(PRIVATE, json.dumps(report))

    def test_missing_and_mixed_libraries_are_distinct(self):
        env = {"PATH": str(self.root)}
        (self.root / "cublas64_12.dll").touch()
        self.assertEqual(doctor.libraries(self.engine, env)["cublas12"], "incomplete")
        (self.engine.parent / "cublasLt64_12.dll").touch()
        self.assertEqual(doctor.libraries(self.engine, env)["cublas12"], "mixed")
        (self.engine.parent / "cublas64_12.dll").touch()
        self.assertEqual(doctor.libraries(self.engine, env)["cublas12"], "present")

    def test_shard_expansion_and_header_errors_hide_names(self):
        self.model.write_bytes(GGUF)
        for path in (self.root, self.model):
            row = doctor.weights_check(path)
            self.assertEqual(row["status"], "blocked")
            self.assertNotIn(PRIVATE, json.dumps(row))
        self.second.write_bytes(b"GGUF")
        self.assertEqual(doctor.weights_check(self.root)["status"], "blocked")
        self.second.write_bytes(GGUF)
        self.assertEqual(doctor.weights_check(self.root)["shards"], 2)
        (self.root / "other.gguf").write_bytes(GGUF)
        self.assertEqual(doctor.weights_check(self.root)["status"], "blocked")
        self.assertEqual(doctor.weights_check(self.second)["shards"], 2)
        self.run.assert_not_called()

    def test_report_is_private_and_never_overwrites_existing_files(self):
        dest = self.root / "reports/diagnosis.json"
        argv = ["--ae", str(self.root / "missing"), "--weights", str(self.model), "--report", str(dest)]
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(doctor.main(argv), 1)
        self.assertEqual(out.getvalue(), dest.read_text(encoding="utf-8"))
        self.assertNotIn(PRIVATE, out.getvalue())
        self.assertEqual(json.loads(out.getvalue())["schema"], doctor.SCHEMA)
        dest.write_bytes(b"keep")
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as error:
            self.assertEqual(doctor.main(argv), 2)
        self.assertNotIn(PRIVATE, error.getvalue())
        self.assertEqual(dest.read_bytes(), b"keep")
        self.run.assert_not_called()
