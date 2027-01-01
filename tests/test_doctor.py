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

    def test_blackwell_inventory_reports_configured_targets_not_execution(self):
        host = dict(physical_cores=8, ram_bytes=128 << 30, available_bytes=100 << 30,
                    devices=[dict(gpu=i, sm=sm, vram_bytes=32 << 30)
                             for i, sm in enumerate((89, 100, 103, 120, 121))])
        for targets, expected in (
            ("70,75,80,86,89,100,103-real,120,121", ["configured"] * 4),
            ("70,75,80,86,89,100,120-virtual,121a-real", ["configured", "not_listed", "not_listed", "not_listed"]),
            ("89", ["not_listed"] * 4),
            ("native", ["unknown"] * 4),
            (None, ["unknown"] * 4),
            (PRIVATE, ["unknown"] * 4),
        ):
            with self.subTest(targets=targets):
                report = doctor.inventory(json.dumps(dict(host, cuda_targets=targets)))
                self.assertEqual(report["status"], "warning")
                self.assertIn("Blackwell", report["message"])
                self.assertNotIn("native_target", report["devices"][0])
                self.assertEqual([card["native_target"] for card in report["devices"][1:]], expected)
                self.assertNotIn(PRIVATE, json.dumps(report))
                self.assertNotIn("GPU 实测通过", report["message"])

        flash = doctor.inventory(json.dumps(dict(host, cuda_targets="120")), model_id="qwen3.8-flash-next-q8g")
        self.assertIn("Flash Next", flash["message"])
        self.assertIn("Blackwell", flash["message"])
        self.assertEqual(flash["devices"][3]["native_target"], "configured")
        host["devices"] = host["devices"][:1]
        legacy = doctor.inventory(json.dumps(dict(host, cuda_targets="70,75,80,86,89")))
        self.assertNotIn("blackwell_build", legacy)

    def test_hopper_inventory_distinguishes_generic_cubin_ptx_and_unknown(self):
        host = dict(physical_cores=8, ram_bytes=128 << 30, available_bytes=100 << 30,
                    devices=[dict(gpu=i, sm=sm, vram_bytes=80 << 30)
                             for i, sm in enumerate((89, 90, 100))])
        for targets, expected in (
            ("89,90,100", "configured"),
            ("90-real,100-real", "configured"),
            ("90-virtual,90a-real,100-real", "not_listed"),
            ("89", "not_listed"),
            ("native", "unknown"),
            ("all-major", "unknown"),
            (None, "unknown"),
            (PRIVATE, "unknown"),
        ):
            with self.subTest(targets=targets):
                report = doctor.inventory(json.dumps(dict(host, cuda_targets=targets)))
                self.assertEqual(report["status"], "warning")
                self.assertIn("Hopper", report["message"])
                self.assertIn("Blackwell", report["message"])
                self.assertEqual(report["devices"][1]["native_target"], expected)
                self.assertIn("hopper_build", report)
                self.assertIn("blackwell_build", report)
                self.assertNotIn("native_target", report["devices"][0])
                self.assertNotIn(PRIVATE, json.dumps(report))

        flash = doctor.inventory(json.dumps(dict(host, cuda_targets="90-real")),
                                 model_id="qwen3.8-flash-next-q8g")
        self.assertIn("Hopper", flash["message"])
        self.assertEqual(flash["devices"][1]["native_target"], "configured")
        host["devices"] = host["devices"][:1]
        self.assertNotIn("hopper_build", doctor.inventory(json.dumps(host)))

    def test_pascal_inventory_reports_opt_in_targets(self):
        host = dict(physical_cores=8, ram_bytes=128 << 30, available_bytes=100 << 30,
                    devices=[dict(gpu=i, sm=sm, vram_bytes=24 << 30)
                             for i, sm in enumerate((60, 61, 89))])
        for targets, expected in (
            ("60-real,61,89", ["configured", "configured"]),
            ("60-virtual,89", ["not_listed", "not_listed"]),
            ("60-real,89", ["configured", "not_listed"]),
            ("native", ["unknown", "unknown"]),
            (PRIVATE, ["unknown", "unknown"]),
        ):
            report = doctor.inventory(json.dumps(dict(host, cuda_targets=targets)))
            self.assertEqual(report["status"], "warning")
            self.assertIn("Pascal", report["message"])
            self.assertEqual([card["native_target"] for card in report["devices"][:2]], expected)
            self.assertNotIn("native_target", report["devices"][2])
            self.assertNotIn(PRIVATE, json.dumps(report))

    def test_mixed_architecture_inventory_advice(self):
        host = dict(physical_cores=8, ram_bytes=128 << 30, available_bytes=100 << 30,
                    devices=[dict(gpu=i, sm=sm, vram_bytes=24 << 30)
                             for i, sm in enumerate((60, 61, 90, 120, 89))],
                    cuda_targets="60-real,61-virtual,90,120-real,89")
        report = doctor.inventory(json.dumps(host))
        self.assertEqual(report["status"], "warning")
        for name in ("pascal_build", "hopper_build", "blackwell_build"):
            self.assertEqual(report[name]["status"], "warning")
        self.assertEqual([card.get("native_target") for card in report["devices"]],
                         ["configured", "not_listed", "configured", "configured", None])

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

    def test_legacy_cublas11_is_reported_only_without_supported_runtime(self):
        env = {"PATH": str(self.root)}
        (self.root / "cublas64_11.dll").touch()
        (self.root / "cublasLt64_11.dll").touch()
        row = doctor.libraries(self.engine, env)
        self.assertEqual(row["status"], "warning")
        self.assertEqual(row["cublas11"], "present")
        self.assertIn("cuBLAS 11", row["message"])
        (self.engine.parent / "cublas64_12.dll").touch()
        (self.engine.parent / "cublasLt64_12.dll").touch()
        row = doctor.libraries(self.engine, env)
        self.assertEqual(row["status"], "ok")
        self.assertNotIn("cublas11", row)

    def test_source_checkout_reports_build_tools_without_subprocesses_or_paths(self):
        self.engine.unlink()
        (self.root / "CMakeLists.txt").touch()
        (self.root / "src").mkdir()
        cuda_dir = self.root / "v11.6"
        nvcc_name = "nvcc.exe" if os.name == "nt" else "nvcc"
        (cuda_dir / "bin").mkdir(parents=True)
        (cuda_dir / "bin" / nvcc_name).write_text("", encoding="utf-8")
        (cuda_dir / "version.json").write_text(json.dumps({"cuda": {"version": "11.6.0"}}), encoding="utf-8")
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        env_base = {"PATH": "", "CUDA_PATH": str(cuda_dir), "ProgramFiles(x86)": str(self.root / "empty-pf")}
        with patch.dict(os.environ, env_base, clear=True):
            report = doctor.diagnose()
        self.assertEqual(report["status"], "blocked")
        self.assertNotIn(PRIVATE, json.dumps(report))
        rows = {row["name"]: row for row in report["checks"]}
        self.assertIn("源码目录", rows["engine"]["message"])
        self.assertEqual(rows["build_tools"]["status"], "warning")
        self.assertEqual(rows["build_tools"]["cuda_toolkit"], "11.6.0")
        self.assertEqual(rows["build_tools"]["cmake"], "missing")
        self.assertEqual(rows["build_tools"]["ninja"], "missing")

        # Corrupt/oversized version.json falls back cleanly to directory version without leaking paths.
        (cuda_dir / "version.json").write_text("{" + " " * 70000, encoding="utf-8")
        with patch.dict(os.environ, env_base, clear=True):
            self.assertEqual(doctor.build_tools(env_base)["cuda_toolkit"], "11.6")

        # Explicit missing CUDACXX must not silently fall back to CUDA_PATH or V12_8.
        bad_env = dict(env_base, CUDACXX=str(self.root / "missing/nvcc.exe"))
        self.assertEqual(doctor.build_tools(bad_env)["cuda_toolkit"], "missing")

        # Linux-style cuda-11.6 directory fallback and bare nvcc on PATH work cleanly.
        linux_cuda = self.root / "cuda-11.6"
        (linux_cuda / "bin").mkdir(parents=True)
        nvcc_file = linux_cuda / "bin" / nvcc_name
        nvcc_file.write_text("", encoding="utf-8")
        nvcc_file.chmod(0o755)
        self.assertEqual(doctor.build_tools({"PATH": str(linux_cuda / "bin")})["cuda_toolkit"], "11.6")
        self.assertEqual(doctor.build_tools({"PATH": str(linux_cuda / "bin"), "CUDACXX": nvcc_name})["cuda_toolkit"], "11.6")

        # Leftover CUDA 12.8 directory with version.json but NO nvcc must NOT report ok.
        for tool in (("cmake.exe", "ninja.exe", "cl.exe") if os.name == "nt" else ("cmake", "ninja")):
            target = bin_dir / tool
            target.write_text("", encoding="utf-8")
            target.chmod(0o755)
        cuda12 = self.root / "v12.8"
        cuda12.mkdir()
        (cuda12 / "version.json").write_text(json.dumps({"cuda": {"version": "12.8.1"}}), encoding="utf-8")
        incomplete_env = {"PATH": str(bin_dir), "CUDA_PATH": str(cuda12)}
        incomplete = doctor.build_tools(incomplete_env)
        self.assertEqual(incomplete["status"], "warning")
        self.assertEqual(incomplete["cuda_toolkit"], "incomplete")
        # An incomplete V12_8 must not shadow a real CUDA 11.6 nvcc.
        shadow_env = {"PATH": str(bin_dir), "CUDA_PATH": str(cuda_dir), "CUDA_PATH_V12_8": str(cuda12)}
        self.assertEqual(doctor.build_tools(shadow_env)["cuda_toolkit"], "11.6")

        # Complete CUDA 12.8 (with nvcc) reports ok, and skips legacy CUDA 11.6 via V12_8 or PATH.
        (cuda12 / "bin").mkdir()
        (cuda12 / "bin" / nvcc_name).write_text("", encoding="utf-8")
        ok_env = {"PATH": str(bin_dir), "CUDA_PATH": str(cuda12)}
        self.assertEqual(doctor.build_tools(ok_env)["status"], "ok")
        fallback_env = {"PATH": str(bin_dir), "CUDA_PATH": str(cuda_dir), "CUDA_PATH_V12_8": str(cuda12)}
        fallback = doctor.build_tools(fallback_env)
        self.assertEqual(fallback["status"], "ok")
        self.assertEqual(fallback["cuda_toolkit"], "12.8.1")
        self.assertEqual(fallback["skipped_legacy_cuda"], "11.6")
        self.assertIn("跳过旧版 CUDA 11.6", fallback["message"])
        path_fallback_env = {"PATH": os.pathsep.join([str(bin_dir), str(cuda_dir / "bin"), str(cuda12 / "bin")])}
        path_fallback = doctor.build_tools(path_fallback_env)
        self.assertEqual(path_fallback["status"], "ok")
        self.assertEqual(path_fallback["cuda_toolkit"], "12.8.1")
        self.assertEqual(path_fallback["skipped_legacy_cuda"], "11.6")

        # Explicit --ae missing keeps the prebuilt message and omits build_tools.
        with patch.dict(os.environ, env_base, clear=True):
            explicit = doctor.diagnose(ae=self.root / "missing")
        explicit_rows = {row["name"]: row for row in explicit["checks"]}
        self.assertNotIn("build_tools", explicit_rows)
        self.assertNotIn("源码目录", explicit_rows["engine"]["message"])
        self.run.assert_not_called()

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
