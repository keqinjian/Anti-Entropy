"""Offline public-report attribution: no actual engines, GPUs, or network calls."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import observation, studio_observatory, studio_report_origin as origin
from tools import studio_runtime as native, studio_server


VERSION = "Anti-Entropy 0.1.0 preview +cuda +cublas +server"
CARD = dict(gpu=0, name="NVIDIA Tesla T4", sm=75, vram_bytes=16 << 30, pci="PRIVATE")
HOST = dict(physical_cores=4, available_bytes=16 << 30)
PROFILE = dict(source="local", gpus=[0], cores=4,
               rows=[dict(gpu=0, device_gbps=200.1, fp32_tflops=6.4, copy_gbps=10, mapped_gbps=8)])
BENCHMARK = dict(observation.CONDITIONS, ram_mib=8192, pinned_mib=128, grants_mib=[12288],
                 layers=[40], window=512, mtp=0, lookup=0, resident=31,
                 cases=[dict(input_tokens=n, output_tokens=128, cached_tokens=0, prompt_ms=420,
                             decode_ms=823, total_ms=1252, ttft_ms=429, passed=True)
                        for n in observation.INPUT_TOKENS])


class ReportOriginTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.package = self.root / "package"
        self.package.mkdir()
        (self.package / "bin").mkdir()
        suffix = ".exe" if os.name == "nt" else ""
        self.ae = self.package / "bin" / ("ae" + suffix)
        self.probe = self.package / "bin" / ("ae_calibrate" + suffix)
        self.ae.write_bytes(b"engine")
        self.probe.write_bytes(b"probe!")
        self.override = self.root / ("ae" + suffix)
        self.override.write_bytes(self.ae.read_bytes())
        override_root = patch.object(native, "ROOT", self.package)
        override_root.start()
        self.addCleanup(override_root.stop)
        (self.root / "state").mkdir()

    def source(self):
        stamp = origin.packaged_fingerprint(self.ae, self.probe)
        self.assertIsNotNone(stamp)
        return origin.identify(VERSION, stamp, stamp)

    def test_only_paired_install_and_matching_self_report(self):
        source = self.source()
        self.assertEqual(source.engine, observation.ENGINE)
        self.assertIsNone(origin.packaged_fingerprint(self.override, self.probe))
        dev = self.package / "out" / "cuda"
        dev.mkdir(parents=True)
        candidate = dev / self.ae.name
        candidate.write_bytes(self.ae.read_bytes())
        self.assertIsNone(origin.packaged_fingerprint(candidate, self.probe))
        for version in ("", "Anti-Entropy 0.2.0 preview +cuda +server",
                        "Anti-Entropy 0.1.0 preview.6 +cuda", VERSION + " custom"):
            self.assertIsNone(origin.identify(version, source.binaries, source.binaries))
        self.assertIsNone(origin.identify(VERSION, None, None))
        self.assertIsNone(origin.identify(VERSION, source.binaries, "changed"))

    def test_same_size_and_mtime_replacement_changes_full_fingerprint(self):
        source = self.source()
        st = self.ae.stat()
        self.ae.write_bytes(b"custom")
        os.utime(self.ae, ns=(st.st_atime_ns, st.st_mtime_ns))
        self.assertEqual(self.ae.stat().st_size, st.st_size)
        changed = origin.packaged_fingerprint(self.ae, self.probe)
        self.assertIsNotNone(changed)
        self.assertNotEqual(changed, source.binaries)

    def test_path_stat_and_handle_stat_may_have_different_ctime(self):
        expected = origin.fingerprint(self.ae, self.probe)
        self.assertIsNotNone(expected)
        path_stat = Path.stat

        def different_ctime(path, *args, **kwargs):
            st = path_stat(path, *args, **kwargs)
            return SimpleNamespace(st_mode=st.st_mode, st_dev=st.st_dev, st_ino=st.st_ino,
                                   st_size=st.st_size, st_mtime_ns=st.st_mtime_ns,
                                   st_ctime_ns=st.st_ctime_ns - 1_000_000_000)

        # Emulate CPython's Windows stat(path) vs fstat(fd) ctime mismatch.
        with patch.object(Path, "stat", different_ctime):
            self.assertEqual(origin.fingerprint(self.ae, self.probe), expected)

    def test_reopened_name_must_still_select_the_hashed_file(self):
        path_open = Path.open
        opened = 0

        def redirected(path, *args, **kwargs):
            nonlocal opened
            if path == self.ae:
                opened += 1
                if opened == 2:
                    path = self.override
            return path_open(path, *args, **kwargs)

        # The name has been redirected to a different file of identical content
        # while the first descriptor still points at the original.
        with patch.object(Path, "open", redirected):
            self.assertIsNone(origin.fingerprint(self.ae, self.probe))

    def test_symlink_to_external_engine_is_not_a_paired_install(self):
        self.ae.unlink()
        try:
            self.ae.symlink_to(self.override)
        except OSError:
            self.skipTest("symlink creation not supported")
        self.assertIsNone(origin.packaged_fingerprint(self.ae, self.probe))

    def test_hardware_and_benchmark_require_origin_and_measured_fingerprint(self):
        source = self.source()
        profile = dict(PROFILE, report_binaries=source.binaries)
        for data, supplied_origin in ((PROFILE, source), (profile, None),
                                      (dict(profile, report_binaries="stale"), source)):
            self.assertIsNone(studio_observatory.project([CARD], data, origin=supplied_origin))
            self.assertIsNone(studio_observatory.project([CARD], data, BENCHMARK, origin=supplied_origin))
        for benchmark in (None, BENCHMARK):
            report = studio_observatory.project([CARD], profile, benchmark, origin=source)
            observation.validate(report["report"])
            self.assertEqual(report["report"]["engine"], observation.ENGINE)
            self.assertNotIn(source.binaries, report["raw"])
            self.assertNotIn("PRIVATE", report["raw"])

    def test_legacy_report_remains_available_without_current_origin(self):
        state = self.root / "state"
        store = studio_observatory.Observatory(state)
        source = self.source()
        report = studio_observatory.project([CARD], dict(PROFILE, report_binaries=source.binaries),
                                            BENCHMARK, origin=source)["report"]
        report["engine"] = observation.LEGACY_ENGINE
        store.save(studio_observatory.envelope(report))
        restored = studio_observatory.Observatory(state)
        self.assertIsNone(restored.origin)
        self.assertEqual(restored.reports["benchmark"]["report"], report)
        restored.refresh({}, [CARD], PROFILE)
        self.assertIsNone(restored.reports["hardware"])
        self.assertEqual(restored.reports["benchmark"]["report"], report)

    def test_custom_source_leaves_local_features_and_blocks_new_standard_report(self):
        probe = self.override.with_name(self.probe.name)
        probe.write_bytes(self.probe.read_bytes())
        with patch.object(native, "inventory", return_value=(VERSION, [CARD], HOST)):
            app = studio_server.Studio(self.override, self.root / "state")
        app.set_hardware(app.config, PROFILE)
        snapshot = app.snapshot()
        self.assertEqual(snapshot["hardware"], PROFILE)
        self.assertTrue(snapshot["capabilities"]["calibrate"])
        self.assertTrue(snapshot["capabilities"]["server"])
        self.assertFalse(snapshot["capabilities"]["benchmark"])
        self.assertTrue(snapshot["capabilities"]["observatory_reason"])
        self.assertIsNone(snapshot["observations"]["hardware"])
        with patch.object(native, "configuration", return_value=app.config), \
                patch.object(studio_server.studio_benchmark, "run") as run:
            with self.assertRaises(native.Error) as error:
                app.perform("benchmark", {"config": app.config})
        self.assertEqual(error.exception.code, "report_origin")
        run.assert_not_called()

    def test_benchmark_rechecks_real_files_before_and_after_measurement(self):
        with patch.object(native, "inventory", return_value=(VERSION, [CARD], HOST)):
            app = studio_server.Studio(self.ae, self.root / "state")
        source = app.observatory.origin
        self.assertIsNotNone(source)
        profile = dict(PROFILE, report_binaries=source.binaries, cores=app.config["cores"])
        app.observer = Mock()
        app.measurements = Mock(return_value=profile)
        with patch.object(native, "configuration", return_value=app.config), \
                patch.object(studio_server.studio_benchmark, "eligible", return_value=True), \
                patch.object(studio_server.studio_benchmark, "run", return_value=BENCHMARK) as run:
            report = app.perform("benchmark", {"config": app.config})
            self.assertEqual(report["report"]["engine"], observation.ENGINE)
            self.assertEqual(report, app.observatory.reports["benchmark"])
            before = app.observatory.path.read_bytes()

            def replace_engine(*args):
                self.ae.write_bytes(b"changed after benchmark launch")
                return BENCHMARK

            run.side_effect = replace_engine
            with self.assertRaises(native.Error) as error:
                app.perform("benchmark", {"config": app.config})
            self.assertEqual(error.exception.code, "report_origin")
            self.assertEqual(app.observatory.path.read_bytes(), before)
            snapshot = app.snapshot()
            self.assertFalse(snapshot["capabilities"]["benchmark"])
            self.assertEqual(snapshot["capabilities"]["observatory_reason"], origin.CHANGED)
            self.assertIsNone(snapshot["observations"]["hardware"])
            self.assertEqual(snapshot["observations"]["benchmark"], report)
            with self.assertRaises(native.Error):
                app.perform("benchmark", {"config": app.config})
            self.assertEqual(run.call_count, 2)
