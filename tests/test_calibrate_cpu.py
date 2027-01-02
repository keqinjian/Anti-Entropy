"""Optional integration test: set AE_CPU_CALIBRATE to a built CPU probe."""
import csv
import io
import os
import pathlib
import subprocess
import unittest


@unittest.skipUnless(os.environ.get("AE_CPU_CALIBRATE"), "independent CPU probe not built")
class CpuCalibrationTests(unittest.TestCase):
    def run_probe(self, *args):
        return subprocess.run(
            [str(pathlib.Path(os.environ["AE_CPU_CALIBRATE"]).resolve()), *args],
            capture_output=True, text=True, timeout=30,
        )

    def test_counts_and_same_work(self):
        result = self.run_probe(
            "--cores", "3", "--ram-mib", "96",
            "--large-mib", "1", "--work-mib", "2", "--repeats", "3",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = list(csv.DictReader(io.StringIO(result.stdout)))
        workers = sorted({int(row["workers"]) for row in rows})
        self.assertIn(workers, ([1], [1, 2], [1, 2, 3]))
        self.assertEqual(len(rows), 4 * len(workers))
        self.assertEqual(len({(r["workers"], r["operation"], r["working_set"]) for r in rows}), len(rows))
        for row in rows:
            working_set = int(row["working_set_bytes"])
            traffic = int(row["logical_bytes"])
            self.assertEqual(int(row["requested_bytes_per_array"]), 2 * 1024**2)
            self.assertEqual(traffic, working_set * int(row["passes"]))
            self.assertEqual(traffic, (2 if row["operation"] == "read_sum" else 4) * 1024**2)
            self.assertEqual(row["samples_requested"], "3")
            self.assertEqual(row["samples_valid"], "3")
            self.assertEqual(row["samples_failed"], "0")
            self.assertGreater(float(row["median_ms"]), 0)
            self.assertGreaterEqual(float(row["p95_ms"]), float(row["median_ms"]))
            self.assertAlmostEqual(
                float(row["median_logical_GBps"]),
                traffic / float(row["median_ms"]) / 1e6,
                delta=float(row["median_logical_GBps"]) * 1e-7,
            )

    @unittest.skipUnless(hasattr(os, "sched_getaffinity"), "Linux affinity only")
    def test_parent_affinity_not_widened(self):
        parent = os.sched_getaffinity(0)
        child_cpu = min(parent)
        result = subprocess.run(
            [str(pathlib.Path(os.environ["AE_CPU_CALIBRATE"]).resolve()),
             "--cores", "4294967295", "--ram-mib", "80", "--large-mib", "1",
             "--work-mib", "1", "--repeats", "3"],
            preexec_fn=lambda: os.sched_setaffinity(0, {child_cpu}),
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("requested_cores=4294967295 effective_max_cores=1", result.stderr)
        rows = list(csv.DictReader(io.StringIO(result.stdout)))
        self.assertEqual({r["workers"] for r in rows}, {"1"})
        self.assertEqual(os.sched_getaffinity(0), parent)

    def test_nondivisible_requested_work(self):
        result = self.run_probe(
            "--cores", "1", "--ram-mib", "64",
            "--large-mib", "3", "--work-mib", "4", "--repeats", "3",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = list(csv.DictReader(io.StringIO(result.stdout)))
        self.assertEqual(len(rows), 4)
        for row in rows:
            factor = 2 if row["operation"] == "copy" else 1
            actual_mib = 4 if row["working_set"] == "small_repeated" else 6
            self.assertEqual(int(row["requested_bytes_per_array"]), 4 * 1024**2)
            self.assertEqual(int(row["logical_bytes"]), factor * actual_mib * 1024**2)

    def test_refuse_budget_before_measurement(self):
        result = self.run_probe("--cores", "1", "--ram-mib", "1")
        self.assertEqual(result.returncode, 2)
        self.assertFalse(result.stdout)
        self.assertIn("CPU calibration RAM short by", result.stderr)

    def test_invalid_arguments(self):
        for args in (
            ("--cores", "0", "--ram-mib", "128"),
            ("--cores", "4294967296", "--ram-mib", "128"),
            ("--cores", "1", "--ram-mib", "128", "--repeats", "2"),
            ("--cores", "1", "--ram-mib", "128", "--large-mib", "1025"),
            ("--cores", "1", "--ram-mib", "128", "--work-mib", "-1"),
        ):
            with self.subTest(args=args):
                result = self.run_probe(*args)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)


if __name__ == "__main__":
    unittest.main()
