"""Small hand-written planning fixtures; no GPU, model, or benchmark."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools import budget_breakpoints as scan


MIB = scan.MIB


def point(requested, effective, allocated, resident, window, **layout):
    # A minimal subset of the native report_plan fields, not measured data.
    plan = dict(model_id="qwen4-35b-a3b", variant="iq3_xxs", weight_profile="mixed_iq",
                goal="manual", parallel=1, context_per_lane=8192,
                resident_expert_layers=resident, expert_cache_slots=256, mtp_max=0,
                adaptive_mtp=False, lookup_max=7, prefill_window=window, kv_format="f32",
                kv_layers=30, kv_fp16_layers=0, kv_i8_layers=0, kv_prefix_tokens=0,
                kv_fp16_prefix_tokens=0, matmul="staged", codec_policy="baseline", graph=True,
                vram_bytes=allocated*MIB, peak_host_bytes=1024*MIB, peak_pinned_bytes=64*MIB,
                stages=[dict(gpu=0, sm=75, begin=0, end=40, bytes=allocated*MIB)])
    plan.update(layout)
    return dict(format=scan.POINT_FORMAT,
                identity=dict(host="private-host", device="private-card", engine="private-build",
                              weights="private-weights", settings="private-session"),
                fixed_args=["--gpu", "0", "--ram-mib", "8192", "--pinned-mib", "128",
                            "--reserve-mib", "512", "--disk-mib", "0", "--cores", "4",
                            "--context", "8192", "--parallel", "1", "--max-tokens", "1024",
                            "--matmul", "boost", "--mtp", "auto", "--lookup", "7"],
                requested_vram_mib=requested, effective_vram_bytes=effective*MIB,
                effective_ram_bytes=8192*MIB, plan=plan)


# The middle observation is clamped by free memory; the highest-budget plan
# uses less VRAM after changing KV layout. Sorting by allocation is wrong.
LOW = point(8192, 8192, 8020, 12, 512)
MID = point(8448, 8320, 8290, 14, 512)
HIGH = point(8576, 8576, 8000, 14, 1024, mtp_max=2, adaptive_mtp=True,
             kv_format="mixed", kv_fp16_layers=15, kv_fp16_prefix_tokens=2048)
DUPLICATE = {**HIGH, "requested_vram_mib": 8704}


class BudgetBreakpointsTest(unittest.TestCase):
    def test_native_grants(self):
        item = deepcopy(MID)
        for key in ("effective_vram_bytes", "effective_ram_bytes"):
            item["plan"][key] = item.pop(key)
        self.assertEqual(scan.scan([LOW, item]), scan.scan([LOW, MID]))
        item["effective_vram_bytes"] = 8448 * MIB
        with self.assertRaisesRegex(ValueError, "disagrees"):
            scan.scan([LOW, item])

    def test_effective_budget_order_and_observed_changes(self):
        result = scan.scan([HIGH, LOW, MID])
        rows = result["observations"]
        self.assertEqual([r["budget_bytes"]//MIB for r in rows], [8192, 8320, 8576])
        self.assertEqual([r["planned_bytes"]//MIB for r in rows], [8020, 8290, 8000])
        first, second = result["transitions"]
        self.assertEqual(first["increment_bytes"], 128*MIB)
        self.assertEqual(first["changes"], [
            dict(field="resident_expert_layers", before=12, after=14)])
        self.assertEqual(second["increment_bytes"], 256*MIB)
        self.assertEqual(second["planned_delta_bytes"], -290*MIB)
        self.assertEqual({r["field"] for r in second["changes"]}, {
            "mtp_max", "adaptive_mtp", "prefill_window", "kv_format",
            "kv_fp16_layers", "kv_fp16_prefix_tokens"})
        self.assertIn("adjacent observed", result["scope"])
        unchanged = {**LOW, "effective_vram_bytes": 8200*MIB, "requested_vram_mib": 8200}
        same = scan.scan([LOW, unchanged])
        self.assertEqual(same["transitions"], [])

    def test_placement_only_changes_and_missing_fields(self):
        capacities = dict(document_slots=4, document_bytes=264833024, decode_extra_slots=99,
                          cpu_gate_slots=2, projection_cache_bytes=64*MIB)
        low = point(8192, 8192, 8020, 12, 512, **dict.fromkeys(capacities, 0))
        high = point(8448, 8320, 8020, 12, 512, **capacities)
        change, = scan.scan([high, low])["transitions"]
        self.assertEqual(change["planned_delta_bytes"], 0)
        self.assertEqual({c["field"]: c["after"] for c in change["changes"]}, capacities)
        with self.assertRaisesRegex(ValueError, "inconsistent layout fields"):
            scan.scan([LOW, high])
        high["plan"]["document_slots"] = True
        with self.assertRaisesRegex(ValueError, "document_slots"):
            scan.scan([low, high])

    def test_duplicates_and_conflicting_observations(self):
        result = scan.scan([DUPLICATE, LOW, MID, HIGH])
        self.assertEqual(len(result["observations"]), 3)
        self.assertEqual(result["observations"][-1]["samples"], 2)
        self.assertEqual(result["observations"][-1]["requested_mib"], [8576, 8704])
        conflict = deepcopy(DUPLICATE)
        # Even an unreported plan detail can indicate an incomparable state.
        conflict["plan"]["estimated_prefill_saved_us"] = 1
        with self.assertRaisesRegex(ValueError, "same effective budget"):
            scan.scan([LOW, HIGH, conflict])

    def test_mixed_provenance_or_dimension_refused(self):
        def replace_arg(row, key, value):
            i = row["fixed_args"].index(key)
            row["fixed_args"][i+1] = value

        changes = [lambda r, key=key: r["identity"].update({key: "different"})
                   for key in scan.IDENTITIES]
        changes += [
            lambda r: replace_arg(r, "--pinned-mib", "256"),
            lambda r: replace_arg(r, "--ram-mib", "16384"),
            lambda r: replace_arg(r, "--cores", "6"),
            lambda r: replace_arg(r, "--mtp", "2"),
            lambda r: r.update(effective_ram_bytes=4096*MIB),
            lambda r: r["plan"].update(variant="other"),
            lambda r: r["plan"]["stages"][0].update(sm=86),
            lambda r: (replace_arg(r, "--context", "4096"), r["plan"].update(context_per_lane=4096)),
            lambda r: (replace_arg(r, "--parallel", "2"), r["plan"].update(parallel=2)),
        ]
        # An omitted SM is unknown (e.g. the current Bonsai report), not
        # a reason to infer the physical device from an ordinal.
        missing = [deepcopy(LOW), deepcopy(MID)]
        for row in missing:
            row["plan"]["stages"][0].pop("sm")
        self.assertIsNone(scan.scan(missing)["native"]["sm"])
        changes += [lambda r: r["plan"]["stages"][0].pop("sm")]
        for change in changes:
            row = deepcopy(MID)
            change(row)
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "incompatible"):
                scan.scan([LOW, row])

    def test_incomplete_raw_plan_or_bad_budget_refused(self):
        with self.assertRaisesRegex(ValueError, "raw plan alone"):
            scan.scan([LOW["plan"], MID["plan"]])
        edits = [
            lambda r: r.pop("effective_vram_bytes"),
            lambda r: r.update(effective_vram_bytes=0),
            lambda r: r.update(effective_ram_bytes=0),
            lambda r: r.update(effective_vram_bytes=9000*MIB),
            lambda r: r.update(effective_vram_bytes=True),
            lambda r: r.update(effective_vram_bytes=10*MIB),
            lambda r: r.pop("effective_ram_bytes"),
            lambda r: r["plan"]["stages"].append({"gpu": 1}),
            lambda r: r["plan"].update(prefill_helper={"gpu": 1}),
            lambda r: r["plan"].pop("kv_fp16_layers"),
            lambda r: r["plan"].update(kv_i8_layers=31),
            lambda r: r["fixed_args"].extend(["--gpu", "1"]),
            lambda r: r["fixed_args"].extend(["--vram-mib", "8448"]),
            lambda r: r["fixed_args"].extend(["--replica", "0:1:512"]),
            lambda r: r["fixed_args"].extend(["--gpu=1"]),
            lambda r: r["fixed_args"].remove("--cores"),
        ]
        for edit in edits:
            row = deepcopy(MID)
            edit(row)
            with self.subTest(row=row), self.assertRaises(ValueError):
                scan.scan([LOW, row])
        # Refuse host-budget-altering modes even if both points use them;
        # this is a scope check, not merely a mismatched settings check.
        for option in ("--vision-reader", "--experimental-project-draft"):
            low, mid = deepcopy(LOW), deepcopy(MID)
            for row in (low, mid):
                row["fixed_args"].extend([option, "fixture"])
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, option):
                scan.scan([low, mid])
        with self.assertRaisesRegex(ValueError, "distinct"):
            scan.scan([HIGH, DUPLICATE])

    def test_point_errors_identify_input_position(self):
        invalid = deepcopy(HIGH)
        invalid.pop("effective_ram_bytes")
        with self.assertRaisesRegex(ValueError, r"input #3: expected"):
            scan.scan([LOW, MID, invalid])
        changed = deepcopy(HIGH)
        changed["identity"]["device"] = "different"
        with self.assertRaisesRegex(ValueError, r"input #2: incompatible.*reference #1"):
            scan.scan([LOW, changed])
        conflict = deepcopy(DUPLICATE)
        conflict["plan"]["projection_cache_bytes"] = 1
        with self.assertRaisesRegex(ValueError, r"input #3: different native plans.*input #2"):
            scan.scan([LOW, HIGH, conflict])

    def test_cli_saved_plan_files_and_private_labels(self):
        tool = Path(scan.__file__)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = []
            for i, point in enumerate((MID, LOW, HIGH, DUPLICATE)):
                point_file = root / f"point {i}.json"
                native_file = root / f"native plan {i}.json"
                native_file.write_text(json.dumps(point["plan"]), encoding="utf-8")
                point_file.write_text(json.dumps({**point, "plan": native_file.name}), encoding="utf-8")
                files.append(str(point_file))
            result = subprocess.run([sys.executable, str(tool), *files], text=True,
                                    capture_output=True, check=True)
            report = json.loads(result.stdout)
            self.assertEqual(report, scan.scan([LOW, MID, HIGH, DUPLICATE]))
            self.assertNotIn("private-", result.stdout)
            self.assertNotIn(str(root), result.stdout)
            table = subprocess.run([sys.executable, str(tool), "--table", *files], text=True,
                                   capture_output=True, check=True).stdout
            self.assertIn("resident_expert_layers: 12 -> 14", table)
            self.assertIn(f"{HIGH['effective_vram_bytes']}\t{256*MIB}\t8576,8704\t"
                          f"{HIGH['plan']['vram_bytes']}\t2", table)
            native_file.write_text('{"vram_bytes":1,"vram_bytes":2}', encoding="utf-8")
            bad = subprocess.run([sys.executable, str(tool), *files], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse(bad.stdout)
            self.assertIn("input #4: duplicate JSON key", bad.stderr)
            self.assertNotIn(str(root), bad.stderr)
            native_file.unlink()
            missing = subprocess.run([sys.executable, str(tool), *files], capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertFalse(missing.stdout)
            self.assertIn("input #4: cannot read saved point or plan", missing.stderr)
            self.assertNotIn(str(root), missing.stderr)


if __name__ == "__main__":
    unittest.main()
