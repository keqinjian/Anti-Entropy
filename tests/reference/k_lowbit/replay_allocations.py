"""Replay exact published tensor allocations using sparse descriptor fixtures.

Provide the eight local allocation manifests from ISTA-DASLab revision
5b8788d17dd22efd7ba0b78c05ac2d02ce35a121, not model weight files.
No network calls; no weight payload is read or inferred.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from compat_cli import CompatCli, GiB, NAMES, PLE

BLOBS = {
    "IQ2_S": "bd6b515c0598cfccf21da1b93ee12862c567204c",
    "IQ3_S": "1b3a52b0290d498f15afb235c3c220affb9afa9d",
    "IQ3_XXS": "08d28f2318c8257bbd3fd55cfb5375efebdb48ba",
    "Q2_K_XL": "b8b9868bc21016b7ff11fd396f3df6c1080e335b",
    "Q3_K": "060eac69f0f740ab09165d870e651c31e8a1e83c",
    "Q3_K_XL": "92461656e4e678157fb5e93d43cfb5c8f72f113a",
    "Q3_K_XXS": "6e0f5bfc2ebf76aaae14adfcac95184a7c483401",
    "Q4_K_S": "f7424704de8f10018e3fe1bb04324ef9c4009f12",
}


def replay(exe, directory):
    ids = {value: key for key, value in NAMES.items()}
    for variant, expected_blob in BLOBS.items():
        path = directory / f"Qwen4-35B-A3B-GSQ-RCO-{variant}.rco-allocation.txt"
        data = path.read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if blob != expected_blob:
            raise ValueError(f"{path.name}: not the pinned allocation")
        assignments = dict(line.split(": ", 1) for line in data.decode().splitlines()
                           if line and not line.startswith("#"))
        with TemporaryDirectory(prefix="ae-rco-") as tmp:
            fixture = CompatCli()
            fixture.ae, fixture.folder = exe, Path(tmp)

            def replace(layout):
                fixture.assertEqual(set(layout) - {PLE}, set(assignments))
                for name, kind in assignments.items():
                    layout[name] = (ids[kind], *layout[name][1:])
                # Optional upstream PLE format, simulated using known shapes.
                # The published default is BF16 and is not verified here.
                layout[PLE] = (8, *layout[PLE][1:])

            first, _, layout, file_bytes = fixture.make_model("iq3_xxs", change=replace)
            report = fixture.report(first, expected="unsupported")
            raw = fixture.assert_partition(report, layout, file_bytes)
            fixture.assert_budgets(report, raw)
            expected = Counter(t for n, t in assignments.items()
                               if n.endswith("_exps.weight") and not n.startswith("blk.40."))
            fixture.assertEqual(expected, Counter(p["type"] for p in report["routed_projections"]))
            reference = sum("CPU reference decoder available" in issue["detail"]
                            for issue in report["issues"])
            fixture.assertEqual(reference, expected["Q2_K"] + expected["Q3_K"])
            missing = sum(issue["code"] == "unsupported_expert_encoding" for issue in report["issues"])
            core = sum(raw[group] for group in ("backbone", "embedding", "head", "other"))
            print(json.dumps({
                "pack": variant, "experts": dict(sorted(expected.items())),
                "reference_only": reference, "missing_routed": missing,
                "missing_other_routed": missing - reference,
                "raw_nonexpert_gib": round(core / GiB, 3),
                "raw_non_ple_no_mtp_gib": round((core + raw["routed"]) / GiB, 3),
                "raw_non_ple_with_mtp_gib": round((core + raw["routed"] + raw["mtp"]) / GiB, 3),
            }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ae", type=Path, required=True)
    parser.add_argument("--allocations", type=Path, required=True)
    args = parser.parse_args()
    replay(args.ae.resolve(strict=True), args.allocations.resolve(strict=True))
