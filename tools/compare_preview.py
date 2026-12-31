"""Compare preview_bench speed reports offline. Ratios use the first file as the reference."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

if __package__:
    from .preview_bench import summarize
else:
    from preview_bench import summarize


TURNS = tuple(f"{kind}{i}" for i in (1, 2, 3) for kind in ("review", "follow"))
WORK = ("drafted", "proposed", "accepted", "verified_batches", "verified_rows", "repaired", "replayed",
        "lookup_batches", "lookup_proposed", "lookup_accepted", "joint_batches", "joint_proposed", "joint_accepted")
RATES = ("total_s", "fresh_tps", "follow_tps", "decode_tps")


def measure(report):
    records = report.get("records", {})
    if set(records) != {*TURNS, "select"}:
        raise ValueError("expected six review turns and the select check from preview_bench")
    # Pre-rounds releases wrote exactly one report per process.
    index, count = report.get("round", 1), report.get("rounds", 1)
    phase = "new" if index == 1 else "resident"
    startup = report["startup_s"]
    valid_start = startup > 0 if index == 1 else startup == 0
    if not 1 <= index <= count or report.get("load_phase", phase) != phase or not valid_start:
        raise ValueError("inconsistent round or load time")
    for name, row in records.items():
        e = row["engine"]
        if (row.get("error") or row["finish"] not in ("stop", "length") or row["finish"] != e["reason"]
                or row["new_tokens"] != e["input_tokens"] - e["cached_tokens"]):
            raise ValueError(f"{name} has an incomplete or inconsistent ledger")
    # Always reconstruct timing from the same six rows, including for old reports.
    s = summarize(records)
    if any(not s[k] or not isfinite(s[k]) or s[k] <= 0 for k in RATES):
        raise ValueError("missing or nonpositive timing")
    engines = [records[name]["engine"] for name in TURNS]
    counts = {key: sum(e[key] for e in engines) for key in ("drafted", "proposed", "accepted")
              if all(e.get(key) is not None for e in engines)}
    # Expert payload is a logical byte count. Driver and PCIe overheads
    # cannot be inferred from it. Never include the seventh grading turn.
    if all(e.get("expert_h2d_bytes") is not None and e.get("expert_prefill_bytes") is not None
           for e in engines):
        counts["decode_expert_bytes"] = sum(e["expert_h2d_bytes"] - e["expert_prefill_bytes"] for e in engines)
    return dict(phase=phase, round=index, rounds=count, startup_s=report["startup_s"],
                decode_share_pct=s["decode_ms"] / (10 * s["total_s"]), **counts, **s)


def differences(base, run):
    """Check seven input and output signatures, including per-turn speculation counts."""
    changed, missing = {}, set()

    def check(group, key, a, b):
        if a is None or b is None or a == "" or b == "":
            missing.add(key)
        elif a != b:
            changed.setdefault(group, []).append(key)

    for key in ("scenario", "model", "plan", "devices"):
        check("setup", key, base.get(key) or None, run.get(key) or None)
    if base.get("settings_sha256") and run.get("settings_sha256"):
        check("setup", "settings", base["settings_sha256"], run["settings_sha256"])
    else:
        check("setup", "recipe", base.get("recipe"), run.get("recipe"))

    def weights(item):
        return [(w["bytes"], w["sampled_sha256"]) for w in item.get("weights", [])] or None

    def batches(engine):
        return [{k: v for k, v in b.items() if k != "elapsed_ms"} for b in engine.get("draft_cost", ())]

    check("setup", "weights", weights(base), weights(run))
    if not base.get("exe_sha256") or not run.get("exe_sha256"):
        missing.add("exe_sha256")
    for name in (*TURNS, "select"):
        a, b = base["records"][name], run["records"][name]
        for group, keys in (("inputs", ("input_sha256", "new_tokens")),
                            ("outputs", ("output_sha256", "finish"))):
            for key in keys:
                check(group, f"{name}.{key}", a.get(key), b.get(key))
        x, y = a["engine"], b["engine"]
        for group, keys in (("inputs", ("input_tokens", "cached_tokens", "max_tokens", "reasoning_effort")),
                            ("outputs", ("output_tokens", "reasoning_tokens")), ("speculation", WORK)):
            for key in keys:
                check(group, f"{name}.{key}", x.get(key), y.get(key))
        for key in ("flash_triple", "flash_ahead", "draft_confidence"):
            if x.get(key) != y.get(key):
                changed.setdefault("speculation", []).append(f"{name}.{key}")
        if batches(x) != batches(y):
            changed.setdefault("speculation", []).append(f"{name}.draft_cost")
        if name == "select":
            for key in ("grade", "fields_correct"):
                check("outputs", f"{name}.{key}", a[key], b[key])
    if missing:
        changed["missing"] = sorted(missing)
    return changed


def compare(reports):
    base, results = reports[0], [measure(run) for run in reports]
    reference, seen = results[0], set()
    for run, row in zip(reports, results):
        row["differences"] = differences(base, run)
        for field, key in (("same_binary", "exe_sha256"), ("same_load", "load_id")):
            row[field] = run[key] == base[key] if run.get(key) and base.get(key) else None
        # Legacy reports have unique HTTP request IDs but no load ID.
        identity = run["records"]["review1"].get("id")
        if run.get("load_id"):
            identity = run["load_id"], row["round"]
        if identity:
            if identity in seen:
                row["differences"]["duplicate"] = ["same process and round"]
            seen.add(identity)
        if not row["differences"]:
            row["ratios"] = {k: row[k] / reference[k] for k in RATES}
            wall = 1000 * (row["total_s"] - reference["total_s"])
            prompt = row["prompt_ms"] - reference["prompt_ms"]
            decode = row["decode_ms"] - reference["decode_ms"]
            row["delta_ms"] = dict(total=wall, prefill=prompt, decode=decode, other=wall-prompt-decode)
            row["turns"] = {}
            for name in TURNS:
                current = run["records"][name]
                old = base["records"][name]["engine"]
                row["turns"][name] = dict(decode_delta_ms=current["engine"]["decode_ms"] - old["decode_ms"],
                                          p95_gap_ms=current.get("p95_gap_ms"))
    medians = {}
    for phase in ("new", "resident"):
        rows = [r for r in results if r["phase"] == phase and r["same_binary"] and not r["differences"]]
        if rows:
            medians[phase] = dict(n=len(rows), **{k: median(r[k] for r in rows) for k in RATES})
    return dict(reports=results, medians=medians)


def display(result):
    print("Process    Load s   Six s   Review tok/s   Decode tok/s   Decode %   Review PLE ms   Report")
    for i, row in enumerate(result["reports"]):
        ple = row["fresh_ple_read_ms"]
        read = "-" if ple is None else f"{ple:.1f}"
        print(f"{row['phase']:9} {row['startup_s']:7.2f} {row['total_s']:7.3f} {row['fresh_tps']:14.1f} "
              f"{row['decode_tps']:14.1f} {row['decode_share_pct']:10.1f} {read:>15}   {row['file']}")
        if "drafted" in row:
            print(f"  Six turns  {row['generated']} output tokens  {row['drafted']} drafted  "
                  f"{row.get('proposed', '-')} proposed  {row.get('accepted', '-')} accepted")
        if row.get("decode_expert_bytes"):
            print(f"  Decode MoE {row['decode_expert_bytes']/2**30:.2f} GiB expert payload")
        if row.get("decode_ple_ms") is not None:
            print(f"  Decode PLE {row['decode_ple_ms']:.1f} ms in table reads")
        if row["truncated"]:
            print("  Output limit reached on " + ", ".join(row["truncated"]))
        if row["differences"]:
            for group, keys in row["differences"].items():
                detail = ", ".join(keys[:5])
                if len(keys) > 5:
                    detail += f", +{len(keys)-5} more (see --json)"
                print(f"  Unpaired ({group}) {detail}")
        elif i:
            r, d = row["ratios"], row["delta_ms"]
            build = "" if row["same_binary"] else "Different binary. "
            print(f"  {build}Run/base  six {r['total_s']:.3f}x  review {r['fresh_tps']:.3f}x  "
                  f"decode {r['decode_tps']:.3f}x")
            print(f"  Delta ms  six {d['total']:+.1f}  prefill {d['prefill']:+.1f}  "
                  f"decode {d['decode']:+.1f}  other {d['other']:+.1f}")
    for phase, m in result["medians"].items():
        print(f"{phase} median (n={m['n']}, same binary, matching inputs/outputs/speculation)  "
              f"{m['total_s']:.3f} s  review {m['fresh_tps']:.1f}  decode {m['decode_tps']:.1f} tok/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--json", action="store_true", help="include per-turn decode changes and visible gaps")
    args = parser.parse_args()
    paths = [args.base, *args.runs]
    try:
        result = compare([json.loads(path.read_bytes()) for path in paths])
    except (OSError, KeyError, TypeError, ValueError) as err:
        parser.error(f"Cannot compare speed reports. {err}")
    for path, row in zip(paths, result["reports"]):
        row["file"] = path.name
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)
    return 2 if any(row["differences"] for row in result["reports"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
