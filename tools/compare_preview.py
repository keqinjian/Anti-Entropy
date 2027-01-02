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
VERIFICATION = ("verified_rows", "verified_batches")


def valid_count(value):
    return type(value) is int and value >= 0


def valid_time(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def identifier(value):
    return isinstance(value, str) and bool(value.strip())


def inconsistent_verification(engine):
    rows, batches = (engine.get(key) for key in VERIFICATION)
    return (valid_count(rows) and valid_count(batches) and
            (rows < batches or bool(rows) != bool(batches)))


def verification_work(records):
    """Observed target verification only; not ordinary decode or rejection replay."""
    engines = [records[name]["engine"] for name in TURNS]
    generated = [e["output_tokens"] for e in engines]
    first = sum(n > 0 for n in generated)
    steps = sum(max(0, n - 1) for n in generated)
    work = dict(generated_tokens=sum(generated), first_tokens=first, decode_tokens=steps)
    for key in VERIFICATION:
        values = [e.get(key) for e in engines]
        work[key] = sum(values) if all(valid_count(n) for n in values) else None
    # Each submitted batch has at least one target row, including the
    # pending input row. Validate each request before aggregating totals.
    if any(inconsistent_verification(e) for e in engines):
        work.update(dict.fromkeys(VERIFICATION))
    rows = work["verified_rows"]
    work["rows_per_decode_token"] = rows / steps if rows is not None and steps else None
    return work


def measure(report):
    records = report.get("records", {})
    if set(records) != {*TURNS, "select"}:
        raise ValueError("expected six review turns and the select check from preview_bench")
    # Pre-rounds releases wrote exactly one report per process.
    index, count = report.get("round", 1), report.get("rounds", 1)
    phase = "new" if index == 1 else "resident"
    startup = report["startup_s"]
    valid_start = valid_time(startup) and (startup > 0 if index == 1 else startup == 0)
    if (type(index) is not int or type(count) is not int or not 1 <= index <= count
            or report.get("load_phase", phase) != phase or not valid_start):
        raise ValueError("inconsistent round or load time")
    for name, row in records.items():
        e = row["engine"]
        if (row.get("error") or row["finish"] not in ("stop", "length") or row["finish"] != e["reason"]
                or not all(valid_count(e[k]) for k in ("input_tokens", "cached_tokens", "output_tokens"))
                or not valid_count(row["new_tokens"]) or e["cached_tokens"] > e["input_tokens"]
                or row["new_tokens"] != e["input_tokens"] - e["cached_tokens"]
                or e["output_tokens"] == 0):
            raise ValueError(f"{name} has an incomplete or inconsistent ledger")
        # Historical reports may lack these fields, but cannot be paired
        # without them. A counted terminal EOS at the cap can still be stop.
        limit, reasoning = e.get("max_tokens"), e.get("reasoning_tokens")
        if (limit is not None and (not valid_count(limit) or e["output_tokens"] > limit
                                  or row["finish"] == "length" and e["output_tokens"] != limit)
                or reasoning is not None and (not valid_count(reasoning) or reasoning > e["output_tokens"])):
            raise ValueError(f"{name} has an inconsistent output count or limit")
        if name in TURNS:
            timing = (row["first_ms"], row["total_ms"], e["prompt_ms"], e["decode_ms"])
            optional = (row.get("p95_gap_ms"), e.get("ple_read_ms"), e.get("decode_ple_ms"))
            if (not all(valid_time(v) for v in timing)
                    or any(v is not None and not valid_time(v) for v in optional)
                    or not row["total_ms"] or row["first_ms"] > row["total_ms"]
                    or row["new_tokens"] and not e["prompt_ms"]
                    or e["output_tokens"] > 1 and not e["decode_ms"]):
                raise ValueError(f"{name} has an invalid timing")
    select = records["select"]
    if not isinstance(select["grade"], str) or not select["grade"] or not valid_count(select["fields_correct"]):
        raise ValueError("select has an invalid grade")
    # Always reconstruct timing from the same six rows, including for old reports.
    s = summarize(records)
    if any(not s[k] or not isfinite(s[k]) or s[k] <= 0 for k in RATES):
        raise ValueError("missing or nonpositive timing")
    engines = [records[name]["engine"] for name in TURNS]
    counts = {key: sum(e[key] for e in engines) for key in ("drafted", "proposed", "accepted")
              if all(valid_count(e.get(key)) for e in engines)}
    # Expert payload is a logical byte count. Driver and PCIe overheads
    # cannot be inferred from it. Never include the seventh grading turn.
    if all(valid_count(e.get("expert_h2d_bytes")) and valid_count(e.get("expert_prefill_bytes"))
           and e["expert_h2d_bytes"] >= e["expert_prefill_bytes"] for e in engines):
        counts["decode_expert_bytes"] = sum(e["expert_h2d_bytes"] - e["expert_prefill_bytes"] for e in engines)
    return dict(phase=phase, round=index, rounds=count, startup_s=report["startup_s"],
                decode_share_pct=s["decode_ms"] / (10 * s["total_s"]),
                verification_work=verification_work(records), **counts, **s)


def differences(base, run):
    """Check seven input and output signatures, including per-turn speculation counts."""
    changed, missing = {}, set()

    def check(group, key, a, b):
        signature = key.endswith("_sha256") or key in ("scenario", "model", "settings", "recipe")
        if a is None or b is None or a == "" or b == "" or signature and not (identifier(a) and identifier(b)):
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
        parts = item.get("weights", [])
        if not parts or any(not identifier(w.get("sampled_sha256")) or not valid_count(w.get("bytes"))
                            or not w["bytes"] for w in parts):
            return None
        return [(w["bytes"], w["sampled_sha256"]) for w in parts]

    def batches(engine):
        costs = engine.get("draft_cost", [])
        if not isinstance(costs, list) or not all(isinstance(b, dict) for b in costs):
            raise ValueError("invalid draft_cost")
        return [{k: v for k, v in b.items() if k != "elapsed_ms"} for b in costs]

    check("setup", "weights", weights(base), weights(run))
    if not identifier(base.get("exe_sha256")) or not identifier(run.get("exe_sha256")):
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
                if group == "speculation" and any(v is not None and not valid_count(v)
                                                 for v in (x.get(key), y.get(key))):
                    changed.setdefault("invalid", []).append(f"{name}.{key}")
                else:
                    check(group, f"{name}.{key}", x.get(key), y.get(key))
        if any(inconsistent_verification(e) for e in (x, y)):
            changed.setdefault("invalid", []).append(f"{name}.verified_rows")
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


def compare_work(reference, row):
    """Matched six-turn counts are descriptive, never a speed ratio."""
    diff = row["differences"]
    # The seventh grading request and missing nonverification counters
    # matter to strict ratios, but are not part of this observed workload.
    unmatched = [key for group in ("inputs", "outputs", "invalid", "missing")
                 for key in diff.get(group, ()) if key.split(".")[0] in TURNS
                 and (group != "missing" or key.split(".")[-1] not in WORK
                      or key.split(".")[-1] in VERIFICATION)]
    unmatched += [key for group in ("setup", "missing") for key in diff.get(group, ())
                  if key in ("scenario", "model")]
    if diff.get("duplicate"):
        unmatched.append("duplicate report")
    if any(r["verification_work"][key] is None for r in (reference, row) for key in VERIFICATION):
        unmatched.append("missing or invalid verification counts")
    if unmatched:
        return dict(matched=False, reasons=sorted(set(unmatched)))
    a, b = reference["verification_work"], row["verification_work"]
    changed = set(diff.get("speculation", ()))
    return dict(matched=True,
                same_verification_counts=not any(f"{name}.{key}" in changed for name in TURNS
                                                 for key in VERIFICATION),
                verified_rows_delta=b["verified_rows"] - a["verified_rows"],
                verified_batches_delta=b["verified_batches"] - a["verified_batches"])


def compare(reports):
    base, results = reports[0], [measure(run) for run in reports]
    reference, seen = results[0], set()
    for i, (run, row) in enumerate(zip(reports, results)):
        row["differences"] = differences(base, run)
        for field, key in (("same_binary", "exe_sha256"), ("same_load", "load_id")):
            row[field] = run[key] == base[key] if run.get(key) and base.get(key) else None
        # Legacy reports have unique HTTP request IDs but no load ID.
        identities = []
        for name in TURNS:
            turn = run["records"][name]
            client, server = turn.get("id"), turn["engine"].get("id")
            if identifier(client) and identifier(server) and client != server:
                raise ValueError(f"{name} request ID disagrees with its ledger")
            identity = client if identifier(client) else server
            if identifier(identity):
                identities.append(("request", identity))
        identity = run.get("load_id")
        if identifier(identity):
            identities.append(("load", identity, row["round"]))
        if not identities:
            # Changing report metadata cannot make a copy of six anonymous turns independent.
            identities.append(("anonymous", json.dumps([run["records"][n] for n in TURNS], sort_keys=True)))
        if len(set(identities)) != len(identities) or any(key in seen for key in identities):
            row["differences"]["duplicate"] = ["repeated process round or timed request"]
        seen.update(identities)
        if i and reference["differences"].get("duplicate"):
            row["differences"].setdefault("duplicate", []).append("reference repeats a timed request")
        row["work_comparison"] = compare_work(reference, row)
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
        work = row["verification_work"]
        rate = work["rows_per_decode_token"]
        rate = "-" if rate is None else f"{rate:.3f}"
        rows, batches = ("-" if work[key] is None else work[key] for key in VERIFICATION)
        print(f"  Verification (six turns only): {work['generated_tokens']} output tokens "
              f"({work['first_tokens']} first, {work['decode_tokens']} decode), "
              f"{rows} target rows / {batches} batches, {rate} rows/decode token")
        pairing = row["work_comparison"]
        if i and pairing["matched"]:
            status = "match" if pairing["same_verification_counts"] else "differ"
            print(f"  Matched six-turn responses; per-turn verification counts {status}. "
                  f"Run minus base: {pairing['verified_rows_delta']:+d} rows, "
                  f"{pairing['verified_batches_delta']:+d} batches (not a speed comparison)")
        elif not pairing["matched"]:
            print("  Work counts not paired: " + ", ".join(pairing["reasons"]))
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
        for path, row in zip(paths, result["reports"]):
            row["file"] = path.name
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            display(result)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as err:
        parser.error(f"Cannot compare speed reports. {err}")
    return 2 if any(row["differences"] for row in result["reports"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
