"""Compare adjacent, already captured single-GPU capacity plans. Never launch ae."""
import argparse
import json
from pathlib import Path
import re
import sys


POINT_FORMAT = "ae.budget-point/1"
REPORT_FORMAT = "ae.budget-breakpoints/1"
MIB = 1 << 20
# Plan allocation (vram_bytes) is not the requested cap or the effective budget.
FIXED_NUMBERS = {
    "--gpu": 0, "--ram-mib": 1, "--pinned-mib": 0, "--reserve-mib": 0,
    "--disk-mib": 0, "--cores": 1, "--context": 1, "--parallel": 1, "--max-tokens": 1,
}
IDENTITIES = ("host", "device", "engine", "weights", "settings")
COUNTS = (
    "resident_expert_layers", "expert_cache_slots", "mtp_max", "lookup_max",
    "prefill_window", "kv_layers", "kv_fp16_layers", "kv_i8_layers",
    "kv_prefix_tokens", "kv_fp16_prefix_tokens",
)
SWITCHES = ("adaptive_mtp", "mtp_cost", "graph")
STRINGS = ("kv_format", "matmul", "codec_policy")
# Older native reports omit some capacities. Missing does not mean zero.
PLACEMENT = (
    "document_slots", "document_bytes", "decode_extra_slots", "expert_down_slots",
    "cpu_gate_slots", "elastic_slots", "projection_cache_bytes", "mapped_expert_bytes",
    "mapped_embedding_bytes", "file_embedding_bytes", "ssd_backing_bytes",
)


def natural(value, name, minimum=0):
    if type(value) is not int or not minimum <= value < (1 << 64):
        raise ValueError(f"{name} must be an integer >= {minimum} within uint64")
    return value


def label(value, name):
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        raise ValueError(f"{name} needs a nonempty value")
    return value


def fixed_settings(args):
    # Compare the captured option vector, not a reimplementation of ae's
    # parser or guessed defaults. Numeric budget dimensions must be explicit.
    if not isinstance(args, list) or any(not isinstance(arg, str) for arg in args):
        raise ValueError("fixed_args must be a list of original serve option strings")
    unsupported = ("--vram-mib", "--plan", "--cpu", "--cpu-int8", "--prefill-helper",
                   "--stage-cut", "--prefill-cut", "--split", "--flash-duet", "--replica",
                   "--vision-reader", "--experimental-project-draft")
    for arg in args:
        option = arg.split("=", 1)[0]
        if option in unsupported:
            raise ValueError(f"fixed_args does not support {option} in this single-GPU scan")
    fixed = {}
    for key, minimum in FIXED_NUMBERS.items():
        indices = [i for i, arg in enumerate(args) if arg == key]
        if (len(indices) != 1 or any(arg.startswith(key + "=") for arg in args)
                or indices[0]+1 >= len(args)
                or not re.fullmatch(r"[0-9]+", args[indices[0]+1])):
            raise ValueError(f"fixed_args requires exactly one explicit {key} integer")
        fixed[key] = natural(int(args[indices[0]+1]), key, minimum)
        if key.endswith("-mib"):
            natural(fixed[key] * MIB, key + " bytes")
    return fixed


def plan_point(point):
    if isinstance(point, dict) and isinstance(point.get("plan"), dict):
        point = point.copy()
        for key in ("effective_vram_bytes", "effective_ram_bytes"):
            if key in point["plan"]:
                value = natural(point["plan"][key], key, 1)
                if point.setdefault(key, value) != value:
                    raise ValueError(f"{key} disagrees with native plan")
    if (not isinstance(point, dict) or point.get("format") != POINT_FORMAT
            or set(point) != {"format", "identity", "fixed_args", "requested_vram_mib",
                              "effective_vram_bytes", "effective_ram_bytes", "plan"}):
        raise ValueError(f"expected {POINT_FORMAT} with explicit capacity and provenance; raw plan alone is insufficient")
    identity = point["identity"]
    if not isinstance(identity, dict) or set(identity) != set(IDENTITIES):
        raise ValueError("identity must identify host, device, engine, weights and settings")
    for key in IDENTITIES:
        label(identity[key], key)
    fixed = fixed_settings(point["fixed_args"])
    requested = natural(point["requested_vram_mib"], "requested_vram_mib", 1)
    natural(requested * MIB, "requested_vram_mib bytes", 1)
    budget = natural(point["effective_vram_bytes"], "effective_vram_bytes", 1)
    host_budget = natural(point["effective_ram_bytes"], "effective_ram_bytes", 1)
    if budget > requested * MIB or host_budget > fixed["--ram-mib"] * MIB:
        raise ValueError("effective budget exceeds requested cap")
    plan = point["plan"]
    if not isinstance(plan, dict):
        raise ValueError("plan must be the native JSON object")
    stages = plan.get("stages")
    if (not isinstance(stages, list) or len(stages) != 1 or not isinstance(stages[0], dict)
            or "prefill_helper" in plan or plan.get("flash_duet")):
        raise ValueError("only single-GPU plans with no helper or duet are supported")
    stage = stages[0]
    gpu = natural(stage.get("gpu"), "stage.gpu")
    # Bonsai currently omits SM in its native report. Never infer it from
    # an ordinal; the attested device identity is still required.
    sm = natural(stage["sm"], "stage.sm", 1) if "sm" in stage else None
    end = natural(stage.get("end"), "stage.end", 1)
    if gpu != fixed["--gpu"] or natural(stage.get("begin"), "stage.begin") != 0:
        raise ValueError("native stage differs from the declared single GPU")
    actual = natural(plan.get("vram_bytes"), "vram_bytes", 1)
    if natural(stage.get("bytes"), "stage.bytes", 1) != actual or actual > budget:
        raise ValueError("native allocation disagrees with stage bytes or exceeds effective VRAM budget")
    for field, limit in (("peak_host_bytes", host_budget), ("peak_pinned_bytes", fixed["--pinned-mib"] * MIB)):
        if natural(plan.get(field), field) > limit:
            raise ValueError(f"native {field} exceeds the declared host budget")
    for field, key in (("parallel", "--parallel"), ("context_per_lane", "--context")):
        if natural(plan.get(field), field, 1) != fixed[key]:
            raise ValueError(f"native {field} disagrees with the requested unswept dimension")
    layout = {}
    for field in COUNTS:
        layout[field] = natural(plan.get(field), field, 1 if field == "prefill_window" else 0)
    for field in SWITCHES:
        # report_plan emits this switch only when enabled.
        value = plan.get(field, False) if field == "mtp_cost" else plan.get(field)
        if type(value) is not bool:
            raise ValueError(f"{field} must be boolean")
        layout[field] = value
    for field in STRINGS:
        layout[field] = label(plan.get(field), field)
    for field in PLACEMENT:
        if field in plan:
            layout[field] = natural(plan[field], field)
    if (layout["resident_expert_layers"] > end
            or layout["kv_fp16_layers"] + layout["kv_i8_layers"] > layout["kv_layers"]):
        raise ValueError("invalid resident or KV layer counts")
    # Weight identifiers are supplied by the operator. The native names and
    # stage shape are an additional check, not a substitute for provenance.
    scope = dict(model_id=label(plan.get("model_id"), "model_id"), sm=sm, stage_end=end,
                 parallel=plan["parallel"], context=plan["context_per_lane"],
                 goal=label(plan.get("goal"), "goal"))
    for field in ("variant", "weight_profile"):
        if field in plan:
            scope[field] = label(plan[field], field)
    signature = dict(identity=identity, fixed_args=point["fixed_args"],
                     effective_ram_bytes=host_budget, native=scope)
    row = dict(budget_bytes=budget, requested_mib=[requested], planned_bytes=actual,
               headroom_bytes=budget-actual, samples=1, layout=layout)
    # At the same effective budget, only identical native plans are replicas.
    # Differences in unreported fields must not be silently averaged away.
    fingerprint = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return signature, row, fingerprint


def scan(points):
    reference = None
    by_budget = {}
    for index, point in enumerate(points, 1):
        try:
            signature, row, fingerprint = plan_point(point)
        except ValueError as exc:
            raise ValueError(f"input #{index}: {exc}") from None
        if reference is None:
            reference = signature
            fields = row["layout"].keys()
        if signature != reference:
            raise ValueError(f"input #{index}: incompatible provenance, native model/device, or unswept settings (reference #1)")
        key = row["budget_bytes"]
        if key in by_budget:
            existing, known, first = by_budget[key]
            if known != fingerprint:
                raise ValueError(f"input #{index}: different native plans at the same effective budget as input #{first}")
            existing["samples"] += 1
            existing["requested_mib"] = sorted(set(existing["requested_mib"] + row["requested_mib"]))
        elif row["layout"].keys() != fields:
            raise ValueError(f"input #{index}: inconsistent layout fields (reference #1)")
        else:
            by_budget[key] = (row, fingerprint, index)
    if len(by_budget) < 2:
        raise ValueError("at least two distinct effective VRAM budgets are needed")
    rows = [by_budget[key][0] for key in sorted(by_budget)]
    transitions = []
    for before, after in zip(rows, rows[1:]):
        changes = [dict(field=field, before=before["layout"][field], after=after["layout"][field])
                   for field in fields if before["layout"][field] != after["layout"][field]]
        if changes:
            transitions.append(dict(from_budget_bytes=before["budget_bytes"],
                                    to_budget_bytes=after["budget_bytes"],
                                    increment_bytes=after["budget_bytes"]-before["budget_bytes"],
                                    planned_delta_bytes=after["planned_bytes"]-before["planned_bytes"],
                                    changes=changes))
    # Do not export local provenance labels, settings/paths or raw plan JSON.
    native = reference["native"]
    return dict(format=REPORT_FORMAT, native=native, observations=rows, transitions=transitions,
                scope="adjacent observed plans only; no exact threshold or runtime measurement")


def read_json(path):
    def unique(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("duplicate JSON key")
        return values

    def constant(_):
        raise ValueError("non-finite JSON value")

    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique, parse_constant=constant)


def read_point(path):
    data = read_json(path)
    if (isinstance(data, dict) and data.get("format") == POINT_FORMAT
            and isinstance(data.get("plan"), str)):
        # Optional relative path to the saved native JSON, never an executable.
        data["plan"] = read_json(path.parent / data["plan"])
    return data


def read_points(paths):
    for index, path in enumerate(paths, 1):
        try:
            yield read_point(path)
        except OSError as exc:
            # OSError includes the local path; do not echo it in diagnostics.
            raise ValueError(f"input #{index}: cannot read saved point or plan ({exc.strerror or 'I/O error'})") from None
        except UnicodeError:
            raise ValueError(f"input #{index}: point or plan is not valid UTF-8") from None
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"input #{index}: {exc}") from None


def table(report):
    lines = ["budget_bytes\tincrement_bytes\trequested_mib\tplanned_bytes\tsamples"
             "\tchanges from previous observed budget"]
    changes = {row["to_budget_bytes"]: row for row in report["transitions"]}
    for i, row in enumerate(report["observations"]):
        change = changes.get(row["budget_bytes"])
        delta = ("; ".join(f'{item["field"]}: {item["before"]} -> {item["after"]}'
                           for item in change["changes"]) if change else ("none" if i else "baseline"))
        increment = row["budget_bytes"]-report["observations"][i-1]["budget_bytes"] if i else "-"
        requested = ",".join(map(str, row["requested_mib"]))
        lines.append(f'{row["budget_bytes"]}\t{increment}\t{requested}\t{row["planned_bytes"]}\t{row["samples"]}\t{delta}')
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", nargs="+", type=Path, help="capacity-point JSON files (can reference saved native plans)")
    parser.add_argument("--table", action="store_true", help="emit a compact TSV view instead of JSON")
    args = parser.parse_args(argv)
    try:
        report = scan(read_points(args.points))
    except (OSError, ValueError, UnicodeError) as exc:
        print(f"budget scan: {exc}", file=sys.stderr)
        return 1
    print(table(report) if args.table else json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
