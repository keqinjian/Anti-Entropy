"""Recommend an owner-allowed Qwen4 Boost schedule from paired local evidence."""
import argparse
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys

if __package__:
    from . import bunny, bunny_validation, quality_gate, session_bench
else:
    import bunny
    import bunny_validation
    import quality_gate
    import session_bench


PROTECTED = 16
DEFAULT = f"{PROTECTED}+default"


def options(name):
    """Build numerical options from a closed vocabulary, never from a recorded command."""
    prefix, _, attention = name.partition("+")
    if prefix not in map(str, range(PROTECTED + 1)) or attention not in ("fast", "default"):
        raise ValueError("expected a Boost prefix in 0..16 followed by +default or +fast")
    return ["--boost-prefix", prefix] + (["--boost-attention", "fast"] if attention == "fast" else [])


def binding(report):
    plan = report["plan"]
    if (plan["model_id"] != "qwen4-35b-a3b" or plan["parallel"] != 1
            or plan["matmul"] != "guarded" or report["matmul"] != "guarded"
            or not plan["effective_vram_bytes"] or not plan["context_per_lane"] or not plan["kv_format"]):
        raise ValueError("expected a single-lane guarded Boost deployment")
    devices = report.get("devices")
    if not devices or any(not all(d.get(k) for k in ("pci", "name", "sm", "vram_bytes")) for d in devices):
        raise ValueError("missing device evidence")
    if plan["boost_attention"] == "fast" and any(d["sm"] < 80 for d in devices):
        raise ValueError("fast attention needs SM80 or newer")
    if not report["ae"]["sha256"] or not report["weights"] or any(not w["sampled_sha256"] for w in report["weights"]):
        raise ValueError("missing engine or weight identity")
    # Profiles may have room for a different number of prepacked projection panels.
    # Keep the owner grants, resolved KV layout, layer cuts and other knobs fixed.
    fixed = {k: v for k, v in plan.items()
             if k not in ("boost_prefix", "boost_attention", "projection_cache_bytes", "vram_bytes")}
    fixed["stages"] = [{k: v for k, v in stage.items() if k != "bytes"} for stage in plan["stages"]]
    if not fixed["stages"] or {s["gpu"] for s in fixed["stages"]} != {d["gpu"] for d in devices}:
        raise ValueError("device and stage mismatch")
    # The collectors can forward flags in different orders. Keep repeated values ordered.
    common = {}
    for arg in report["options"]:
        if arg == "--":
            continue
        if arg.startswith("--"):
            key = arg
            common.setdefault(key, []).append([])
        elif common:
            common[key][-1].append(arg)
        else:
            raise ValueError("unexpected positional option")
    if (common.get("--matmul") != [["boost"]]
            or common.pop("--boost-prefix", [[str(PROTECTED)]]) != [[str(plan["boost_prefix"])]]
            or common.pop("--boost-attention", [["default"]]) != [[plan["boost_attention"]]]):
        raise ValueError("applied precision differs from the owner request")
    return bunny.digest([report["ae"], report["weights"], report["gpu"], devices, common, fixed])


def edit_risk(session, report):
    # Archived long-edit runs lack weight and device fingerprints. They can
    # veto a schedule on the same plan but can never establish coverage.
    rows = report["records"]
    if (report["format"] != "ae.long-edit.v1" or report["plan"] != session["plan"]
            or report["model"] != session["plan"]["model_id"] or not report["source_sha256"]
            or [r["name"] for r in rows] != ["cold", "follow", "edit"]):
        raise ValueError("expected three history turns on the same execution plan")
    task = [report["source_sha256"], report["target"], report["back"], report["output"],
            rows[0]["input_sha256"], rows[2]["input_sha256"]]
    return dict(task=bunny.digest(task), same_binary=report.get("binary_sha256") == session["ae"]["sha256"],
                failed=[r["name"] for r in rows if not r["ok"] or r["finish"] != "stop"])


def schedule(plan):
    return f"{plan['boost_prefix']}+{plan['boost_attention']}"


def evidence(session, quality, edit=None):
    if session["format"] != "ae.session.v1" or quality["format"] != "ae.quality.v1":
        raise ValueError("expected session_bench and quality_gate reports")
    plan = session["plan"]
    scope = binding(session)
    if plan != quality["plan"] or scope != binding(quality):
        raise ValueError("session and quality deployments differ")
    rows, checks = session["requests"], quality["requests"]
    # The runner stops at the first wrong answer. Preserve the failing
    # turn and verdict even when subsequent requests were never issued.
    for step in session_bench.STEPS:
        if step not in rows:
            raise ValueError(f"missing turn: {step}")
        turn = rows[step]
        if not turn["ok"]:
            raise ValueError(f"failed turn: {step} ({turn.get('mismatch') or turn.get('finish') or 'error'})")
    if (not session["scenario_sha256"] or not quality["scenario_sha256"]
            or not rows["inspect"]["input_sha256"] or list(rows) != list(session_bench.STEPS)):
        raise ValueError("incomplete scenario")
    score = session_bench.score(session["scenario_sha256"], rows, session["summary"])
    timing = ("total_ms", "ttft_ms", "text_ms", "follow_ms", "fresh_prefill_tps", "prefill_tps", "decode_tps")
    if (score["failures"] or session["summary"]["passed"] != len(session_bench.STEPS)
            or any(not isfinite(score["stats"][k]) or score["stats"][k] <= 0 for k in timing)):
        raise ValueError("incomplete tool session")
    summary = quality["summary"]
    if (not summary["balanced"] or not summary["drained"] or summary["path_misses"]
            or len(checks) < 4 or summary["total"] != len(checks)
            or not summary["passed"] or summary["passed"] != sum(row["ok"] for row in checks.values())
            or any(row.get("error") or not row["input_sha256"] or not row["output_sha256"] or not row["new_tokens"]
                   or row["finish"] not in ("stop", "tool_calls", "length")
                   or row["ok"] != (row["verdict"] == "pass") for row in checks.values())):
        raise ValueError("incomplete holdout")
    # Only the first prompt is fixed. Later turns include the model's actual answers.
    risk = edit_risk(session, edit) if edit is not None else {}
    match = bunny.digest([scope, session["scenario_sha256"], rows["inspect"]["input_sha256"],
                          quality["scenario_sha256"], quality["effort"], quality["max_tokens"], list(checks),
                          risk.get("task")])
    return dict(match=match, score=score, quality=quality, cold=rows["inspect"], risk=risk)


def changed_paths(left, right, plan):
    # Guarded moves both transitions to max(1, prefix). Count the same
    # eligible tokens on each side, including the keys-only final layer.
    layers = max(stage["end"] for stage in plan["stages"])
    prefix = plan["boost_prefix"]
    paths = set()
    for field, path in (("prefill_dense_rows", "f16"), ("prefill_expert_rows", "i8x2")):
        a, b = left["engine"][field], right["engine"][field]
        skipped = left["new_tokens"] * layers - sum(a.values())
        if sum(a.values()) != sum(b.values()) or not 0 <= skipped <= left["new_tokens"]:
            raise ValueError("inconsistent prefill accounting")
        if b[path] > a[path]:
            if (b[path]+skipped)*(layers-PROTECTED) != (a[path]+skipped)*(layers-max(1, prefix)):
                raise ValueError("measured rows disagree with the protected prefix")
            paths.add(path)
        if path == "i8x2" and b["fp32"] < a["fp32"]:
            paths.add("first_expert")
    return paths


def compare(base, trial, max_lost):
    if base["match"] != trial["match"]:
        raise ValueError("device, deployment or task mismatch")
    left, right = base["score"], trial["score"]
    a, b = left["session"]["steps"], right["session"]["steps"]
    if any(a[k]["new_tokens"] != b[k]["new_tokens"] for k in a):
        raise ValueError("fresh input work changed")
    verdict = quality_gate.compare(trial["quality"], base["quality"])
    if verdict["input_changed"]:
        raise ValueError("holdout input changed")
    old, new = base["quality"]["requests"], trial["quality"]["requests"]
    plan = trial["quality"]["plan"]
    cold = changed_paths(base["cold"], trial["cold"], plan)
    exercised = {k: paths for k in old if (paths := changed_paths(old[k], new[k], plan))}
    retained = [k for k in exercised if old[k]["ok"] and new[k]["ok"]]
    # Adjust each turn for changed output length. Require the observed wall
    # clock and this estimate to improve together, not just shorter answers.
    adjusted = right["stats"]["total_ms"] + sum(
        (a[k]["output_tokens"] - b[k]["output_tokens"]) * b[k]["decode_ms"] / (b[k]["output_tokens"] - 1)
        for k in a)
    if not isfinite(adjusted) or adjusted <= 0:
        raise ValueError("invalid length correction")
    pair = bunny.compare(left, right, "balanced")
    ratios = pair["ratios"]
    ratios["equal_output_estimate"] = left["stats"]["total_ms"] / adjusted
    score = min(pair["score"], ratios["complete"], ratios["equal_output_estimate"])
    reasons = []
    if not cold.intersection(("f16", "i8x2")) or ("first_expert" in cold) != (plan["boost_prefix"] == 0):
        reasons.append("session_path_unconfirmed")
    if not any(cold <= paths for paths in exercised.values()):
        reasons.append("holdout_path_unconfirmed")
    elif not any(cold <= exercised[k] for k in retained):
        reasons.append("no_retained_pass_on_changed_path")
    if len(verdict["lost"]) > max_lost:
        reasons.append("loss_budget")
    if verdict["new_truncations"]:
        reasons.append("new_truncation")
    if trial["quality"]["summary"]["repeating"]:
        reasons.append("repetition")
    if trial["risk"].get("failed"):
        reasons.append("history_failure")
    if pair["regression"]:
        reasons.append("regression")
    if score < bunny_validation.THRESHOLD:
        reasons.append("insufficient_speedup")
    return dict(score=score, ratios=ratios, reasons=reasons, same_transcript=pair["matched"],
                passed=trial["quality"]["summary"]["passed"], edit_veto_only=trial["risk"],
                changed_paths=sorted(cold), exercised=list(exercised), retained=retained,
                lost=verdict["lost"], gained=verdict["gained"], new_truncations=verdict["new_truncations"])


def select(pairs, allowed=(), max_lost=0):
    """One default control and at most one trial per schedule. No profile writes."""
    if max_lost < 0:
        raise ValueError("negative task loss budget")
    menu = {name: options(name) for name in allowed}
    result = dict(status="keep", selected=DEFAULT, options=[], max_lost=max_lost, trials={})
    base, best = None, 1.
    seen = set()
    for i, reports in enumerate(pairs):
        key = f"pair_{i}"
        duplicate = None
        try:
            name = schedule(reports[0]["plan"])
            # Register before validating evidence, even for unapproved or
            # failed runs. A second report cannot erase the first verdict.
            if name in seen:
                duplicate = f"duplicate schedule: {name}"
                result.update(status="keep", selected=DEFAULT, options=[])
                result.setdefault("error", duplicate)
            else:
                seen.add(name)
                if name in menu:
                    key = name
            row = evidence(*reports)
            if duplicate and name == DEFAULT:
                result["trials"][key] = dict(reasons=[duplicate])
                continue
            if i == 0:
                if name != DEFAULT:
                    raise ValueError("first pair must use default Boost")
                base, quality = row, row["quality"]
                result.update(context=row["match"], baseline=row["score"]["stats"], edit_veto_only=row["risk"],
                              holdout=dict(suite=quality["suite"], effort=quality["effort"],
                                           passed=quality["summary"]["passed"], total=quality["summary"]["total"]))
                continue
            if name not in menu:
                reasons = ([duplicate] if duplicate else []) + ["not_authorized"]
                result["trials"][key if duplicate else name] = dict(reasons=reasons)
                continue
            trial = compare(base, row, max_lost)
            trial["stats"] = row["score"]["stats"]
            if duplicate:
                trial["reasons"].insert(0, duplicate)
            result["trials"][key] = trial
            if not result.get("error") and not trial["reasons"] and trial["score"] > best:
                best = trial["score"]
                result.update(status="suggest", selected=name, options=menu[name])
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            reasons = ([duplicate] if duplicate else []) + [f"invalid evidence: {exc}"]
            result["trials"][key] = dict(reasons=reasons)
            if not i:
                break
    return result


def collect(args, menu):
    """Run each owner-approved schedule serially in a new report directory."""
    if not (args.ae and args.weights and menu) or DEFAULT in menu:
        raise ValueError("--run needs --ae, --weights and at least one non-default --allow")
    fixed = args.resources[1:] if args.resources[:1] == ["--"] else args.resources
    if any(k in fixed for k in ("--matmul", "--boost-prefix", "--boost-attention", "--bunny-trial", "--bunny-state")):
        raise ValueError("the runner owns Boost settings, pass only shared server options after --")
    args.run.mkdir(parents=True)
    common = ["--ae", args.ae, "--weights", args.weights, "--gpu", args.gpu or "0", "--context", args.context or "262144"]
    corpus = "execution" if (Path(__file__).parents[1] / "src/execution/lanes.hpp").is_file() else "clients"
    jobs = {"session": [session_bench.__file__, "--corpus", corpus, "--case", "143"],
            "quality": [__file__, "quality", "--suite", "legacy", "--effort", "low", "--max-tokens", "1536"]}
    env = bunny.engine_environment(inherit_operators=False)
    for name, flags in {DEFAULT: [], **menu}.items():
        reports = []
        for task, job in jobs.items():
            path = args.run / f"{name}.{task}.json"
            print(f"Boost {name} / {task} -> {path}", file=sys.stderr, flush=True)
            cmd = [sys.executable, *job, *common, "--out", path, "--", "--matmul", "boost", *fixed, *flags]
            run = subprocess.run(cmd, env=env, stdout=subprocess.DEVNULL)
            # Completed reports with failed tasks exit 2 and go through the same
            # rejection logic as historical pairs. Stop on launch or engine errors.
            if run.returncode != 2 or not path.is_file():
                run.check_returncode()
            reports.append(json.loads(path.read_bytes()))
        yield reports


def main(argv):
    if argv[:1] == ["quality"]:
        return quality_gate.main(argv[1:], recipe="bunny-precision-v1")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pair", nargs="+", metavar="REPORT", action="append", type=Path,
                      help="SESSION QUALITY [EDIT], default Boost first, then one pair per candidate")
    mode.add_argument("--run", type=Path, metavar="NEW_DIR", help="measure and compare local Boost schedules")
    parser.add_argument("--ae")
    parser.add_argument("--weights")
    parser.add_argument("--gpu")
    parser.add_argument("--context")
    parser.add_argument("--allow", action="append", default=[], help="e.g. 8+fast (repeat for other schedules)")
    parser.add_argument("--max-lost", type=int, default=0, help="maximum previously passed holdout tasks lost")
    parser.add_argument("resources", nargs=argparse.REMAINDER, help="shared engine options after --")
    args = parser.parse_args(argv)
    if args.pair and any(len(pair) not in (2, 3) for pair in args.pair):
        parser.error("expected --pair SESSION QUALITY [EDIT]")
    if args.pair and any((args.ae, args.weights, args.gpu, args.context, args.resources)):
        parser.error("server settings require --run; --pair evaluates the recorded deployment")
    try:
        pairs = (collect(args, {name: options(name) for name in args.allow}) if args.run else
                 ([json.loads(p.read_bytes()) for p in pair] for pair in args.pair))
        print(bunny.encode(select(pairs, args.allow, args.max_lost)))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main(sys.argv[1:])
