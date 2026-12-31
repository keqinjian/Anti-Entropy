"""One independent HTTP deployment per matrix policy. No request cache or drafts by default."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from statistics import mean
from threading import Barrier

from bunny import weights_id
from bunny_phase import (advice, budget, candidates, check_ledger, layout_applied, probe_tokens,
                         residency_candidates, same_answer, score, trial_options, workload, workload_options)
from local_service import check_benchmark_host, launch, report_devices, serve_command
from throughput_service import sample


def compare(base, trial):
    same = same_answer(base, trial)
    if not layout_applied(trial["policy"], trial["plan"]):
        return dict(same_outputs=same, status="not_applied")
    delta = base["rows"][0]["wall_ms"] - trial["rows"][0]["wall_ms"]
    startup = trial["load_ms"] - base["load_ms"]
    warm = None
    if len(base["rows"]) > 1:
        warm = mean(a["wall_ms"] - b["wall_ms"] for a, b in zip(base["rows"][1:], trial["rows"][1:]))
    return dict(same_outputs=same, extra_load_ms=startup, first_saved_ms=delta,
                first_with_load_saved_ms=delta-startup, warm_saved_ms=warm)


def shortlist(args, base):
    """Query the same native planner used by the subsequent HTTP process."""
    before = time.monotonic()

    def resolve(name):
        check_benchmark_host()
        args.options = trial_options(args.common, name)
        remaining = args.deadline - time.monotonic() if args.deadline else None
        if remaining is not None and remaining <= 0:
            raise TimeoutError("phase trial budget exhausted")
        check = subprocess.run([*serve_command(args), "--plan"], capture_output=True, check=True,
                               text=True, encoding="utf8", timeout=remaining)
        return json.loads(check.stderr.strip().splitlines()[-1])

    previews = {}
    if base["policy"] == "mapped":
        # The decode goal can otherwise silently change the native window.
        if "--window" not in args.common:
            args.common = [*args.common, "--window", str(base["plan"]["prefill_window"])]
        previews, skipped = residency_candidates(base["plan"], resolve)
        selected = list(previews)
    else:
        selected, skipped = [], {}
        for name in candidates(base["plan"], base["devices"]):
            plan = resolve(name)
            if layout_applied(name, plan):
                selected.append(name)
            else:
                skipped[name] = plan["codec_decision"]
    elapsed = 1000 * (time.monotonic() - before)
    base["calibration_ms"] += elapsed
    return dict(selected=selected, skipped=skipped, planner_ms=elapsed), previews


def trial(args, policy, text, holdout=(), preview=None):
    started = time.monotonic()
    evaluation_seconds = 0.
    args.options = trial_options(args.common, policy)
    if args.deadline is not None and started >= args.deadline:
        raise TimeoutError("phase trial budget exhausted")
    with launch(args, env=os.environ.copy(), deadline=args.deadline) as model:
        if preview is not None and model.plan != preview:
            raise ValueError("resolved layout changed since preflight: " + policy)
        if policy == "mapped" and getattr(args, "reference", None) == policy and not layout_applied(policy, model.plan):
            raise ValueError("mapped reference unavailable: " + model.plan["codec_decision"])
        result = dict(policy=policy, plan=model.plan, load_ms=1000*model.startup, rows=[])
        for i, prompt in enumerate([text] * args.rounds + list(holdout)):
            if i == args.rounds:
                evaluation_start = time.monotonic()
            tokens = args.holdout_tokens if i >= args.rounds else args.tokens
            req = sample(model, 0, Barrier(1), tokens, False, prompt)
            stats = model.call("requests")["recent"][0]
            req["wall_ms"] = 1000*(req.pop("end") - req.pop("start"))
            req["metrics"] = stats
            check_ledger(req)
            if i >= args.rounds:
                result.setdefault("holdout", []).append(req)
                evaluation_seconds = time.monotonic() - evaluation_start
            else:
                result["rows"].append(req)
            print(policy, req["input_tokens"], req["output_tokens"], req["output_sha256"][:12],
                  *(round(stats[k], 2) for k in ("prefill_tps", "decode_tps")), round(req["wall_ms"]), flush=True)
    result["devices"] = report_devices(args.ae, result["plan"])
    result["calibration_ms"] = 1000 * (time.monotonic() - started - evaluation_seconds)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for key in ("ae", "weights", "out", "prompt"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--holdout", type=Path, action="append", default=[],
                   help="Unseen prompt after calibration. Repeat for an ordered sequence")
    p.add_argument("--holdout-tokens", type=int, help="Generation limit per unseen prompt, default max(probe, estimate)")
    p.add_argument("--seconds", type=int, help="Total time budget, including a cleanup reserve")
    workload_options(p)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--tokens", type=int, help="Calibration limit, default 32 for short tasks or up to 96 for long tasks")
    p.add_argument("--policies", nargs="+", default=["baseline", "phase"],
                   help="Policies, policy@goal (e.g. mapped@prefill), or auto to screen native plans")
    p.add_argument("--reference", choices=("baseline", "mapped"), default="baseline",
                   help="With --policies auto, mapped compares up to two distinct same-window adaptive layouts")
    p.add_argument("common", nargs=argparse.REMAINDER, help="Extra arguments to ae serve, after --")
    a = p.parse_args()
    try:
        job = workload(a)
    except ValueError as e:
        p.error(str(e))
    expected = max(n for _, n in a.requests) if a.requests else a.expected_output
    a.tokens = probe_tokens(a.tokens, job["task"], expected, a.holdout_tokens)
    if any(x is not None and x < 1 for x in (a.horizon, a.tokens, a.seconds, a.launches, expected, a.holdout_tokens)):
        p.error("use positive time, token and launch counts")
    if any(new + output > a.context for new, output in a.requests or []):
        p.error("estimated workload outside context budget")
    a.deadline = time.monotonic() + a.seconds - min(10, a.seconds * .1) if a.seconds else None
    a.holdout_tokens = a.holdout_tokens or max(a.tokens, expected or 0)
    automatic = a.policies == ["auto"]
    if a.rounds < 1 or not automatic and (len(a.policies) < 2 or len(set(a.policies)) != len(a.policies)
                                          or a.reference not in a.policies or "auto" in a.policies):
        p.error("supply distinct policies including the reference and at least one request")
    rank = bool(a.holdout or expected or a.launches or a.horizon or job["task"] != "bounded")
    if rank and (a.rounds < 2 or a.tokens < 2):
        p.error("ranking needs cold and warm probes with at least two tokens")
    if rank:
        limits = budget(a.common, a.gpu, a.context)
    text = a.prompt.read_bytes().decode("utf-8-sig")
    holdout = [path.read_bytes().decode("utf-8-sig") for path in a.holdout]
    if any(not prompt.strip() or text.strip() == prompt.strip() for prompt in holdout):
        p.error("holdout must be a distinct non-empty prompt")
    check_benchmark_host()
    smi = shutil.which("nvidia-smi")
    driver = subprocess.check_output([smi, "--query-gpu=driver_version", "--format=csv,noheader",
                                      "--id=0"], text=True, timeout=10).strip() if smi else None
    result = dict(schema="ae.phase_trial/4", binary=hashlib.sha256(a.ae.read_bytes()).hexdigest(),
                  common=a.common, reference=a.reference, trials={}, weights=weights_id(a.weights), driver=driver,
                  gpu=a.gpu, context=a.context, tokens=a.tokens, layout_revision=1, seconds=a.seconds,
                  workload=job, holdout_tokens=a.holdout_tokens if a.holdout else None)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    unseen, previews = {}, {}
    pending = [a.reference] if automatic else a.policies.copy()
    while pending:
        policy = pending.pop(0)
        run = trial(a, policy, text, holdout, previews.get(policy))
        if holdout:
            unseen[policy] = {"rows": run.pop("holdout")}
        result["trials"][policy] = run
        if automatic and policy == a.reference:
            screen, previews = shortlist(a, run)
            result["screen"] = screen
            pending.extend(screen["selected"])
            print("native plans", screen, flush=True)
        a.out.write_text(json.dumps(result, indent=2), encoding="utf8")
    base = result["trials"][a.reference]
    result["compare"] = {k: compare(base, v) for k, v in result["trials"].items() if k != a.reference}
    a.out.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result["compare"])
    if rank:
        decision = advice(result["trials"], limits, reference_policy=a.reference, **job)
        result["advice"] = decision
        if unseen:
            result["holdout"] = unseen
        a.out.write_text(json.dumps(result, indent=2), encoding="utf8")
        if unseen:
            result["score"] = score(unseen, decision, calibration=result["trials"])
            a.out.write_text(json.dumps(result, indent=2), encoding="utf8")
        print("shadow only", decision, result.get("score"))
    if not all(v["same_outputs"] for v in result["compare"].values()) or result.get("score", {}).get("output_mismatch"):
        raise SystemExit("different outputs; inspect both contracts before interpreting latency")


if __name__ == "__main__":
    main()
