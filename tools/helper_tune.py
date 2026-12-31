"""Propose Qwen4 prefill boundaries from a local session or {plan, recent} JSON.

python tools/helper_tune.py session.json
Keep the same devices, order and budget. Replace --prefill-helper, --split
and old --prefill-cut flags with one candidate's args. Check ae serve
--plan first, then compare a fresh session. This tool never starts an engine.
"""
import argparse
from heapq import nsmallest
from itertools import combinations
import json
import math
from pathlib import Path
import sys


QWEN = "qwen4-35b-a3b"
LAYERS = 40


def placement(plan):
    stages, head = plan["stages"], plan.get("prefill_helper")
    if (plan.get("model_id", QWEN) != QWEN or not head or len(stages) != 1
            or stages[0].get("begin", 0) != 0 or stages[0]["end"] != LAYERS):
        raise ValueError("Expected a Qwen4 prefill helper plan with one resident primary")
    if type(plan["prefill_window"]) is not int or not 128 <= plan["prefill_window"] <= 4096:
        raise ValueError("Invalid prefill window")
    cuts, gpus = [head["layers"]], [stages[0]["gpu"], head["gpu"]]
    for stage in head.get("following", []):
        if stage["begin"] != cuts[-1]:
            raise ValueError("Non-contiguous prefill helpers")
        cuts.append(stage["end"])
        gpus.append(stage["gpu"])
    if (len(cuts) > 3 or len(set(gpus)) != len(gpus) or cuts != sorted(set(cuts))
            or any(type(c) is not int or not 2 <= c < LAYERS for c in cuts)):
        raise ValueError("Invalid GPU order or helper boundaries")
    return cuts, gpus


def latest(plan, recent):
    """Take one completed cold read, newest first. Cached follow-ups stay local."""
    count = 1 + len(plan["prefill_helper"].get("following", []))
    for r in recent:
        if (r.get("reason") not in (None, "stop", "tool_calls", "length")
                or r.get("cached_tokens") != 0 or r.get("shared_prefix_tokens") or r.get("image_count")
                or r.get("decoding_on_arrival")):
            continue
        helpers = r.get("helper_stages_ms") or ([r.get("prefix_stage_ms")] if count == 1 else [])
        times = [*helpers, r.get("suffix_stage_ms"), r.get("prompt_ms"), r.get("handoff_ms")]
        tokens, size = r.get("input_tokens"), r.get("handoff_bytes")
        if (len(helpers) != count or type(tokens) is not int or tokens < 4*plan["prefill_window"]
                or type(size) is not int or size <= 0
                or not all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in times)):
            continue
        window = plan["prefill_window"]
        rows = r.get("relay_tokens", tokens)
        step = r.get("prefill_step", window)
        elapsed = r.get("relay_ms", r["prompt_ms"])
        if (type(rows) is not int or rows not in (tokens, tokens // window * window)
                or type(step) is not int or step < 1 or window % step
                or not isinstance(elapsed, (int, float)) or not 0 < elapsed < math.inf):
            continue
        return dict(request_id=r.get("id"), input_tokens=tokens, helper_stages_ms=helpers,
                    relay_tokens=rows, prefill_step=step, relay_ms=elapsed,
                    suffix_stage_ms=r["suffix_stage_ms"], prompt_ms=r["prompt_ms"],
                    handoff_ms=r["handoff_ms"], handoff_bytes=size)


def work(cuts, tail, prefix):
    # The engine prices attention and mixed layers. Charge forwarding and
    # the primary's shifted draft history exactly once per stage.
    return [prefix[b]-prefix[a] + (tail if b == LAYERS else .5 if a else 0)
            for a, b in zip((0, *cuts), (*cuts, LAYERS))]


def state_bytes(end, tokens, indexed):
    # Context::copy_prefix in qwen_workspace.hpp. One handoff returns PLE,
    # recurrent state and the completed KV/index rows up to the last cut.
    qsa = end//4
    recurrent = (end-qsa)*(3*8192 + 32*128*128)
    index = (tokens//4+3)*128 if indexed else 0
    return 4*(9*8192 + recurrent + qsa*(tokens*2*512 + index))


def pipeline_ms(times, tokens, window, step=None):
    """Only full tiles split. A partial window travels in one piece."""
    step = step or window
    remainder = tokens % window
    full = (tokens-remainder) // step
    elapsed = peak = partial = 0.
    for t in times:
        elapsed += t
        peak = max(peak, t)
        last_full = (elapsed + (full-1)*peak)*step/tokens
        partial = max(partial, last_full) + t*remainder/tokens
    return partial


def propose(plan, sample):
    original, gpus = placement(plan)
    window, tokens, step = plan["prefill_window"], sample["relay_tokens"], sample["prefill_step"]
    head = plan["prefill_helper"]
    limits = head.get("cut_limits", [LAYERS] * len(original))
    prefix = head.get("work_prefix", [i + .25*(i//4) for i in range(LAYERS+1)])
    if (len(limits) != len(original) or any(a > b for a, b in zip(original, limits))
            or len(prefix) != LAYERS+1 or not all(a < b for a, b in zip(prefix, prefix[1:]))):
        raise ValueError("Inconsistent helper plan costs or arithmetic limits")
    tail = 2 if plan["mtp_max"] and plan["sgemm"] and window >= 512 else .5
    indexed = plan.get("context_per_lane", tokens) > 2048
    measured = [*sample["helper_stages_ms"], sample["suffix_stage_ms"]]
    rates = [t/u for t, u in zip(measured, work(original, tail, prefix))]
    initial_bytes = state_bytes(original[-1], tokens, indexed)
    baseline = pipeline_ms(measured, tokens, window, step) + sample["handoff_ms"]
    # Tail rows evaluated entirely on the primary cannot benefit from a cut.
    residual = sample["relay_ms"] - baseline

    def estimate(cuts):
        times = [u*r for u, r in zip(work(cuts, tail, prefix), rates)]
        pipeline = pipeline_ms(times, tokens, window, step)
        ratio = state_bytes(cuts[-1], tokens, indexed)/initial_bytes
        handoff = sample["handoff_ms"]*ratio
        return pipeline + handoff, cuts, times, pipeline - max(times), handoff, ratio

    results = []
    choices = (cuts for cuts in combinations(range(2, LAYERS), len(original))
               if all(c <= limit for c, limit in zip(cuts, limits)))
    for total, cuts, times, fill, transfer, ratio in nsmallest(2, map(estimate, choices)):
        # Keep the observed fixed overhead. A predicted saving smaller than
        # the original model mismatch does not warrant a fresh experiment.
        saving = baseline - total
        if list(cuts) == original or saving <= abs(residual):
            continue
        args = ["--prefill-helper"]
        for cut in cuts:
            args.extend(["--prefill-cut", str(cut)])
        results.append(dict(cuts=list(cuts), args=args, estimated_prompt_ms=round(sample["prompt_ms"]-saving, 2),
                            estimated_saving_ms=round(saving, 2), stage_ms=[round(t, 2) for t in times],
                            fill_drain_ms=round(fill, 2), handoff_ms=round(transfer, 2),
                            handoff_bytes=round(sample["handoff_bytes"]*ratio)))
    return dict(**sample, original=original, gpu_order=gpus, window=window,
                model_error_ms=round(abs(residual), 2), candidates=results)


def analyze(report, check=None):
    summary = report.get("summary", {})
    if (report.get("metrics", {}).get("failures") or report.get("failures") or summary.get("truncated")
            or summary.get("passed") != summary.get("planned")):
        raise ValueError("Use a completed session without grading failures")
    if "recent" in report:
        plan = (report.get("service") or {}).get("plan") or report["plan"]
        rows = report["recent"]
    else:
        plan = report["plan"]
        rows = [r.get("engine", r) for r in reversed(report["requests"].values()) if r.get("ok", True)]
    placement(plan)
    sample = latest(plan, rows)
    if not sample:
        raise ValueError("No cold handoff with timings for every helper and the primary")
    result = propose(plan, sample)
    if check is not None:
        check = check.get("plan", check)
        cuts, gpus = placement(check)
        fixed = ("model_id", "parallel", "context_per_lane", "kv_pool_tokens", "prefill_window",
                 "matmul", "sgemm", "mtp_max", "adaptive_mtp", "lookup_max", "batch_decode", "batch_verify",
                 "prefill_slice", "codec_policy", "prefix_cache", "share_prefix")
        if gpus != result["gpu_order"] or any(check.get(k) != plan.get(k) for k in fixed):
            raise ValueError("Saved plan changed the device order or inference settings")
        match = next((c for c in result["candidates"] if c["cuts"] == cuts), None)
        if not match:
            raise ValueError("Saved plan did not select one of the proposed boundaries")
        match["matched_plan"] = {k: check[k] for k in ("vram_bytes", "peak_pinned_bytes") if k in check}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report", help="saved session or {plan, recent} JSON, or - for stdin")
    p.add_argument("--plan", type=Path, help="compare a saved native plan or candidate session without launching ae")
    args = p.parse_args()
    try:
        data = sys.stdin.buffer.read() if args.report == "-" else Path(args.report).read_bytes()
        result = analyze(json.loads(data), json.loads(args.plan.read_bytes()) if args.plan else None)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        print(json.dumps(dict(status="REFUSED", reason=str(error))))
        return 2
    print(json.dumps(dict(status="PROPOSE_ONLY" if result["candidates"] else "KEEP", **result), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
