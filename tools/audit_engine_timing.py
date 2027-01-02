"""Audit saved compare_qwen, compare_engines and compare_strata reports; no engine startup or output text retention.

The report sources intentionally use different clocks. No speed ratios are
computed, and missing speculative counters are never assumed to be zero.
"""
import argparse
import json
import math
from pathlib import Path

AE_TAGS = {"strict", "boost", "strict-mtp", "boost-mtp"}
PIPE_TAGS = {"strata", "strata-mtp", "maya", "maya-mtp"}
STOP = {"stop", "eos", "eog"}
LIMIT = {"length", "limit"}
# compare_strata.decode_text filters these IDs from its converted Qwen4
# vocabulary. This is a trace diagnostic, not a general tokenizer rule.
FILTERED_IDS = {248044, 248046}
# The native Qwen4 profile fixes this vocabulary extent in
# src/model/qwen4_profile.hpp. Do not impose it on external engines.
QWEN4_VOCAB = 248320


def count(value):
    return type(value) is int and value >= 0


def number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def audit_row(row, tag, phase, prompt, limit, ids=None, *, no_speculation=False, no_lookup=False):
    issues = []
    raw = phase == "raw"
    pipe = tag in PIPE_TAGS or tag == "Strata"
    native = tag in AE_TAGS or tag == "Anti-Entropy"
    native_cli = native and phase in ("raw", "cold")
    result = dict(engine=tag, phase=phase, issues=issues)
    if not isinstance(row, dict) or "error" in row:
        return dict(result, status="failed", issues=["engine error or malformed result"])
    n = row.get("sampled_tokens")
    finish = row.get("finish")
    natural = isinstance(finish, str) and finish in STOP
    truncated = isinstance(finish, str) and finish in LIMIT
    # Do not echo unrecognized strings from malformed or private reports.
    result.update(finish=finish if natural or truncated else None,
                  sampled_tokens=n if count(n) else None)
    if not (natural or truncated):
        issues.append("unknown or incomplete finish")
    if not count(prompt) or not prompt or row.get("prompt_tokens") != prompt or not count(row.get("prompt_tokens")):
        issues.append("prompt count mismatch")
    cached = row.get("cached_tokens")
    if phase in ("first", "warm") or cached is not None:
        if not count(cached) or cached != 0:
            issues.append("unexpected or unverified prefix reuse")
    if not count(n) or not 0 < n <= limit:
        issues.append("invalid sampled count")
        steps = None
    else:
        steps = n - 1
        if truncated and n != limit:
            issues.append("truncation before sampling limit")
    result["post_first_samples"] = steps
    result["cached_tokens"] = cached if count(cached) else None

    # AE CLI and HTTP accounting includes a terminal sampled ID. For other
    # engines a stop reason alone does not establish how usage treats EOS.
    terminal = 1 if native and natural else None
    if truncated:
        terminal = 0
    if raw:
        if not isinstance(ids, list) or not ids or any(not count(i) for i in ids) or len(ids) != n:
            issues.append("raw sampled IDs disagree with count")
        else:
            if native and any(token >= QWEN4_VOCAB for token in ids):
                issues.append("AE raw token outside Qwen4 vocabulary")
            filtered = [i for i, token in enumerate(ids) if token in FILTERED_IDS]
            result["filtered_stop_ids"] = len(filtered)
            if filtered:
                if filtered != [len(ids) - 1] or not natural:
                    issues.append("filtered stop ID occurs outside terminal stop")
                else:
                    terminal = 1
            if native and natural and not filtered:
                # Raw Qwen4 comparison's own decoder uses these two control
                # IDs; AE emits the sampled terminal ID in its trace. A
                # different metadata/pack contract must not be scored.
                terminal = None
                issues.append("AE raw stop contradicts Qwen4 terminal IDs")
    result["counted_terminal_samples"] = terminal
    result["nonterminal_samples"] = n - terminal if terminal is not None and steps is not None else None
    # This is not client-visible token count: the first model sample may
    # contain whitespace, a hidden control token or only part of a character.
    nonterminal = result["nonterminal_samples"]
    result["post_first_nonterminal_samples"] = max(0, nonterminal - 1) if nonterminal is not None else None

    first_key = "ttft_ms" if native_cli or phase == "cold" and pipe else "first_ms"
    first_basis = ("model_sample_from_prompt_start" if native_cli else
                   "wire_T_from_GEN" if pipe else "client_visible_from_request")
    # Raw llama reports carry client timing outside metrics; no fabricated
    # first_ms if the caller did not preserve it.
    first = row.get(first_key)
    if first is not None and not number(first):
        issues.append("invalid first latency")
        first = None
    observed_prompt_ms = row.get("prompt_ms")
    if observed_prompt_ms is not None and (not number(observed_prompt_ms) or not observed_prompt_ms):
        issues.append("invalid prompt duration")
        observed_prompt_ms = None
    rate = row.get("decode_tps")
    if rate is not None and (not number(rate) or (steps is not None and steps > 0 and rate == 0)):
        issues.append("invalid decode rate")
        rate = None
    if steps == 0:
        if rate not in (None, 0):
            issues.append("decode rate for one sample")
        rate = None
    prefill_rate = row.get("prefill_tps")
    if prefill_rate is not None and (not number(prefill_rate) or not prefill_rate):
        issues.append("invalid prefill rate")
        prefill_rate = None
    model_first = row.get("model_first_ms")
    if model_first is not None and not number(model_first):
        issues.append("invalid model first latency")
        model_first = None
    # Report rates as stored; rounded rates do not establish exact duration.
    result["timing"] = dict(first_ms=first, first_basis=first_basis,
                            model_first_ms=model_first, reported_prefill_tps=prefill_rate,
                            prompt_ms=observed_prompt_ms, reported_decode_tps=rate,
                            decode_basis=("first_to_last_T" if pipe else
                                          "ae_engine_post_first_samples" if native else
                                          "llama_predicted_ms_reported_post_first_rate"))
    request_ms = row.get("request_ms")
    # throughput_service.sample rounds the HTTP first nonblank latency to
    # 0.1 ms, whereas compare_qwen measures the request interval unrounded.
    rounded_http = native and phase in ("first", "warm")
    tolerance = 0.050000001 if rounded_http else 0
    if request_ms is not None and (not number(request_ms) or
                                   first is not None and first - request_ms > tolerance and not native_cli):
        issues.append("invalid request duration")
    result["timing"]["prefill_basis"] = ("GEN_to_first_T" if pipe and phase == "cold"
                                                else "engine_prompt_duration")
    result["timing"]["request_ms"] = request_ms if number(request_ms) else None
    process_visible = row.get("process_to_visible_ms")
    if process_visible is not None:
        if not number(process_visible):
            issues.append("invalid process-to-visible latency")
        else:
            result["timing"]["process_to_visible_ms"] = process_visible
    unavailable = [k for k in ("first_ms", "reported_prefill_tps") if result["timing"][k] is None]
    if steps and rate is None:
        unavailable.append("reported_decode_tps")
    result["timing"]["unavailable"] = unavailable
    # The paired AE HTTP collector requires visible text. EOS-only/no-text
    # samples can exist in raw mode, but cannot be successful HTTP pairs.
    if rounded_http and (first is None or natural and n == 1):
        issues.append("missing or impossible AE HTTP first visible event")

    # GEN internal timings in DONE are not wire first-to-last timings.
    if pipe:
        done = row.get("done")
        try:
            parts = done.split()
            if parts[0] != "DONE" or len(parts) < 9:
                raise ValueError()
            sampled, submitted = int(parts[1]), int(parts[2])
            prefill, decode = float(parts[3]), float(parts[4])
            accepted, proposed, reused = map(int, parts[6:9])
            if (sampled != n or submitted != prompt or not number(prefill) or not prefill
                    or not number(decode) or parts[5] != finish or reused != 0
                    or accepted != row.get("accepted") or proposed != row.get("proposed")
                    or not 0 <= accepted <= proposed
                    or observed_prompt_ms is not None and observed_prompt_ms != prefill
                    or first is None):
                raise ValueError()
            result["timing"].update(gen_internal_prompt_ms=prefill, gen_internal_decode_ms=decode)
        except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
            issues.append("invalid or inconsistent GEN DONE")

    work = {}
    for k in ("proposed", "accepted", "lookup_proposed", "lookup_accepted",
              "lookup_batches", "verify_batches", "verified_batches", "verified_rows"):
        v = row.get(k)
        work[k] = v if count(v) else None
        if v is not None and not count(v):
            issues.append("invalid " + k)
    p, a, lp, la = (work[k] for k in ("proposed", "accepted", "lookup_proposed", "lookup_accepted"))
    if no_lookup and (lp or la or work["lookup_batches"]):
        issues.append("unexpected lookup in no-lookup Qwen comparison")
    if no_speculation and any(work.values()):
        issues.append("unexpected speculation in no-MTP variant")
    if p is not None and a is not None and a > p:
        issues.append("accepted exceeds proposed")
    if native:
        complete = all(x is not None for x in (p, a, lp, la))
        # Check every known inequality even if some of the ledger is absent.
        violates = any(x is not None and y is not None and x > y
                       for x, y in ((la, lp), (lp, p), (la, a)))
        if violates or complete and a - la > p - lp:
            issues.append("lookup counters are not a subset of total proposals")
        elif complete:
            work.update(nonlookup_proposed=p - lp, nonlookup_accepted=a - la)
    # CLI calls this verify_batches; /requests uses verified_batches.
    batch = work["verified_batches"]
    alias = work["verify_batches"]
    if batch is None:
        batch = alias
    elif alias is not None and alias != batch:
        issues.append("conflicting verification batch counters")
    vr = work["verified_rows"]
    lb = work["lookup_batches"]
    if native and lb is not None and batch is not None and lb > batch:
        issues.append("lookup batches exceed verification batches")
    if vr is not None and batch is not None and (vr < batch or bool(vr) != bool(batch)):
        issues.append("inconsistent verification rows/batches")
    # Proposals may be rejected or clipped. They cannot replace actual rows.
    try:
        observed = vr / steps if vr is not None and steps else None
    except OverflowError:
        observed = None
        issues.append("verification row rate exceeds numeric range")
    work["observed_rows_per_post_first_sample"] = observed
    result["work"] = work
    result["status"] = "invalid" if issues else "truncated" if truncated else "completed"
    return result


def audit(report):
    if not isinstance(report, dict):
        raise ValueError("invalid report object")
    fmt = report.get("format")
    if fmt in ("ae.compare.v1", "ae.compare.strata.v1"):
        return audit_cold(report)
    if fmt not in ("ae.compare.qwen.v1", "ae.compare.raw.v1"):
        raise ValueError("expected compare_qwen paired or raw report")
    prompt, limit = report.get("prompt_tokens"), report.get("max_tokens")
    runs = report.get("runs")
    if not count(prompt) or not prompt or not count(limit) or not limit or not isinstance(runs, dict) or not runs:
        raise ValueError("invalid prompt count, sampling limit or empty runs")
    raw = fmt == "ae.compare.raw.v1"
    output = []
    for tag, run in runs.items():
        if tag not in AE_TAGS | PIPE_TAGS | {"llama"}:
            raise ValueError("unknown compare_qwen engine")
        if not isinstance(run, dict) or "error" in run:
            output.append(dict(engine=tag, status="failed", issues=["engine error or malformed result"]))
            continue
        if raw:
            metrics = run.get("metrics")
            if tag == "llama" and isinstance(metrics, dict):
                timings = run.get("timings")
                metrics = dict(metrics, first_ms=run.get("request_to_visible_ms"),
                               request_ms=run.get("request_ms"))
                if isinstance(timings, dict):
                    metrics.update(prompt_ms=timings.get("prompt_ms"), cached_tokens=timings.get("cache_n"))
            output.append(audit_row(metrics, tag, "raw", prompt, limit, run.get("output_ids"),
                                    no_speculation=not tag.endswith("-mtp"), no_lookup=True))
        else:
            for phase in ("first", "warm"):
                output.append(audit_row(run.get(phase), tag, phase, prompt, limit,
                                        no_speculation=not tag.endswith("-mtp"), no_lookup=True))
    if report.get("status") == "failed" or "error" in report:
        output.append(dict(status="failed", issues=["source report failed"]))
    return dict(format="ae.audit_engine_timing.v1", source_format=fmt,
                comparison="diagnostic_only; no cross-clock speed ratios", rows=output)


def audit_cold(report):
    """Older first-request report formats record metrics in an ordered list."""
    runs = report.get("runs")
    sampling = report.get("sampling", {})
    if not isinstance(sampling, dict):
        raise ValueError("invalid cold sampling object")
    limit = sampling.get("max_tokens")
    if not isinstance(runs, list) or not count(limit) or not limit or not runs:
        raise ValueError("invalid cold report or sampling limit")
    prompt = next((r["metrics"].get("prompt_tokens") for r in runs
                   if isinstance(r, dict) and r.get("engine") == "Anti-Entropy"
                   and isinstance(r.get("metrics"), dict)), None)
    rows = []
    seen = set()
    expected = {"Anti-Entropy", "Strata" if report["format"] == "ae.compare.strata.v1" else "llama.cpp"}
    measured = set()
    for r in runs:
        tag = r.get("engine") if isinstance(r, dict) else None
        if tag not in ("Anti-Entropy", "llama.cpp", "Strata") or tag in seen:
            rows.append(dict(status="invalid", issues=["unknown or duplicate cold engine"]))
            continue
        seen.add(tag)
        if r.get("external"):
            # compare_engines may import a separate Strata report; it cannot
            # stand in for either engine of a local pair.
            allowed = tag == "Strata" and report["format"] == "ae.compare.v1"
            rows.append(dict(engine=tag, status="external" if allowed else "invalid",
                             issues=[] if allowed else ["unexpected external engine"]))
            continue
        measured.add(tag)
        if "error" in r or r.get("status") == "failed":
            rows.append(dict(engine=tag, status="failed", issues=["engine error"]))
            continue
        metrics = r.get("metrics")
        if isinstance(metrics, dict):
            metrics = dict(metrics, process_to_visible_ms=r.get("process_to_visible_ms"))
            if tag == "llama.cpp":
                timings = r.get("timings")
                metrics.update(first_ms=r.get("request_to_visible_ms"), request_ms=r.get("request_ms"))
                if isinstance(timings, dict):
                    metrics.update(prompt_ms=timings.get("prompt_ms"), cached_tokens=timings.get("cache_n"))
        rows.append(audit_row(metrics, tag, "cold", prompt, limit,
                              no_speculation=sampling.get("draft") is False))
    if report.get("status") == "failed" or "error" in report:
        rows.append(dict(status="failed", issues=["source report failed"]))
    if not expected <= measured:
        rows.append(dict(status="failed", issues=["incomplete cold engine pair"]))
    return dict(format="ae.audit_engine_timing.v1", source_format=report["format"],
                comparison="diagnostic_only; no cross-clock speed ratios", rows=rows)


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", nargs="+", type=Path)
    args = p.parse_args()
    reports = []
    for path in args.reports:
        try:
            reports.append(audit(json.loads(path.read_bytes(), object_pairs_hook=unique_fields)))
        except (OSError, ValueError, TypeError, AttributeError, OverflowError):
            reports.append(dict(error="invalid report", rows=[]))
    print(json.dumps(reports, indent=2, allow_nan=False))
    return 2 if any(r.get("error") or any(x["status"] in ("invalid", "failed") for x in r["rows"])
                    for r in reports) else 0


if __name__ == "__main__":
    raise SystemExit(main())
