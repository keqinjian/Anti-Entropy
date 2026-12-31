"""Compare work per delivered token without assuming a particular draft model."""
from collections import Counter


def confidence_bins(rows):
    # Do not average request-level percentages. Only submitted candidates
    # have an observed outcome, especially near a pruning threshold.
    bins = {}
    for row in rows:
        for item in row.get("draft_confidence", ()):
            key = item["depth"], item["decile"]
            totals = bins.setdefault(key, Counter())
            totals.update({k: item[k] for k in ("issued", "verified", "accepted")})
    for (depth, decile), counts in sorted(bins.items()):
        n = counts["verified"]
        yield dict(depth=depth, decile=decile, **counts, hit_rate=counts["accepted"] / n if n else None)


def verification_work(requests, *, legacy_qwen=False):
    """Accept completed per-request ledgers. Parallel rows are charged to their owner."""
    rows = list(requests)
    required = ("output_tokens", "verified_batches", "proposed", "accepted")
    if not rows or not all(all(k in r for k in required) for r in rows):
        return None

    def total(key):
        return sum(r[key] for r in rows)

    steps = sum(max(0, r["output_tokens"] - 1) for r in rows)  # The first token comes from prefill.
    batches, proposed, accepted = map(total, required[1:])
    work = dict(batches=batches, proposed=proposed, accepted=accepted, rejected=proposed-accepted,
                decode_tokens=steps)
    # Flash also proposes at the output limit, where a single target step
    # suffices. Only old Qwen4 reports can reconstruct rows from proposals.
    if all("verified_rows" in r for r in rows):
        work["rows"] = total("verified_rows")
    elif legacy_qwen:
        work["rows"] = batches + proposed
    for key in ("drafted", "lookup_proposed", "lookup_accepted", "joint_proposed", "joint_accepted"):
        if all(key in r for r in rows):
            work[key] = total(key)
    # Shadow RT work overlaps the target. It consumes GPU time even when
    # every preview is abandoned before the next batch is verified.
    if previews := [r["flash_ahead"] for r in rows if r.get("flash_ahead")]:
        ahead = {k: sum(p[k] for p in previews) for k in
                 ("drafted", "attempts", "reused", "layers", "wasted_layers")}
        for key in ("chains", "pair_chains", "pair_attempts", "pair_reused", "promoted"):
            if all(key in p for p in previews):
                ahead[key] = sum(p[key] for p in previews)
        work["flash_ahead"] = ahead
        if "drafted" in work:
            work["all_drafted"] = work["drafted"] + ahead["drafted"]
    for key in ("rows", "drafted", "all_drafted"):
        if key in work:
            work[key + "_per_decode_token"] = work[key] / steps if steps else None
    if bands := list(confidence_bins(rows)):
        work["confidence"] = bands
    return work
