"""Forecast equal-output decode cost from a paired pilot. Diagnostics only.

Use the target's *auto* timing and width mix. Only the pilot sees both
policies. Durations are per-request milliseconds, never fleet wall time.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

if __package__:
    from . import bunny_recipe as recipe
    from .bunny_cost import matched
    from .bunny_service import issues
else:
    import bunny_recipe as recipe
    from bunny_cost import matched
    from bunny_service import issues


class Sample:
    def __init__(self, turns):
        self.steps = sum(t["output_tokens"] - 1 for t in turns)
        self.ms = sum(t["decode_ms"] for t in turns)
        self.verified = sum(t["verified_batches"] for t in turns)
        self.count, self.elapsed = Counter(), Counter()
        self.hits = self.skipped = 0
        for t in turns:
            for b in t.get("draft_cost", ()):
                self.count[b["depth"]] += b["batches"]
                self.elapsed[b["depth"]] += b["elapsed_ms"]
                self.hits += b["accepted"]
                self.skipped += b["skipped"]
        # The draft loop includes fully trimmed guesses and excludes lookup.
        self.n = sum(self.count.values())

    def price(self, counts):
        # Charge unseen widths at the mean. Their timing belongs to the residual.
        return sum(n * (self.elapsed[d]/self.count[d] if self.count[d] else self.mean)
                   for d, n in counts.items())

    @property
    def mean(self):
        return sum(self.elapsed.values())/self.n

    def tail(self, depth):
        return sum(n for d, n in self.count.items() if d >= depth)/self.n


def _decompose(a, b):
    # Exact identity even when widths and per-width latencies both change.
    rounds = (b.n - a.n) * a.mean
    mix = a.price(b.count) - b.n * a.mean
    # DraftCost is keyed by *issued* width, not verifier width. A bucket
    # containing only skipped extensions provides no per-batch timing.
    # The mean-price fallback remains an estimate, not a measured cost for
    # the newly encountered widths; disclose how much of the mix uses it.
    uncovered = sorted(d for d, n in b.count.items() if n and not a.count[d])
    uncovered_batches = sum(b.count[d] for d in uncovered)
    return dict(steps=a.steps, skipped=b.skipped, draft_batches=a.n, candidate_batches=b.n,
                uncovered_draft_depths=uncovered, uncovered_draft_batches=uncovered_batches,
                uncovered_draft_batch_share=uncovered_batches/b.n,
                verified_batches=a.verified, candidate_verified_batches=b.verified,
                decode_ms=a.ms, candidate_ms=b.ms, gain=a.ms/b.ms - 1,
                round_ms=rounds, mix_ms=mix, residual_ms=b.ms - a.ms - rounds - mix)


def _pair(auto, cost):
    if not auto or not cost or len(auto) != len(cost):
        return None
    if any(not x.get("answer") or x["answer"] != y.get("answer") or x["output_tokens"] != y["output_tokens"]
           for x, y in zip(auto, cost)):
        return None
    a, b = Sample(auto), Sample(cost)
    if a.n and b.n and not a.skipped and min(a.ms, b.ms, a.steps) > 0:
        return a, b


def audit(auto_turns, cost_turns):
    pair = _pair(auto_turns, cost_turns)
    return _decompose(*pair) if pair else None


def inactive_cost(auto, cost):
    """A pure cost-control trial must actually veto a draft to change its work."""
    a, b = auto.get("plan", {}), cost.get("plan", {})
    if not b.get("mtp_cost") or a.get("mtp_cost") or not a.get("adaptive_mtp"):
        return False
    if recipe.equivalence(dict(a, mtp_cost=False)) != recipe.equivalence(dict(b, mtp_cost=False)):
        return False
    left, right = auto.get("turns", ()), cost.get("turns", ())
    if len(left) != 2 or len(right) != 2:
        return False
    for x, y in zip(left, right):
        # Count issued drafts, including proposals trimmed before verification.
        for t in (x, y):
            widths = t.get("draft_cost", ())
            if (not widths or any(w.get("skipped") != 0 for w in widths)
                    or sum(w["depth"] * w["batches"] for w in widths) != t.get("drafted")):
                return False
        if any(k not in x or x[k] != y.get(k) for k in
               ("cached_tokens", "drafted", "proposed", "accepted", "verified_batches", "verified_rows")):
            return False
    return True


def forecast(baseline_turns, auto_pilot, cost_pilot):
    """Estimate the cost of serving the same decode steps with shorter drafts."""
    pair = _pair(auto_pilot, cost_pilot)
    if not pair or not baseline_turns:
        return None
    a, b = pair
    x = Sample(baseline_turns)
    if not x.n or x.skipped or not x.ms or not x.steps:
        return None
    result = dict(steps=x.steps, draft_batches=x.n, decode_ms=x.ms)
    if not b.skipped:
        return dict(result, signal="inactive", expected_batches=x.n, expected_ms=x.ms,
                    expected_ms_per_step=x.ms/x.steps, gain=0., gain_range=None)

    # Transfer changes in P(issued width >= d) at each extension boundary.
    # Keep the tails nested and never invent a width with no target timing.
    projected = Counter()
    reach = 1.
    removed = shortened = 0.
    width = max(max(a.count), max(b.count), max(x.count))
    for d in range(2, width + 2):  # Final zero tail closes the last mass.
        before, after = a.tail(d), b.tail(d)
        removed += before - after
        factor = min(1., after/before) if before else 1.
        tail = min(reach, x.tail(d) * factor)
        shortened += x.tail(d) - tail
        if reach > tail and not x.count[d-1]:
            return None
        projected[d-1] = reach - tail
        reach = tail
    if removed <= 0 or shortened <= 0:
        return None
    lost = (a.hits/a.n - b.hits/b.n) / removed
    if not 0 <= lost <= 1:
        return None  # Width change alone cannot explain this pilot.
    batch_ms = x.price(projected)
    drift = _decompose(a, b)["residual_ms"]/b.n
    if x.mean <= 0 or batch_ms + drift <= 0:
        return None

    # E[commits per iteration] = 1 + E[accepted]. Preserve the original
    # lookup, stop-token and non-draft work instead of charging it twice.
    def predict(loss, extra):
        reward = 1 + max(0., x.hits/x.n - shortened * loss)
        batches = (x.n + x.hits) / reward
        ms = x.ms + batches * (batch_ms + extra) - x.n * x.mean
        return batches, ms

    batches, ms = predict(lost, drift)
    # Sensitivity to missed continuations and to carrying pilot drift forward.
    # This span is conditional on the projected mix, not a confidence interval.
    times = [predict(loss, extra)[1] for loss in (0, 1) for extra in (0, drift)]
    if min(times) <= 0:
        return None
    lo, hi = x.ms/max(times) - 1, x.ms/min(times) - 1
    signal = "faster" if lo > 0 else "slower" if hi < 0 else "uncertain"
    # Equal cost when the relative loss of committed tokens per round
    # equals the relative reduction in round duration.
    threshold = (1 + x.hits/x.n) * (1 - (batch_ms + drift)/x.mean) / shortened
    return dict(result, signal=signal, expected_batches=batches, expected_ms=ms,
                expected_ms_per_step=ms/x.steps, gain=x.ms/ms - 1, gain_range=[lo, hi],
                lost_hits_per_cut=lost, break_even_hits_per_cut=threshold, residual_ms_per_batch=drift)


def _analysis(auto, cost, history=None):
    def valid(a, b):
        return a and b and not issues(a) and not issues(b) and matched(a, b)

    def turns(rows):
        return [t for row in rows for t in row["turns"]]

    pairs = (list(zip(history["auto"], history["cost"], strict=True)) if history
             else [(auto.get(0), cost.get(0))])
    if not pairs or not all(valid(a, b) for a, b in pairs):
        return None
    pilot = tuple(turns(group) for group in zip(*pairs))
    if not (data := audit(*pilot)):
        return None
    seen = {a["input"] for a, _ in pairs}
    held = [i for i, row in auto.items() if not issues(row) and row["input"] not in seen]
    baseline = turns(auto[i] for i in held)
    predicted = forecast(baseline, *pilot)
    observed = None
    if held and all(valid(auto[i], cost.get(i)) for i in held):
        observed = audit(baseline, turns(cost[i] for i in held))
    return dict(pilot=data, cases=held, forecast=predicted, observed=observed)


def investigate(report):
    """Match two registered service plans differing only in cost control."""
    if report.get("aborted"):
        return None
    paired = {}
    for name, plan in report.get("plans", {}).items():
        if plan and plan.get("adaptive_mtp"):
            key = recipe.equivalence(dict(plan, mtp_cost=False))
            paired.setdefault(key, {})[bool(plan.get("mtp_cost"))] = name
    rows = {}
    for r in report.get("runs", ()):
        if "repeat" not in r and r.get("turns"):
            rows.setdefault(r["profile"], {})[r["case"]] = r
    for pair in paired.values():
        if len(pair) == 2 and (data := _analysis(rows.get(pair[False], {}), rows.get(pair[True], {}))):
            return dict(auto=pair[False], cost=pair[True], **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--pilot", type=Path, help="independent auto/cost archive from the same device and settings")
    args = parser.parse_args()
    history = json.loads(args.pilot.read_bytes()) if args.pilot else None
    for path in args.reports:
        raw = json.loads(path.read_bytes())
        if history and "plans" in raw:
            parser.error("--pilot requires an auto/cost archive as target")
        result = (investigate(raw) if "plans" in raw else
                  _analysis(dict(enumerate(raw["auto"])), dict(enumerate(raw.get("cost", ()))), history))
        print(json.dumps(dict(report=path.parent.name, result=result), allow_nan=False))
