"""Independent holdouts, with one optional reverse-order pair per borderline task."""
from statistics import geometric_mean

if __package__:
    from .bunny_cost import matched
    from .bunny_service import issues
else:
    from bunny_cost import matched
    from bunny_service import issues


THRESHOLD = 1.03
BAND = (1.01, 1.05)


def schedule(cases, base, winner):
    """Reverse each task's original order, preserving task order."""
    return [(i, p) for i in cases for p in ((base, winner) if i == 1 else (winner, base))]


def missed_budget(pair):
    return "workflow_first_ms" in pair and bool(pair["workflow_first_ms"]["candidate"]["missed"])


def rejection(pairs):
    if any(r.get("failures") for r in pairs):
        return "incomplete"
    if not all(r["matched"] for r in pairs):
        return "output_changed"
    if any(missed_budget(r) for r in pairs):
        return "workflow_first_missed"
    if any(r["regression"] for r in pairs):
        return "regressed"


def aggregate(first, second, consistent):
    samples = [first, second]
    same = second["matched"] and consistent
    if second.get("failures") or missed_budget(second):
        return dict(second, samples=samples, matched=same)
    ratios = {key: geometric_mean(r["ratios"][key] for r in samples) for key in first["ratios"]}
    return dict(samples=samples, ratios=ratios, score=geometric_mean(r["score"] for r in samples),
                matched=same, regression=second["regression"])


def review(report, best, assess):
    """Reconstruct the batch from first-pass evidence. Never select among repeats."""
    base = report["baseline"]["profile"]
    runs = report["runs"]
    first = {(r["case"], r["profile"]): r for r in runs if "repeat" not in r}
    extra = [r for r in runs if "repeat" in r]
    pairs = [assess(report, first[i, base], first[i, best])
             for i in (1, 2) if (i, base) in first and (i, best) in first]
    result = dict(status="inconclusive")
    if pairs:
        result["validation"] = pairs
    if problem := rejection(pairs):
        return dict(result, status=problem)
    if len(pairs) != 2 or len({first[i, base]["input"] for i in range(3)}) != 3:
        return dict(status="invalid_runs") if extra else result

    # The challenger must be frozen before either holdout is seen. Older
    # unsequenced score sheets lack the controller's screening order.
    order = list(first)
    if order[0] != (0, base) or any(i for i, _ in order[:-4]):
        return dict(status="invalid_runs")
    if "screening_order" in report and [p for _, p in order[:-4]] != report["screening_order"]:
        return dict(status="invalid_runs")
    if "screening_order" in report or report.get("paired_check"):
        if order[-4:] != schedule((1, 2), best, base):
            return dict(status="invalid_runs")

    cases = []
    if report.get("paired_check"):
        # A task below the band cannot qualify. Repeating its neighbour is futile.
        low, high = BAND
        if min(r["score"] for r in pairs) >= low:
            cases = [i for i, r in enumerate(pairs, 1) if r["score"] <= high]

    planned = schedule(cases, base, best)
    observed = [(r["case"], r["profile"]) for r in extra]
    if extra and (observed != planned[:len(extra)] or extra != runs[-len(extra):] or report.get("paired_skip")):
        return dict(status="invalid_runs")
    if cases:
        complete = len(extra) == len(planned)
        check = result["paired_check"] = dict(cases=cases, status="complete" if complete else "required")
        if not complete and (extra or report.get("paired_skip")):
            check["status"] = "incomplete"
        if report.get("paired_skip"):
            check["reason"] = report["paired_skip"]
        repeats = {(r["case"], r["profile"]): r for r in extra}
        for i in cases[:len(extra) // 2]:
            sample = assess(report, repeats[i, base], repeats[i, best])
            # Matching within the second pair alone would allow both answers to drift.
            consistent = matched(first[i, base], repeats[i, base])
            pairs[i-1] = aggregate(pairs[i-1], sample, consistent)
        if len(extra) % 2 and issues(extra[-1]):
            return dict(result, status="incomplete")
        if problem := rejection(pairs):
            return dict(result, status=problem)
        if not complete:
            return result
    if min(r["score"] for r in pairs) >= THRESHOLD:
        result["status"] = "eligible"
    return result
