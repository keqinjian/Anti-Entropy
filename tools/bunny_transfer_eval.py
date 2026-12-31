"""Offline device- or host-held-out ranking on measured Bunny screening slates."""
import argparse
import json
from pathlib import Path

if __package__:
    from . import bunny, bunny_search as search, bunny_transfer as transfer
else:
    import bunny
    import bunny_search as search
    import bunny_transfer as transfer


def _devices(report):
    scope = report["scope"]
    return {scope[k]["pci"] for k in ("device", "helper") if k in scope}


def _selection(report, probes):
    """Discard validation, previous choices, hints, history and any unmeasured plans."""
    rows = [r for r in report["runs"] if r["case"] == 0]
    if report.get("aborted") or len(rows) < 2 or rows[0]["profile"] != report["baseline"]["profile"]:
        raise ValueError("need a completed screening contest starting from its baseline")
    scope = report["scope"]
    calibration = report.get("calibration", ())
    if not calibration:
        calibration = next((values for s, values in probes if all(
            s.get(k) == scope.get(k) for k in ("device", "helper", "limits", "driver"))), ())
    return dict(scope=scope, baseline=report["baseline"], goal=report["goal"], calibration=calibration,
                scenario=report["scenario"], policy=report.get("policy", {}), runs=rows,
                plans={r["profile"]: report["plans"][r["profile"]] for r in rows})


def _score(report, goal):
    view = dict(report, goal=goal)
    base, *others = view["runs"]
    pairs = {r["profile"]: bunny.assess(view, base, r) for r in others}
    return dict(view, decision=dict(screening=pairs))


def _exportable(report, version):
    context = transfer._context(report, version)
    if not context or version == transfer.LEGACY and (context["draft"] != "native" or context["first"] != "primary"):
        return False
    plans = report["plans"]
    base = plans[report["baseline"]["profile"]]
    return any(pair["matched"] and not pair.get("failures") and not pair.get("inactive_mtp_cost")
               and transfer._action(base, plans[k])
               for k, pair in report["decision"]["screening"].items())


def _direction(pairs, evidence):
    correct = incorrect = neutral = 0
    for name, hint in evidence.items():
        pair = pairs[name]
        if not hint["bias"] or not pair["matched"] or pair.get("failures"):
            continue
        actual = transfer._vote(pair["score"], pair["regression"])
        if actual == "tie":
            neutral += 1
        elif (hint["bias"] > 0) == (actual == "win"):
            correct += 1
        else:
            incorrect += 1
    return dict(nudged=correct + incorrect + neutral, correct_direction=correct, wrong_direction=incorrect)


def evaluate(target, sources, goal=None, *, separate_hosts=False):
    """Predict from the baseline alone, then reveal measured challenger outcomes."""
    if goal == "throughput" and target["scope"]["workload"] != "workflow-v1":
        raise ValueError("throughput requires a workflow trial")
    held = _devices(target)
    # Check the actual screening input too. Different wrapping or metadata
    # must not allow the same task back into training.
    training = [_score(r, goal or r["goal"]) for r in sources
                if (separate_hosts or held.isdisjoint(_devices(r))) and r["scenario"] != target["scenario"]
                and r["runs"][0]["input"] != target["runs"][0]["input"]
                and r["scope"]["workload"] == target["scope"]["workload"]]
    goal = goal or target["goal"]
    blind = dict(target, goal=goal, runs=target["runs"][:1])
    evidence = dict(local={}, legacy={}, previous={}, transfer={})
    for key, version in (("legacy", transfer.LEGACY), ("previous", transfer.PREVIOUS), ("transfer", transfer.FORMAT)):
        eligible = [r for r in training if _exportable(r, version)]
        if eligible:
            evidence[key] = transfer.hints(blind, transfer.summarize(eligible, version=version))
    picks = {}
    for label, signals in evidence.items():
        ranking = search.model.rank(blind, hints=signals)
        picks[label] = search.model.order(ranking)[0]

    measured = _score(target, goal)
    pairs = measured["decision"]["screening"]
    best, winner = search.model.challenger(pairs)
    results = {}
    for label, top in picks.items():
        score, _ = search.model.challenger({top: pairs[top]})
        replay = search.replay(dict(measured, prior=evidence[label]))
        # Charge the observed launches for screened challengers, excluding the
        # mandatory baseline and any validation. This is a replay, not wall time.
        seconds = sum(r["seconds"] for r in measured["runs"] if r["profile"] in replay["screened"])
        results[label] = dict(first=top, first_gap=round(best-score, 5), replay=replay,
                              replay_screen_s=round(seconds, 3), **_direction(pairs, evidence[label]))
    observations = {name: dict(bias=evidence["transfer"].get(name, {}).get("bias"),
                               previous_bias=evidence["previous"].get(name, {}).get("bias"),
                               legacy_bias=evidence["legacy"].get(name, {}).get("bias"), score=round(pair["score"], 5),
                               matched=pair["matched"], regression=pair["regression"])
                    for name, pair in pairs.items()}
    return dict(goal=goal, rescored=goal != target["goal"], separate_hosts=separate_hosts, training_trials=len(training),
                calibrated=bool(target["calibration"]), best=winner or target["baseline"]["profile"],
                observations=observations, **results)


def contests(paths, probes):
    """An active-search directory also contains preflight and baseline-only decisions."""
    for r in transfer._reports(paths):
        if not r.get("aborted") and r["decision"].get("screening") and transfer._context(r):
            yield _selection(r, probes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, nargs="+", required=True)
    p.add_argument("--target", type=Path, nargs="+", required=True)
    p.add_argument("--separate-hosts", action="store_true", help="source and target are from distinct physical hosts")
    p.add_argument("--probes", type=Path, nargs="+", default=[], help="local calibration (target only for separate hosts)")
    p.add_argument("--source-probes", type=Path, nargs="+", default=[], help="additional source-host calibration")
    p.add_argument("--goal", choices=transfer.FIELDS["goal"], help="rescore both sides on the same measurements")
    args = p.parse_args()
    try:
        probes = [(r["scope"], r["calibration"]) for r in transfer._reports(args.probes) if r.get("calibration")]
        source_probes = [(r["scope"], r["calibration"]) for r in transfer._reports(args.source_probes) if r.get("calibration")]
        if not args.separate_hosts:
            source_probes.extend(probes)
        sources = list(contests(args.source, source_probes))
        targets = list(contests(args.target, probes))
        if not targets:
            p.error("target has no completed screening contests")
        for target in targets:
            print(json.dumps(evaluate(target, sources, args.goal, separate_hosts=args.separate_hosts)))
    except (ValueError, OSError, KeyError) as e:
        p.error(str(e))
