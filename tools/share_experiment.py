"""Preview a de-identified Bunny comparison or operator trial for an Observatory issue."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re

if __package__:
    from . import bunny_transfer as transfer, observation
else:
    import bunny_transfer as transfer
    import observation


def _turn(a, b):
    work = {k: a[k] for k in ("input_tokens", "output_tokens", "cached_tokens")}
    if not all(b[k] == v for k, v in work.items()):
        return None

    def timing(row):
        return dict(ttft_ms=round(row["first_ms"], 3),
                    **{k: round(row[k], 3) for k in ("prompt_ms", "decode_ms", "total_ms")})

    return dict(work, base=timing(a), candidate=timing(b))


def paired(trial):
    """Only discovery runs on identical input, output and cache work. Never read holdouts."""
    context = transfer._context(trial)
    if (trial.get("aborted") or not context or context["workload"] != "http-followup-v2"
            or context["lanes"] != "one"):
        return
    scope, plans = trial["scope"], trial["plans"]
    sm = [scope[k]["sm"] for k in ("device", "helper") if k in scope]
    runs = {r["profile"]: r for r in trial["runs"] if r["case"] == 0}
    base = runs[trial["baseline"]["profile"]]
    batches = base.get("verification", {}).get("batches", base.get("activity", {}).get("verified_batches", 0))
    for name, pair in trial["decision"]["screening"].items():
        row = runs.get(name)
        if (not pair["matched"] or pair.get("failures") or pair.get("inactive_mtp_cost")
                or not row or transfer.service.issues(row) or row["plan"] != plans[name]
                or base["plan"] != plans[base["profile"]] or not base["input"] or not base["output"]
                or row["input"] != base["input"] or row.get("output") != base["output"]):
            continue
        action = transfer._action(base["plan"], row["plan"])
        turns = [_turn(a, b) for a, b in zip(base["turns"], row["turns"], strict=True)]
        if action and all(turns):
            labels = context | transfer._placement(base["plan"], row["plan"])
            yield observation.validate(dict(format=observation.EXPERIMENT, kind="paired",
                workload=context["workload"], matched=True, sm=sm, action=action, base_batches=batches,
                context={k: labels[k] for k in observation.CONTEXT}, cases=turns))


def operators(receipt):
    """Rebuild comparable matrices from the raw rounds, ignoring any locally selected winner."""
    binding = re.match(r"bunny-ops-v1/sm([0-9]{2,3})/", receipt.get("binding", ""))
    if receipt.get("schema") != "ae.opbench.bunny/1" or not binding:
        raise ValueError("expected a local ae.opbench.bunny/1 receipt")
    rounds = receipt["rounds"]
    observation.integer(rounds, 3, 101, "rounds")
    shapes = defaultdict(lambda: defaultdict(dict))
    for row in receipt["runs"][0]["records"]:
        op, i = row["op"], row["candidate"]
        if op not in observation.OP_REFERENCE:
            continue  # Share only operator contracts supported by Observatory.
        if op == "q8" and (i == 0 or row["n"] < 1024):
            continue  # FP32 controls and small Q8 rows use a different contract.
        shape = (op, row["m"], row["n"], row["k"], row["retained"], row["graph"], row["scratch"])
        by_layer = shapes[shape][i]
        if row["layer"] in by_layer or row["layer"] not in receipt["layers"]:
            raise ValueError("unexpected layer in operator receipt")
        by_layer[row["layer"]] = row
    for (op, m, n, k, retained, graph, _), rows in sorted(shapes.items()):
        # Dense and recurrent layers have different widths. Require exactly
        # the reference layers for this shape, not the union of all shapes.
        reference = observation.OP_REFERENCE[op]
        layers = sorted(rows.get(reference, ()))
        candidates = []
        for i, by_layer in sorted(rows.items()):
            if sorted(by_layer) != layers or not all(r["exact"] == 1 for r in by_layer.values()):
                continue
            samples = [[round(by_layer[layer][f"us_{j}"], 3) for j in range(1, rounds + 1)] for layer in layers]
            candidates.append(dict(id=i, us=samples))
        if len(candidates) > 1 and reference in {c["id"] for c in candidates}:
            yield observation.validate(dict(format=observation.EXPERIMENT, kind="operator", sm=int(binding[1]),
                capture=receipt.get("capture", "prompt-v1"), contract=receipt["contracts"][op],
                op=op, m=m, n=n, k=k, graph=bool(graph), retained=bool(retained),
                layers=layers, rounds=rounds, exact=True, candidates=candidates))


def read(kind, path):
    if not path.is_file():
        raise ValueError("select one local receipt")
    if kind == "paired":
        for trial in transfer._reports([path]):  # Checks the original local digest first.
            yield from paired(trial)
    else:
        yield from operators(json.loads(path.read_bytes(), object_pairs_hook=observation.unique))


def latest(kind):
    """Resolve the default Studio layout without reading any conversation files."""
    state = Path(os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    root = state / "AntiEntropy/Studio"
    digest = re.compile(r"[0-9a-f]{64}")
    files = []
    for scope in root.iterdir():
        if digest.fullmatch(scope.name) and scope.is_dir():
            if kind == "paired":
                files.extend(p for p in scope.glob("*.json") if digest.fullmatch(p.stem))
            else:
                files.append(scope / "operators/receipt.json")
    return max((p for p in files if p.is_file()), key=lambda p: p.stat().st_mtime_ns)


def issue(report):
    block = "```json\n" + observation.canonical(report) + "\n```"
    if len(block) + 4 > 16384:  # Windows includes CRLF and a final newline.
        raise ValueError("issue exceeds 16 KiB, use fewer measured layers or rounds")
    return block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("paired", "operator"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("receipt", type=Path, nargs="?")
    source.add_argument("--latest", action="store_true", help="use the newest receipt in the default Studio folder")
    parser.add_argument("--list", action="store_true", help="show available comparisons without exporting")
    parser.add_argument("--index", type=int, default=1, help="one-based index, in receipt or shape order")
    args = parser.parse_args()
    try:
        count = 0
        path = latest(args.kind) if args.latest else args.receipt
        for count, item in enumerate(read(args.kind, path), 1):
            if args.list:
                label = item.get("action") or {k: item[k] for k in ("op", "m", "n", "k", "retained")}
                print(count, label, observation.metrics(item))
            elif count == args.index:
                print(issue(item))
                return
        if not args.list or not count:
            parser.error(f"{count} compatible comparisons available")
    except (ValueError, KeyError, OSError, TypeError, IndexError, OverflowError, RecursionError):
        parser.error("invalid or incomplete local receipt")


if __name__ == "__main__":
    main()
