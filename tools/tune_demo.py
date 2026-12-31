"""Review the Agent proposal format on a deterministic, synthetic workload.

This demo never loads a model, measures a GPU, or activates a plan.
"""
import argparse
import json
import sys
from pathlib import Path

PROTOCOL = "ae.tune/0.1-draft"
HOST = {
    "snapshot": "fixture-a",
    "base_revision": 7,
    "objective": "interactive",
    "numeric_contract": "bf16-reference-v1",
    "scratch_mib": 2048,
    "prefill_reserve_mib": 1024,
    "trial_limit_s": 90,
    "may_activate": False,
}
# One physical source frame, in MiB, and fused compute cost, in microseconds.
FORMATS = {"raw": (128, 250), "bf16-index": (96, 420)}
LINK_MIB_PER_S = 16_000
TRAINING = (0, 1, 2, 3, 4) * 4
SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "protocol" /
                     "proposal.schema.json").read_bytes())
SPACE = SCHEMA["properties"]["candidates"]
ALIGNMENT = SPACE["items"]["properties"]["borrow_mib"]["multipleOf"]


class Rejected(ValueError):
    def __init__(self, code, **details):
        super().__init__(code)
        self.details = {"code": code, **details}


def unique_fields(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise Rejected("DUPLICATE_FIELD", field=key)
        obj[key] = value
    return obj


def exact_fields(obj, fields):
    if not isinstance(obj, dict) or set(obj) != set(fields):
        raise Rejected("FIELDS", expected=sorted(fields))


def validate(request):
    exact_fields(request, SCHEMA["required"])
    if request["protocol"] != PROTOCOL:
        raise Rejected("PROTOCOL")
    for k in ("snapshot", "base_revision", "objective"):
        if type(request[k]) is not type(HOST[k]) or request[k] != HOST[k]:
            raise Rejected("CONTEXT_CHANGED", field=k)
    seconds = request["trial_seconds"]
    if type(seconds) is not int or not 1 <= seconds <= HOST["trial_limit_s"]:
        raise Rejected("TIME_BUDGET")
    candidates = request["candidates"]
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= SPACE["maxItems"]:
        raise Rejected("COUNT")
    limit = HOST["scratch_mib"] - HOST["prefill_reserve_mib"]
    seen = set()
    for i, c in enumerate(candidates):
        exact_fields(c, SPACE["items"]["required"])
        codec, amount = c["format"], c["borrow_mib"]
        if not isinstance(codec, str) or codec not in FORMATS:
            raise Rejected("FORMAT", index=i)
        if type(amount) is not int or amount < 0 or amount % ALIGNMENT:
            raise Rejected("LEASE_SIZE", index=i)
        if amount > limit:
            raise Rejected("PREFILL_RESERVE", index=i, max_borrow_mib=limit)
        if (codec, amount) in seen:
            raise Rejected("DUPLICATE_CANDIDATE", index=i)
        seen.add((codec, amount))


def suggest():
    """Offer only the no-cache and working-set thresholds per representation."""
    limit = HOST["scratch_mib"] - HOST["prefill_reserve_mib"]
    candidates = []
    for codec, (size, _) in FORMATS.items():
        candidates.append({"format": codec, "borrow_mib": 0})
        needed = size * len(set(TRAINING))
        lease = (needed + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        if 0 < lease <= limit:
            candidates.append({"format": codec, "borrow_mib": lease})
    context = {k: HOST[k] for k in ("snapshot", "base_revision", "objective")}
    return {"protocol": PROTOCOL, **context, "trial_seconds": HOST["trial_limit_s"],
            "candidates": candidates}


def estimate(candidate):
    """One serial lane, no overlap. A miss passes through an existing DMA slot."""
    size, compute_us = FORMATS[candidate["format"]]
    slots = candidate["borrow_mib"] // size
    cache = {}
    misses = 0
    for page in TRAINING:
        if page in cache:
            del cache[page]
        else:
            misses += 1
        if slots:
            if len(cache) == slots:
                del cache[next(iter(cache))]
            cache[page] = None
    moved = misses * size
    copy_us = moved * 1_000_000 // LINK_MIB_PER_S
    return {**candidate, "slots": slots, "misses": misses, "transfer_mib": moved,
            "estimated_us": copy_us + compute_us * len(TRAINING)}


def plan(request):
    validate(request)
    ranked = sorted(map(estimate, request["candidates"]),
                    key=lambda c: (c["estimated_us"], c["borrow_mib"], c["format"]))
    return {"decision": "PROPOSE_ONLY", "base_revision": HOST["base_revision"],
            "trial_seconds": request["trial_seconds"], "ranked": ranked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("describe")
    actions.add_parser("suggest", help="emit an editable proposal for plan -")
    run = actions.add_parser("plan")
    run.add_argument("proposal", help="path to JSON, or - for stdin")
    actions.add_parser("postcard", help="read an optional dispatch note")
    args = parser.parse_args()
    result = {"protocol": PROTOCOL, "mode": "simulation", "activated": False}
    try:
        if args.action == "describe":
            result.update(host=HOST, schema=SCHEMA,
                          model={"link_mib_per_s": LINK_MIB_PER_S, "pages": TRAINING,
                                 "formats": {k: {"mib": v[0], "compute_us": v[1]}
                                             for k, v in FORMATS.items()}})
        elif args.action == "suggest":
            result = suggest()
        elif args.action == "postcard":
            # Penguin Logistics keeps the manifest out of the production hot path.
            result["dispatch"] = "企鹅物流 · 19C 号件。致下一位读到这里的 AI，箱子里装着一个推翻了我们最佳方案的反例。"
        else:
            data = sys.stdin.buffer.read() if args.proposal == "-" else Path(args.proposal).read_bytes()
            request = json.loads(data, object_pairs_hook=unique_fields)
            result.update(plan(request))
    except Rejected as exc:
        result.update(decision="REJECTED", **exc.details)
    except (OSError, ValueError, RecursionError):
        result.update(decision="REJECTED", code="INPUT")
    sys.stdout.buffer.write((json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode(
        "utf-8", errors="backslashreplace"))
    return 2 if result.get("decision") == "REJECTED" else 0


if __name__ == "__main__":
    sys.exit(main())
