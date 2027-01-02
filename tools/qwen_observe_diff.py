"""Compare bounded fixed-input Qwen layer traces; not a throughput or accuracy gate."""
import argparse
import json
import math
import re
import struct
from pathlib import Path

SCHEMA = "ae.qwen.observe.v1"
WIDTHS = dict(attn_input=8192, attn_mix=2048, attention=4096, ffn_input=8192,
              ffn_mix=2048, router_logits=256, layer_output=8192, logits=248320)
ORDER = {name: i for i, name in enumerate(("attn_input", "attn_mix", "qsa_groups", "attention",
        "ffn_input", "ffn_mix", "router_logits", "experts", "layer_output", "logits"))}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def integer(x):
    return type(x) is int


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def hex64(x):
    return isinstance(x, str) and re.fullmatch(r"[0-9a-f]{16}", x)


def key(row):
    return row["position"], row["layer"], row["boundary"]


def validate_record(row, meta):
    p, layer, boundary = key(row)
    require(integer(p) and p in meta["positions"] and integer(layer) and 0 <= layer <= 40,
            "invalid observation position or layer")
    start, count = row["tile_start"], row["tile_rows"]
    require(integer(start) and integer(count) and 0 <= start <= p < start + count <= meta["prompt_tokens"],
            "invalid observation tile")
    require(integer(row["token"]) and 0 <= row["token"] < 248320 and hex64(row["prefix_hash"]),
            "invalid token identity")
    require(row["phase"] == "prefill", "invalid fixed-input phase")
    if row["kind"] == "vector":
        width = row["width"]
        require(boundary in WIDTHS and integer(width) and width == WIDTHS[boundary] and
                (layer == 40) == (boundary == "logits") and
                (boundary != "logits" or p == meta["prompt_tokens"]-1),
                "invalid observation vector width/layer")
        require(hex64(row["bits_hash"]) and integer(row["finite"]) and 0 <= row["finite"] <= width and
                finite(row["l2"]) and finite(row["max_abs"]) and min(row["l2"], row["max_abs"]) >= 0,
                "invalid observation vector aggregate")
        expected = [i * (width - 1) // 63 for i in range(64)]
        samples = row["samples"]
        require(isinstance(samples, list) and len(samples) == 64 and all(
            isinstance(pair, list) and len(pair) == 2 and integer(pair[0]) and (pair[1] is None or finite(pair[1]))
            for pair in samples) and [pair[0] for pair in samples] == expected, "invalid observation coordinates")
        require(row["finite"] <= width - sum(value is None for _, value in samples) and
                (row["finite"] != width or all(value is not None for _, value in samples)), "inconsistent finite count")
    else:
        require(row["kind"] == "selection" and layer < 40 and boundary in ("experts", "qsa_groups"),
                "invalid observation selection")
        ids, mode, weights = row["ids"], row["mode"], row["weights"]
        require(isinstance(ids, list) and all(integer(i) for i in ids) and len(set(ids)) == len(ids),
                "invalid or duplicate selected IDs")
        if boundary == "experts":
            require(mode == "ranked" and len(ids) == 8 and all(0 <= i < 256 for i in ids) and
                    len(weights) == 8 and all(finite(w) and 0 <= w <= 1 for w in weights), "invalid experts")
            limit = 256
        else:
            groups = (p + 1) // 4
            require(layer % 4 == 3 and weights == [] and (mode, len(ids)) ==
                    (("sparse", 512) if groups > 512 else ("dense", 0)) and
                    ids == sorted(ids) and all(0 <= i < groups for i in ids), "invalid QSA groups")
            limit = groups
        c = row["cutoff"]
        if not ids:
            require(c is None, "dense selection has a cutoff")
        else:
            require(isinstance(c, dict) and integer(c["kept_id"]) and integer(c["rejected_id"]) and
                    c["kept_id"] in ids and 0 <= c["rejected_id"] < limit and c["rejected_id"] not in ids and
                    finite(c["kept"]) and finite(c["rejected"]), "invalid selection cutoff")


def load(lines):
    meta = None
    records = {}
    identities = {}
    finished = False
    replay = None
    for text in lines:
        require(not finished and len(text) <= 2 * 1024 * 1024, "unexpected or oversized observation record")
        row = json.loads(text)
        require(isinstance(row, dict) and row.get("schema") == SCHEMA and
                row.get("backend") in ("cpu", "cuda-eager"), "wrong observation schema/backend")
        if meta is None:
            require(len(text) <= 1024 * 1024, "oversized ordinary observation record")
            require(row.get("kind") == "metadata" and row.get("timing_comparable") is False and
                    row.get("weight_identity") == "unverified_same_local_gguf_required" and
                    row.get("variant") in ("q6_k_xl", "iq3_xxs") and
                    integer(row["model_bytes"]) and row["model_bytes"] > 0 and
                    integer(row["shards"]) and row["shards"] > 0 and
                    integer(row["prompt_tokens"]) and 0 < row["prompt_tokens"] <= 262144 and hex64(row["prompt_hash"]) and
                    isinstance(row["positions"], list) and 0 < len(row["positions"]) <= 8 and
                    all(integer(p) and 0 <= p < row["prompt_tokens"] for p in row["positions"]) and
                    row["positions"] == sorted(set(row["positions"])), "invalid metadata or timing-only report")
            meta = row
            if "cpu_gqa_mode" in meta or "cpu_gdn_step" in meta:
                require(meta["backend"]=="cpu" and meta.get("cpu_gqa_mode") in ("scalar","shared4","shared8") and
                        meta.get("cpu_gdn_step") in ("scalar","avx2_fma"), "invalid CPU observation implementation modes")
            if "qsa_replay_layer" in meta:
                layer = meta["qsa_replay_layer"]
                require(integer(layer) and 0 <= layer < 40 and layer % 4 == 3 and
                        len(meta["positions"]) == 1 and 2051 <= meta["positions"][0] < 4096,
                        "invalid bounded QSA replay request")
            continue
        require(row["backend"] == meta["backend"], "mixed backends")
        if row["kind"] == "finish":
            require(len(text) <= 1024 * 1024, "oversized ordinary observation record")
            require(row["reason"] in ("stop", "length"), "incomplete observation")
            finished = True
            continue
        if row["kind"] == "qsa_replay":
            require(replay is None and "qsa_replay_layer" in meta and
                    integer(row["layer"]) and integer(row["position"]) and
                    row["layer"] == meta["qsa_replay_layer"] and row["position"] == meta["positions"][0] and
                    row["boundary"] == "qsa_groups", "unexpected or duplicate QSA replay")
            groups = (row["position"] + 1)//4
            for field, count in (("query_f32", 512), ("pools_f32", groups*128), ("scores_f32", groups)):
                blob = row[field]
                require(isinstance(blob,str) and len(blob)==count*8 and re.fullmatch(r"[0-9a-f]+",blob),
                        "invalid QSA replay word bank")
                require(all(math.isfinite(v[0]) for v in struct.iter_unpack(">f",bytes.fromhex(blob))),
                        "nonfinite QSA replay word bank")
            replay = row
            continue
        require(len(text) <= 1024 * 1024, "oversized ordinary observation record")
        validate_record(row, meta)
        k = key(row)
        identity = tuple(row[field] for field in ("token", "prefix_hash", "tile_start", "tile_rows", "phase"))
        require(identities.setdefault(k[0], identity) == identity,
                f"different actual history or tile within one trace at position {k[0]}")
        if k[0] == meta["prompt_tokens"]-1:
            require(row["prefix_hash"] == meta["prompt_hash"], "final prefix differs from prompt")
        require(k not in records, "duplicate observation record")
        records[k] = row
    require(meta is not None and finished, "missing observation metadata or completion")
    previous_end = 0
    previous_tile = None
    for pos in meta["positions"]:
        if pos not in identities:
            continue
        _, _, start, count, _ = identities[pos]
        tile = start, count
        require(tile == previous_tile or start >= previous_end, "overlapping observation tiles")
        previous_tile, previous_end = tile, start+count
    # No false success from a prematurely empty or partially instrumented layer.
    for p in meta["positions"]:
        if p >= meta["prompt_tokens"]-1:
            require((p, 40, "logits") in records, f"missing head observation at position {p}")
        for layer in range(40):
            expected = set(WIDTHS) - {"logits"} | {"experts"}
            if layer % 4 == 3:
                expected.add("qsa_groups")
            require(all((p, layer, boundary) in records for boundary in expected),
                    f"missing layer observations at position {p}, layer {layer}")
    if "qsa_replay_layer" in meta:
        require(replay is not None, "missing QSA replay payload")
        corresponding=records[(meta["positions"][0],meta["qsa_replay_layer"],"qsa_groups")]
        require(all(replay[field] == corresponding[field] for field in ("token","prefix_hash","tile_start","tile_rows","phase"))
                and integer(replay["token"]) and integer(replay["tile_start"]) and integer(replay["tile_rows"])
                and corresponding["tile_rows"] <= 16, "different QSA replay history or tile")
        meta["_qsa_replay"] = replay
    return meta, records


def mode_provenance(reference,candidate):
    # These are provenance only. Comparing different explicitly chosen
    # implementations is the point of a diagnostic. Legacy CPU reports
    # are unknown, never implicitly labeled scalar.
    def modes(meta):
        if meta["backend"]!="cpu":
            return None
        return dict(gqa=meta.get("cpu_gqa_mode","unknown"),gdn=meta.get("cpu_gdn_step","unknown"))
    a,b=modes(reference),modes(candidate)
    if a is None or b is None:
        status="not_applicable"
    elif "unknown" in (*a.values(),*b.values()):
        status="unknown"
    else:
        status="same" if a==b else "different"
    return dict(reference=a,candidate=b,status=status)


def compare(left, right, atol=1e-5, rtol=1e-4):
    require(finite(atol) and finite(rtol) and min(atol, rtol) >= 0, "invalid tolerances")
    ma, a = left
    mb, b = right
    require(all(ma[k] == mb[k] for k in ("variant", "model_bytes", "shards")), "different weight layout/extent")
    require(all(ma[k] == mb[k] for k in ("prompt_tokens", "prompt_hash")), "different actual prompt")
    require(ma["positions"] == mb["positions"] and set(a) == set(b), "different observation coverage")
    result = dict(schema="ae.qwen.observe.diff.v1", reference=ma["backend"], candidate=mb["backend"],
                  weight_identity="unverified_same_local_gguf_required", cpu_implementation_modes=mode_provenance(ma,mb), records=len(a), first_exact=None, first_sample_tolerance=None, first_nonfinite=None,
                  first_set_change=None, first_rank_change=None, first_weight_tolerance=None, differences=[])
    for k in sorted(a, key=lambda x: (x[0], x[1], ORDER[x[2]])):
        x, y = a[k], b[k]
        require(all(x[field] == y[field] for field in ("token", "prefix_hash", "tile_start", "tile_rows", "phase", "kind")),
                f"different actual history or tile at {k}")
        note = dict(position=k[0], layer=k[1], boundary=k[2])
        if x["kind"] == "vector":
            exact = x["bits_hash"] != y["bits_hash"]
            invalid = x["finite"] != x["width"] or y["finite"] != y["width"]
            pairs = [(i, u, v) for (i, u), (_, v) in zip(x["samples"], y["samples"]) if u is not None and v is not None]
            first = next((i for i, u, v in pairs if u != v), None)
            bad = next((i for i, u, v in pairs if abs(u-v)>atol+rtol*max(abs(u),abs(v))), None)
            norm = math.sqrt(sum(u*u for _,u,_ in pairs))
            delta = math.sqrt(sum((u-v)**2 for _,u,v in pairs))
            note.update(exact_hash_changed=exact, nonfinite=invalid, first_sample_coordinate=first,
                        first_tolerance_coordinate=bad, sample_max_abs=max((abs(u-v) for _,u,v in pairs), default=None),
                        sample_rel_l2=delta/norm if norm else (0.0 if not delta else None),
                        reference_l2=x["l2"], candidate_l2=y["l2"])
            tests = (("first_exact", exact), ("first_sample_tolerance", bad is not None), ("first_nonfinite", invalid))
            changed = exact or invalid or first is not None
        else:
            sx, sy = set(x["ids"]), set(y["ids"])
            set_changed, rank_changed = sx != sy, x["ids"] != y["ids"]
            ax, by = dict(zip(x["ids"], x["weights"])), dict(zip(y["ids"], y["weights"]))
            common = sorted(ax.keys() & by.keys())
            weight = next((i for i in common if abs(ax[i]-by[i])>atol+rtol*max(abs(ax[i]),abs(by[i]))), None)
            note.update(set_changed=set_changed, order_changed=rank_changed,
                        missing=sorted(sx-sy), extra=sorted(sy-sx), first_weight_id=weight,
                        reference_cutoff=x["cutoff"], candidate_cutoff=y["cutoff"])
            tests = (("first_set_change", set_changed), ("first_rank_change", rank_changed),
                     ("first_weight_tolerance", weight is not None))
            changed = rank_changed or weight is not None
        for field, hit in tests:
            if hit and result[field] is None:
                result[field] = note
        if changed:
            result["differences"].append(note)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    args = parser.parse_args()
    try:
        with args.reference.open(encoding="utf-8") as a, args.candidate.open(encoding="utf-8") as b:
            print(json.dumps(compare(load(a), load(b), args.atol, args.rtol), indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
