"""Closed, anonymous measurement fields shared by Studio and the Observatory."""
import hashlib
import json
import re
from statistics import median


FORMAT = "ae-observation-v1"
ENGINE = "0.1.0-preview"
LEGACY_ENGINE = "0.1.0-preview.5"
EXPERIMENT = "ae-experiment-v1"
INPUT_TOKENS = (1069, 1953)
CONDITIONS = dict(suite="qwen4-code-v1", model="qwen4-35b-a3b", weights="ud-q6-k-xl-85a51187",
                  precision="strict", kv="f32", context=8192)
GPU = re.compile(
    r"(?:QUADRO )?(?:RTX (?:PRO )?A?[0-9]{3,4}(?: TI)?(?: SUPER)?(?: D(?: V2)?)?"
    r"(?: SFF)?(?: ADA GENERATION| BLACKWELL(?: MAX-Q)?(?: WORKSTATION| SERVER)?(?: EDITION)?)?"
    r"|GTX [0-9]{3,4}(?: TI| SUPER)?)(?: LAPTOP GPU)?"
    r"|(?:TESLA )?[ABHLPTV][0-9]{1,3}[GS]?(?:-PCIE|-SXM[2-6])?(?:-[0-9]{1,3}GB)?"
    r"(?: NVL| [0-9]{1,3}GB (?:HBM3|PCIE))?|TITAN (?:V|RTX)")
CASE = {s.upper(): s for s in "Quadro Ti Ada Generation Blackwell Max-Q Workstation Server Edition Laptop Tesla PCIe".split()}


def gpu_name(name):
    """Never truncate or extract a partial match from an arbitrary driver string."""
    if isinstance(name, str) and name.isascii():
        model = name.strip(" ").upper().removeprefix("NVIDIA ").removeprefix("GEFORCE ")
        if GPU.fullmatch(model):
            return " ".join(CASE.get(word, word) for word in model.split())
    return "NVIDIA GPU"


def require(condition, field):
    if not condition:
        raise ValueError(f"invalid observation: {field}")


def fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), "fields")


def integer(value, low, high, key):
    require(type(value) is int and low <= value <= high, key)


def number(value, high, digits, key):
    require(type(value) in (int, float) and 0 < value <= high and round(value, digits) == value, key)


def check_gpu(card):
    fields(card, "name sm vram_mib device_gbps fp32_tflops copy_gbps mapped_gbps")
    require(card["name"] == gpu_name(card["name"]), "GPU name")
    integer(card["sm"], 50, 199, "sm")
    integer(card["vram_mib"], 256, 1 << 20, "vram_mib")
    require(card["vram_mib"] % 256 == 0, "VRAM rounding")
    number(card["device_gbps"], 100000, 2, "device_gbps")
    number(card["fp32_tflops"], 10000, 2, "fp32_tflops")
    if card["copy_gbps"] is not None or card["mapped_gbps"] is not None:
        for key in ("copy_gbps", "mapped_gbps"):
            number(card[key], 10000, 2, key)


def check_case(row):
    fields(row, "input_tokens output_tokens cached_tokens prompt_ms decode_ms total_ms ttft_ms passed")
    integer(row["input_tokens"], 1, CONDITIONS["context"] - 128, "input_tokens")
    integer(row["cached_tokens"], 0, row["input_tokens"] - 1, "cached_tokens")
    integer(row["output_tokens"], 2, 128, "output_tokens")
    require(type(row["passed"]) is bool, "passed")
    check_timing(row)


def check_timing(row):
    for key in ("prompt_ms", "decode_ms", "total_ms", "ttft_ms"):
        number(row[key], 3600000, 3, key)
    # The first token ends prefill. Decode starts there, and total also includes server overhead.
    require(row["prompt_ms"] <= row["ttft_ms"] + .003 and
            row["ttft_ms"] + row["decode_ms"] <= row["total_ms"] + .003, "timing")


def check_benchmark(bench, cards):
    fields(bench, "suite model weights precision kv context ram_mib pinned_mib grants_mib layers "
                  "window mtp lookup resident cases")
    for key, expected in CONDITIONS.items():
        require(type(bench[key]) is type(expected) and bench[key] == expected, key)
    integer(bench["ram_mib"], 257, 1 << 24, "ram_mib")
    integer(bench["pinned_mib"], 1, bench["ram_mib"], "pinned_mib")
    integer(bench["window"], 1, 4096, "window")
    integer(bench["mtp"], 0, 4, "mtp")
    integer(bench["lookup"], 0, 30, "lookup")
    require(max(bench["mtp"], bench["lookup"]) < bench["window"], "verification window")
    integer(bench["resident"], 0, 40, "resident")
    for key in ("grants_mib", "layers"):
        require(type(bench[key]) is list and len(bench[key]) == len(cards), key)
    for card, grant, depth in zip(cards, bench["grants_mib"], bench["layers"]):
        integer(grant, 1, card["vram_mib"] + 128, "grants_mib")
        integer(depth, 1, 40, "layers")
    require(sum(bench["layers"]) == 40, "layer sum")
    require(type(bench["cases"]) is list and len(bench["cases"]) == 2, "cases")
    for row, expected in zip(bench["cases"], INPUT_TOKENS, strict=True):
        check_case(row)
        require(row["input_tokens"] == expected, "suite input length")


# A trial describes a change relative to the local default. No recipe, file,
# case ID or private input/output hash is part of the public protocol.
_pressure = ("resident", "mapped", "ram", "disk")
_panels = ("one", "few", "many", "unknown")
_bands = "flops_per_byte bus_ratio map_ratio relative_compute relative_memory prefill_share " \
         "acceptance upload_share deep_share headroom"
CONTEXT = dict(family=("qwen4", "flash", "bonsai2", "bonsai27"), math=("strict", "guarded", "staged"),
               pressure=_pressure, pressure_after=_pressure, first=("primary", "helper"),
               panels=_panels, follow_panels=_panels, draft=("native", "external"),
               baseline_mtp=("off", "one", "fixed", "adaptive", "cost", "unknown"),
               projection=("less", "same", "low", "mid", "high", "unknown"),
               **dict.fromkeys(_bands.split(), ("low", "mid", "high", "unknown")))
ACTIONS = dict(window=("narrower", "wider"), slice=("smaller", "larger"), lookup=("less", "more"),
               split=("earlier", "later"), cache=("off", "auto"), sgemm=("off", "on"),
               batch=("off", "decode", "verify"), mtp=("0", "1", "2", "auto", "cost"),
               codec=("baseline", "residency", "representation", "joint", "phase", "adaptive", "mapped", "elastic"))


def check_pair(report):
    fields(report, "format kind workload sm context action matched base_batches cases")
    integer(report["base_batches"], 0, 1 << 21, "verification batches")
    require(report["workload"] == "http-followup-v2" and report["matched"] is True, "matched two-turn trial")
    cards, context, action = report["sm"], report["context"], report["action"]
    require(type(cards) is list and 1 <= len(cards) <= 2, "device count")
    for sm in cards:
        integer(sm, 50, 199, "sm")
    require(type(context) is dict and context.keys() == CONTEXT.keys() and
            all(v in CONTEXT[k] for k, v in context.items()), "trial context")
    require(type(action) is dict and action and all(v in ACTIONS.get(k, ()) for k, v in action.items()), "action")
    require(len(cards) == 2 or context["first"] == "primary" and "split" not in action, "single device")
    cases = report["cases"]
    require(type(cases) is list and len(cases) == 2, "two turns")
    for row in cases:
        fields(row, "input_tokens output_tokens cached_tokens base candidate")
        integer(row["input_tokens"], 1, 1 << 22, "input_tokens")
        integer(row["cached_tokens"], 0, row["input_tokens"] - 1, "cached_tokens")
        integer(row["output_tokens"], 2, 1 << 20, "output_tokens")
        for side in ("base", "candidate"):
            fields(row[side], "prompt_ms decode_ms total_ms ttft_ms")
            check_timing(row[side])
    fresh, follow = cases
    require(not fresh["cached_tokens"] and follow["cached_tokens"] >=
            fresh["input_tokens"] + fresh["output_tokens"] - 1, "continuous history")


OP_CONTRACTS = dict(hc="hc-packed4-f32-v1", q8="q8x4-digits3-v1")
OP_REFERENCE = dict(hc=0, q8=5)


def check_operator(report):
    fields(report, "format kind sm capture op contract m n k retained graph layers rounds exact candidates")
    require(report["capture"] in ("weight-slice-v1", "prompt-v1"), "operator capture")
    require(report["op"] in ("hc", "q8") and report["contract"] == OP_CONTRACTS[report["op"]], "contract")
    integer(report["sm"], 50, 199, "sm")
    for key in ("m", "n", "k"):
        integer(report[key], 1, 65536, key)
    hc = report["op"] == "hc"
    require(type(report["retained"]) is bool and report["graph"] is hc and report["exact"] is True, "execution")
    if hc:
        require(report["m"] == 260 and report["n"] in (2, 3) and report["k"] == 8192
                and not report["retained"], "HC shape")
    else:
        require(report["k"] == 2048 and 1024 <= report["n"] <= 4096, "Q8 shape")
    layers, rounds, candidates = report["layers"], report["rounds"], report["candidates"]
    integer(rounds, 3, 101, "rounds")
    require(rounds % 2 == 1, "odd round count")
    require(type(layers) is list and 1 <= len(layers) <= 40, "layers")
    for layer in layers:
        integer(layer, 0, 39 if hc else 15, "layer")
        if not hc:
            require(report["m"] == (8192 if layer % 4 == 3 else 12288), "Q8 layer width")
    require(layers == sorted(set(layers)), "layer order")
    require(type(candidates) is list and 2 <= len(candidates) <= 5, "candidates")
    ids = []
    for item in candidates:
        fields(item, "id us")
        integer(item["id"], 0 if hc else 1, 3 if hc else 5, "candidate")
        ids.append(item["id"])
        require(type(item["us"]) is list and len(item["us"]) == len(layers), "sampled layers")
        for times in item["us"]:
            require(type(times) is list and len(times) == rounds, "sample count")
            for t in times:
                number(t, 1_000_000, 3, "microseconds")
    require(ids == sorted(set(ids)) and OP_REFERENCE[report["op"]] in ids, "reference candidate")
    if not hc:
        allowed = (2, 3, 4, 5) if report["n"] % 64 else (1, 5)
        require(all(i in allowed for i in ids), "Q8 tile candidates")


def validate(report):
    if type(report) is dict and report.get("format") == EXPERIMENT:
        require(report.get("kind") in ("paired", "operator"), "experiment")
        (check_pair if report["kind"] == "paired" else check_operator)(report)
        return report
    require(type(report) is dict and report.get("kind") in ("hardware", "benchmark"), "kind")
    benchmark = report["kind"] == "benchmark"
    fields(report, "format kind engine platform cores gpus" + (" benchmark" if benchmark else ""))
    require(report["format"] == FORMAT and report["engine"] in (ENGINE, "0.1.0-preview.6", LEGACY_ENGINE), "version")
    require(report["platform"] in ("windows", "linux"), "platform")
    integer(report["cores"], 1, 1024, "cores")
    cards = report["gpus"]
    require(type(cards) is list and 1 <= len(cards) <= 4, "gpus")
    for card in cards:
        check_gpu(card)
    if benchmark:
        check_benchmark(report["benchmark"], cards)
    return report


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate key")
    return obj


def loads(text):
    require(isinstance(text, str) and len(text) <= 16384, "JSON size")
    try:
        return validate(json.loads(text, object_pairs_hook=unique,
                                   parse_constant=lambda _: require(False, "non-finite number")))
    except RecursionError as exc:
        raise ValueError("invalid observation: JSON nesting") from exc


def normalized(value):
    # Browsers encode integral numbers such as 1252.0 as 1252. Give them the same record ID.
    if isinstance(value, dict):
        return {k: normalized(v) for k, v in value.items()}
    if isinstance(value, list):
        return [normalized(v) for v in value]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def canonical(report):
    return json.dumps(normalized(validate(report)), sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(report):
    return hashlib.sha256(canonical(report).encode("utf-8")).hexdigest()


def metrics(report):
    if validate(report)["kind"] == "hardware":
        return None
    if report["kind"] == "paired":
        base, trial = (sum(c[side]["total_ms"] for c in report["cases"]) for side in ("base", "candidate"))
        return dict(base_ms=round(base, 3), candidate_ms=round(trial, 3), saved_pct=round(100*(1-trial/base), 2))
    if report["kind"] == "operator":
        # Equal weight per layer. Recompute from paired rounds, never accept a supplied winner.
        times = {c["id"]: sum(map(median, c["us"])) / len(c["us"]) for c in report["candidates"]}
        ref = OP_REFERENCE[report["op"]]
        best = min(times, key=lambda i: (times[i], i != ref))
        return dict(reference=ref, fastest=best, base_us=round(times[ref], 3), fastest_us=round(times[best], 3),
                    saved_pct=round(100*(1-times[best]/times[ref]), 2))
    rows = report["benchmark"]["cases"]
    fresh = sum(r["input_tokens"] - r["cached_tokens"] for r in rows)
    generated = sum(r["output_tokens"] - 1 for r in rows)
    return dict(prefill=round(1000 * fresh / sum(r["prompt_ms"] for r in rows), 2),
                decode=round(1000 * generated / sum(r["decode_ms"] for r in rows), 2),
                total_ms=round(sum(r["total_ms"] for r in rows), 3),
                ttft_ms=round(sum(r["ttft_ms"] for r in rows) / len(rows), 3),
                passed=sum(r["passed"] for r in rows))
