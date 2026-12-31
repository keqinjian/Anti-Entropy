"""Closed, anonymous measurement fields shared by Studio and the Observatory."""
import hashlib
import json
import re


FORMAT = "ae-observation-v1"
ENGINE = "0.1.0-preview.5"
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


def validate(report):
    require(type(report) is dict and report.get("kind") in ("hardware", "benchmark"), "kind")
    benchmark = report["kind"] == "benchmark"
    fields(report, "format kind engine platform cores gpus" + (" benchmark" if benchmark else ""))
    require(report["format"] == FORMAT and report["engine"] == ENGINE, "version")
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
    rows = report["benchmark"]["cases"]
    fresh = sum(r["input_tokens"] - r["cached_tokens"] for r in rows)
    generated = sum(r["output_tokens"] - 1 for r in rows)
    return dict(prefill=round(1000 * fresh / sum(r["prompt_ms"] for r in rows), 2),
                decode=round(1000 * generated / sum(r["decode_ms"] for r in rows), 2),
                total_ms=round(sum(r["total_ms"] for r in rows), 3),
                ttft_ms=round(sum(r["ttft_ms"] for r in rows) / len(rows), 3),
                passed=sum(r["passed"] for r in rows))
