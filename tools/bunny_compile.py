"""Build the HC specialization in a trusted Release tree, then compare it with
the fastest prebuilt paths in a bench_ops.py --bunny receipt. Without a measured
loading surcharge, a positive saving gives only a lower bound on payback groups.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tools/bunny_local/hc.cuh"
KERNEL = ROOT / "src/codec/hc_packed.cuh"
DEPTHS = (4, 8)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe():
    return dict(schema="ae.bunny.local-hc/1", op="hc", candidate=3, unroll_choices=DEPTHS,
                rows=260, cols=8192, tokens=[2, 3], layout="Q8_0+norm4_packed",
                contract="bitwise FP32, original FMA order", shared_bytes=18432,
                scratch_bytes=0, template_sha256=digest(TEMPLATE) if TEMPLATE.is_file() else None,
                kernel_sha256=digest(KERNEL) if KERNEL.is_file() else None)


def build(directory, unroll):
    record = dict(**describe(), unroll=unroll, status="prebuilt")
    cmake = shutil.which("cmake")
    if not (TEMPLATE.is_file() and KERNEL.is_file() and cmake and shutil.which("nvcc")):
        return dict(record, reason="development template, CMake or nvcc unavailable")

    cache = directory / "CMakeCache.txt"
    if not cache.is_file():
        return dict(record, reason="configure a Release build first")
    settings = {}
    # MSVC can add local-codepage strings to an otherwise UTF-8 CMake cache.
    for line in cache.read_bytes().splitlines():
        key, sep, value = line.partition(b"=")
        if not sep or key.startswith((b"#", b"//")):
            continue
        try:
            text = value.decode("utf-8")
        except UnicodeDecodeError:
            text = value.decode("mbcs" if sys.platform == "win32" else "utf-8", errors="replace")
        settings[key.partition(b":")[0].decode("ascii", errors="replace")] = text
    if not ROOT.samefile(settings["CMAKE_HOME_DIRECTORY"]):
        raise ValueError("use the build directory configured for this checkout")
    if any(settings.get(k) != "ON" for k in ("AE_CUDA", "AE_CUBLAS", "BUILD_TESTING")):
        return dict(record, reason="requires AE_CUDA, AE_CUBLAS and BUILD_TESTING")
    if settings.get("CMAKE_BUILD_TYPE") != "Release" and not settings.get("CMAKE_CONFIGURATION_TYPES"):
        return dict(record, reason="requires Release configuration")

    target = f"ae_bunny_hc{unroll}"
    folder = directory / f"bunny_local/Release/hc{unroll}"
    ext = ".exe" if sys.platform == "win32" else ""
    binaries = {name: folder / (name + ext) for name in ("ae", "ae_opbench")}
    previous = {name: path.stat().st_mtime_ns for name, path in binaries.items() if path.exists()}
    start = time.perf_counter()
    subprocess.run([cmake, "--build", directory, "--config", "Release", "--target", target,
                    "--parallel", "1"], stdout=sys.stderr, check=True)
    elapsed = time.perf_counter() - start
    cached = all(previous.get(name) == path.stat().st_mtime_ns for name, path in binaries.items())
    artifacts = {}
    for name, path in binaries.items():
        item = dict(file=str(path.relative_to(directory)), bytes=path.stat().st_size, sha256=digest(path))
        baseline = directory / ("Release" if settings.get("CMAKE_CONFIGURATION_TYPES") else "") / path.name
        if baseline.is_file():
            item["extra_bytes"] = item["bytes"] - baseline.stat().st_size
        artifacts[name] = item
    return dict(record, status="built", architectures=settings["CMAKE_CUDA_ARCHITECTURES"],
                build_seconds=elapsed, cached=cached, artifacts=artifacts)


def compare(build, bench, calls, load_ms):
    if build["status"] != "built" or build["cached"]:
        raise ValueError("supply the original uncached build receipt")
    if (bench["binary_sha256"] != build["artifacts"]["ae_opbench"]["sha256"]
            or bench["binding"].split("/")[-2] != str(build["unroll"])):
        raise ValueError("calibration does not match the specialized benchmark")
    if min(calls) < 0 or not sum(calls) or (load_ms is not None and not 0 <= load_ms < math.inf):
        raise ValueError("expected measured nonnegative call counts and load cost")
    rows = []
    for n, count in zip((2, 3), calls):
        if not count:
            continue
        choice, = [r for r in bench["choices"] if r["op"] == "hc" and r["n"] == n]
        local, best = choice["local_us"], choice["best_prebuilt_us"]
        if not local:
            raise ValueError(f"no exact local HC measurement for n={n}")
        # The noise threshold can keep a slightly slower prebuilt default.
        # Charge that difference against the measured table as well.
        selected = choice["median_us"]
        rows.append(dict(n=n, calls=count, static_us=choice["static_us"], best_prebuilt_us=best,
                         local_us=local, selected=choice["path"], selected_us=selected,
                         forced_saved_ms=(best - local) * count / 1000,
                         selected_saved_ms=(best - selected) * count / 1000))
    saved = sum(r["selected_saved_ms"] for r in rows)
    cost = (build["build_seconds"] + bench["calibration_seconds"]) * 1000
    result = dict(schema="ae.bunny.local-hc.cost/1", binding=bench["binding"], rows=rows,
                  build=build, calibration_seconds=bench["calibration_seconds"],
                  extra_load_ms=load_ms, selected_saved_ms=saved,
                  forced_saved_ms=sum(r["forced_saved_ms"] for r in rows))
    if saved > 0 and load_ms is None:
        result["minimum_groups"] = math.ceil(cost / saved)
    else:
        result["payback_groups"] = math.ceil((cost + (load_ms or 0)) / saved) if saved > 0 else None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--describe", action="store_true")
    mode.add_argument("--build", type=Path, help="configured developer build directory")
    mode.add_argument("--compare", type=Path, nargs=2, metavar=("BUILD_JSON", "BENCH_JSON"))
    p.add_argument("--unroll", type=int, choices=DEPTHS, default=8)
    p.add_argument("--calls", type=int, nargs=2, metavar=("HC2", "HC3"), help="calls per task group")
    p.add_argument("--extra-load-ms", type=float, help="one-time measured loading overhead")
    p.add_argument("--out", type=Path, help="write a new JSON receipt")
    a = p.parse_args()
    if a.compare:
        if not a.calls:
            p.error("--compare needs --calls")
        receipts = [json.loads(path.read_text(encoding="utf-8")) for path in a.compare]
        result = compare(*receipts, a.calls, a.extra_load_ms)
    else:
        result = build(a.build, a.unroll) if a.build else describe()
    data = json.dumps(result, indent=2, allow_nan=False)
    if a.out:
        with a.out.open("x", encoding="utf-8") as f:
            print(data, file=f)
    print(data)


if __name__ == "__main__":
    main()
