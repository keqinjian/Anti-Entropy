"""Build the HC specialization in a trusted Release tree, then compare it with
the fastest prebuilt paths in a bench_ops.py --bunny receipt. Without a measured
loading surcharge, a positive saving gives only a lower bound on payback groups.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tools/bunny_local/hc.cuh"
KERNEL = ROOT / "src/codec/hc_packed.cuh"
DEPTHS = (4, 8)
VOLTA_KITS = ("CUDA_PATH_V12_9", "CUDA_PATH_V12_8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe():
    return dict(schema="ae.bunny.local-hc/1", op="hc", candidate=3, unroll_choices=DEPTHS,
                rows=260, cols=8192, tokens=[2, 3], layout="Q8_0+norm4_packed",
                contract="bitwise FP32, original FMA order", shared_bytes=18432,
                scratch_bytes=0, template_sha256=digest(TEMPLATE) if TEMPLATE.is_file() else None,
                kernel_sha256=digest(KERNEL) if KERNEL.is_file() else None)


def settings_for(directory):
    cache = directory / "CMakeCache.txt"
    if not cache.is_file():
        return {}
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
    return settings


def cuda_for_sm(nvcc, sm, env, execute):
    """Probe offline targets only after the user has requested a build."""
    candidates = [nvcc]
    if sm == 70 and not env.get("CUDACXX"):
        for key in VOLTA_KITS:
            if env.get(key):
                alt = Path(env[key])/"bin"/nvcc.name
                if alt.is_file() and alt not in candidates:
                    candidates.append(alt)
    target = f"sm_{sm}"
    for compiler in candidates:
        result = execute([compiler, "--list-gpu-code"], env=env, capture_output=True,
                         encoding="utf8", errors="replace")
        if not result.returncode and target in result.stdout.split():
            return compiler
    hint = "请改用 CUDA 12.8 或 12.9" if sm == 70 else "请换用支持该显卡的 CUDA Toolkit"
    raise ValueError(f"nvcc --list-gpu-code 未确认支持 {target}。{hint}，通过 CUDACXX 指定 nvcc 路径。已保留快速标定结果。")


def toolchain(engine, directory=None, env=None, *, sm=None, execute=None):
    """A configured tree is a read-only hint. Discovery runs no subprocesses."""
    if not (TEMPLATE.is_file() and KERNEL.is_file() and (ROOT/"CMakeLists.txt").is_file()):
        raise ValueError("请在同版本源码目录使用本机专编，预编译包可直接做快速算子标定。")
    env = os.environ if env is None else env
    folder = Path(engine).absolute().parent
    trees = [Path(directory)] if directory else [folder, folder.parent, ROOT/"out/cuda"]
    cached = {}
    for tree in trees:
        seed = settings_for(tree)
        source = Path(seed.get("CMAKE_HOME_DIRECTORY", ""))
        if seed and source.is_dir() and ROOT.samefile(source):
            cached = seed
            break
    deps = Path(env.get("AE_DEPS") or cached.get("AE_DEPS") or ROOT/".local/deps")
    if not deps.is_absolute():
        raise ValueError("请将 AE_DEPS 指向已安装依赖的绝对路径。")
    missing = [f for f in ("cpp-httplib/httplib.h", "nlohmann/json.hpp") if not (deps/f).is_file()]
    dirs = []
    setup = None
    if os.name == "nt":
        # Prefer the kit associated with a working CMake tree. Also support
        # clean Studio launches outside an x64 Native Tools terminal.
        cl = shutil.which("cl", path=env.get("PATH"))
        ready = cl and env.get("INCLUDE") and env.get("LIB")
        compiler = Path(cl if ready else cached.get("CMAKE_CXX_COMPILER", ""))
        vc = next((p for p in compiler.parents if p.name.upper() == "VC"), None)
        locations = [vc] if vc else []
        for base in ("PROGRAMFILES", "PROGRAMFILES(X86)"):
            if base in env:
                root = Path(env[base])
                dirs.append(root/"CMake/bin")
                locations.extend((root/"Microsoft Visual Studio").glob("*/*/VC"))
        for vc in locations:
            path = vc/"Auxiliary/Build/vcvars64.bat"
            if path.is_file():
                setup = None if ready else path
                bundled = vc.parent/"Common7/IDE/CommonExtensions/Microsoft/CMake"
                dirs += [bundled/"CMake/bin", bundled/"Ninja"]
                break
        if not (setup or ready):
            missing.append("MSVC x64 与 Windows SDK")
    if env.get("CUDA_PATH"):
        dirs.append(Path(env["CUDA_PATH"])/"bin")
    # A custom Windows install can register a version without a default
    # CUDA_PATH or PATH entry. Prefer the user's normal lookup first.
    fallback = [str(Path(env[k])/"bin") for k in VOLTA_KITS if env.get(k)]
    path = os.pathsep.join([*(str(p) for p in dirs), env.get("PATH", ""), *fallback])

    def executable(name, hint):
        if hint and Path(hint).is_file():
            return Path(hint)
        found = shutil.which(name, path=path)
        if not found:
            missing.append(name)
        return found

    cmake = executable("cmake", cached.get("CMAKE_COMMAND"))
    nvcc = executable(env.get("CUDACXX") or "nvcc", env.get("CUDACXX") or cached.get("CMAKE_CUDA_COMPILER"))
    ninja = executable("ninja", cached.get("CMAKE_MAKE_PROGRAM") if cached.get("CMAKE_GENERATOR")=="Ninja" else None)
    if missing:
        raise ValueError("本机专编缺少 " + "、".join(missing) + "。可先用预编译内核做快速标定。")
    if sm is not None:
        nvcc = cuda_for_sm(Path(nvcc), sm, env, execute)
    return dict(cmake=Path(cmake), nvcc=Path(nvcc), ninja=Path(ninja), deps=deps, setup=setup,
                source=Path(cached.get("CMAKE_HOME_DIRECTORY", ROOT)))


def configure(config, directory, sm, env, execute, log):
    """Create an isolated Release tree. No fetches and no source edits."""
    env = env.copy()
    if config["setup"]:
        # vcvars updates the child environment only. Never log its contents.
        # cmd.exe does not accept list2cmdline's backslash-escaped quotes.
        result = execute('cmd.exe /d /u /s /c "call "%AE_VCVARS%" >nul && set"',
                         executable=env["COMSPEC"], env=dict(env, AE_VCVARS=str(config["setup"])), stdout=subprocess.PIPE,
                         stderr=log, encoding="utf-16le", errors="replace", check=True)
        for line in result.stdout.splitlines():
            key, _, value = line.partition("=")
            if key.upper() in ("PATH", "INCLUDE", "LIB", "LIBPATH", "VCTOOLSINSTALLDIR",
                               "WINDOWSSDKDIR", "WINDOWSSDKVERSION"):
                env[key.upper()] = value
    nvcc = config["nvcc"]
    if os.name == "nt":
        env.update(CUDA_PATH=str(nvcc.parent.parent), CUDACXX=str(nvcc))
    bins = [nvcc.parent, nvcc.parent/"x64", config["ninja"].parent]
    env["PATH"] = os.pathsep.join([*map(str, bins), env["PATH"]])
    execute([config["cmake"], "-S", config["source"], "-B", directory, "-G", "Ninja",
             "-DAE_SERVER=ON", "-DAE_CUDA=ON", "-DAE_CUBLAS=ON", "-DBUILD_TESTING=ON",
             "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CUDA_ARCHITECTURES={sm}",
             f"-DCMAKE_CUDA_COMPILER={config['nvcc']}", f"-DCMAKE_MAKE_PROGRAM={config['ninja']}",
             f"-DAE_DEPS={config['deps']}"], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    return env


def build(directory, unroll, *, jobs=1, execute=subprocess.run, env=None, log=sys.stderr):
    record = dict(**describe(), unroll=unroll, status="prebuilt")
    settings = settings_for(directory)
    if not settings:
        return dict(record, reason="configure a Release build first")
    cmake = settings.get("CMAKE_COMMAND") or shutil.which("cmake")
    if not (TEMPLATE.is_file() and KERNEL.is_file() and cmake and settings.get("CMAKE_CUDA_COMPILER")):
        return dict(record, reason="development template, CMake or nvcc unavailable")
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
    execute([cmake, "--build", directory, "--config", "Release", "--target", target,
             "--parallel", str(jobs)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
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
