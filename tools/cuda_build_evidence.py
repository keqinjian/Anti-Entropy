"""Build and inspect CUDA artifacts offline in a fresh Linux/Ninja directory.

No GPU, model, download, or installation is involved. Output is a JSON
receipt only after compilation and per-object image inspection succeed;
local logs and generated artifacts remain in the requested work directory.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import time

try:
    from . import cuda_images
except ImportError:  # Direct invocation from the source checkout.
    import cuda_images


SCHEMA = "ae.cuda.build-evidence/1"
ROOT = Path(__file__).resolve().parents[1]
SM = re.compile(r"[0-9]{2,3}")
# Match error language, not the nvcc command (which itself contains e.g.
# -forward-unknown-to-host-compiler and unsupported requested SM strings).
TARGET_REFERENCE = r"(?P<reference>(?:sm_?|compute_)(?P<targets>[0-9]{2,3}(?:/[0-9]{2,3})*))\b"
NVCC_REJECTION = re.compile(r"\bnvcc\s+(?:fatal|error)\s*:\s*"
                            r"(?P<reason>Unsupported|Unknown)\s+(?:gpu\s+|CUDA\s+)?"
                            r"(?:architectures?|targets?)\s+['\"]?" + TARGET_REFERENCE, re.I)
PROJECT_REJECTION = re.compile(r"\(" + TARGET_REFERENCE + r"\)\s+requires CUDA Toolkit[^;]*;"
                               r"[^\n]*?\b(?P<reason>removed|not supported)\b", re.I)


def capture(argv):
    return subprocess.run([str(arg) for arg in argv], check=True, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", timeout=30).stdout.strip()


def run_logged(argv, log, timeout):
    """Terminate the build process group, not just CMake, on timeout."""
    with log.open("wb") as stream:
        process = subprocess.Popen([str(arg) for arg in argv], stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise


def advertised_targets(output):
    return sorted(set(re.findall(r"^\s*sm_(\d{2,3})\s*$", output, re.MULTILINE)), key=int)


def configure(source, build, toolkit, cmake, ninja, cxx, sms, icu_include, icu_uc_library):
    argv = [cmake, "-S", source, "-B", build, "-G", "Ninja",
            f"-DCMAKE_MAKE_PROGRAM={ninja}", f"-DCMAKE_CXX_COMPILER={cxx}",
            f"-DCMAKE_CUDA_COMPILER={toolkit / 'bin/nvcc'}",
            f"-DCMAKE_CUDA_HOST_COMPILER={cxx}", f"-DCUDAToolkit_ROOT={toolkit}",
            f"-DCMAKE_CUDA_ARCHITECTURES={';'.join(sms)}",
            "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
            "-DBUILD_TESTING=OFF", "-DAE_CUDA=ON", "-DAE_CUBLAS=OFF",
            "-DAE_SERVER=OFF", "-DAE_DS41=OFF", "-DAE_DESKTOP=OFF", "-DAE_HTTP_TESTS=OFF",
            "-DAE_DFLASH_PROBE=OFF", "-DAE_DFLASH_CUDA=OFF"]
    if icu_include:
        argv.append(f"-DICU_INCLUDE_DIR={icu_include.resolve(strict=True)}")
    if icu_uc_library:
        argv.append(f"-DICU_UC_LIBRARY_RELEASE={icu_uc_library.resolve(strict=True)}")
    return argv


def relative_path(path, parent):
    return path.resolve().relative_to(parent.resolve()).as_posix()


def compiled_objects(db, source, build):
    """Enumerate every .cu entry, not only the object files that happen to exist."""
    entries = json.loads(db.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("compile_commands.json must be an array")
    objects = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("directory"), str) or not isinstance(entry.get("file"), str):
            raise ValueError("Malformed compilation database entry")
        directory = Path(entry["directory"])
        if not directory.is_absolute():
            raise ValueError("Compilation database directory must be absolute")
        input_path = directory / entry["file"]
        if input_path.suffix.lower() != ".cu":
            continue
        if not isinstance(entry.get("output"), str) or not entry["output"]:
            raise ValueError(f"No output member for CUDA source {input_path.name}; use CMake/Ninja with output entries")
        output = directory / entry["output"]
        name = relative_path(output, build)
        if name in objects:
            raise ValueError(f"Duplicate CUDA object {name}")
        objects[name] = relative_path(input_path, source)
    if not objects:
        raise ValueError("No CUDA objects in compilation database")
    return objects


def remaining_time(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Build evidence deadline exceeded")
    return remaining


def verify(source, build, tool, sms, deadline):
    objects = compiled_objects(build / "compile_commands.json", source, build)

    def run(argv, **kwargs):
        kwargs["timeout"] = min(kwargs["timeout"], remaining_time(deadline))
        return subprocess.run(argv, **kwargs)

    def inspect(name):
        row = cuda_images.inspect(build / name, str(tool), sms, ptx=True, run=run)
        remaining_time(deadline)  # Do not accept a receipt completed after file hashing exceeds the budget.
        return row

    rows = []
    for name, input_path in sorted(objects.items()):
        row = inspect(name)
        row.update(artifact=name, source=input_path)
        rows.append(row)
    binaries = [inspect(name) for name in ("ae", "ae_calibrate")]
    return rows, binaries


def rejected_architecture(log, sm):
    """Distinguish a rejected target from failures such as missing dependencies."""
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        for pattern in (NVCC_REJECTION, PROJECT_REJECTION):
            match = pattern.search(line)
            if match and sm in match["targets"].split("/"):
                # Keep raw diagnostics in local logs; do not disclose incidental local paths.
                return f"{match['reference']}: {match['reason']}"
    raise ValueError(f"No target-specific rejection for sm_{sm}; see {log}")


def executable(name):
    path = shutil.which(name)
    if path is None:
        raise ValueError(f"Executable not found: {name}")
    return Path(path).resolve()


def source_state(source):
    revision = capture(["git", "-C", source, "rev-parse", "HEAD"])
    status = capture(["git", "-C", source, "status", "--porcelain", "--untracked-files=all"])
    # A clean, tracked checkout is required for a precise and shareable provenance.
    if status:
        raise ValueError("Source checkout must be clean; commit changes locally before collecting evidence")
    return dict(commit=revision, dirty=False)


def evidence(args):
    source = ROOT
    toolkit = args.cuda_root.resolve(strict=True)
    cmake, ninja, cxx = (executable(name) for name in ("cmake", "ninja", args.cxx))
    nvcc = toolkit / "bin/nvcc"
    dumper = toolkit / "bin/cuobjdump"
    tools = dict(nvcc=capture([nvcc, "--version"]), cuobjdump=capture([dumper, "--version"]),
                 cmake=capture([cmake, "--version"]).splitlines()[0],
                 ninja=capture([ninja, "--version"]), cxx=capture([cxx, "--version"]).splitlines()[0])
    available = advertised_targets(capture([nvcc, "--list-gpu-code"]))
    if not available:
        raise ValueError("Compiler did not enumerate generic SM targets")
    sms = sorted(set(args.sm), key=int)
    if set(sms) - set(available):
        raise ValueError("Requested build SM not advertised by nvcc: " + ", ".join(sorted(set(sms) - set(available))))
    if args.reject_sm in available:
        raise ValueError(f"sm_{args.reject_sm} is supported by this compiler; choose an unsupported target")
    # No existing build directory: stale objects and CMake cache cannot count as evidence.
    work = args.work_dir.resolve()
    if work.is_relative_to(source) or source.is_relative_to(work):
        raise ValueError("Work directory must be outside the source checkout")
    origin = source_state(source)
    work.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + args.timeout

    def execute(argv, log):
        return run_logged(argv, work / log, remaining_time(deadline))

    build = work / "build"
    configure_args = configure(source, build, toolkit, cmake, ninja, cxx, sms, args.icu_include, args.icu_uc_library)
    if execute(configure_args, "configure.log"):
        raise ValueError(f"CMake configuration failed; see {work / 'configure.log'}")
    if execute([cmake, "--build", build, "--target", "ae", "ae_calibrate", "--parallel", args.jobs], "build.log"):
        raise ValueError(f"CUDA build failed; see {work / 'build.log'}")
    rejected = work / "reject"
    if execute(configure(source, rejected, toolkit, cmake, ninja, cxx, [args.reject_sm], args.icu_include, args.icu_uc_library), "reject.log") == 0:
        raise ValueError(f"Unexpected configure success for unsupported sm_{args.reject_sm}")
    diagnostic = rejected_architecture(work / "reject.log", args.reject_sm)
    objects, binaries = verify(source, build, dumper, sms, deadline)
    final_origin = source_state(source)
    remaining_time(deadline)
    if origin != final_origin:
        raise ValueError("Source checkout state changed during build")
    libc, libc_version = platform.libc_ver()
    return dict(schema=SCHEMA, source=origin, platform=dict(system=platform.system(), machine=platform.machine(),
                                                          libc=libc, libc_version=libc_version),
                tools=tools, toolkit_note=args.toolchain_note, nvcc_advertised_sm=available, requested_sm=sms, require_ptx=True,
                configuration=dict(generator="Ninja", build_type="Release", targets=["ae", "ae_calibrate"],
                                   cublas=False, server=False, ds41=False, desktop=False, tests=False, http_tests=False,
                                   dflash_probe=False, dflash_cuda=False),
                jobs=args.jobs, timeout_seconds=args.timeout, elapsed_seconds=round(time.monotonic() - started, 3),
                rejected_target=dict(sm=args.reject_sm, diagnostic=diagnostic),
                objects=objects, executables=binaries, gpu_execution=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda-root", type=Path, required=True, help="matching nvcc/cuobjdump and toolkit root")
    parser.add_argument("--work-dir", type=Path, required=True, help="new directory for build and logs; never reused")
    parser.add_argument("--sm", required=True, action="append", help="generic numeric SM, repeat for each target")
    parser.add_argument("--reject-sm", default="999", help="SM intentionally unsupported by this nvcc (default: 999)")
    parser.add_argument("--cxx", default="c++", help="host C++ compiler")
    parser.add_argument("--icu-include", type=Path, help="optional ICU include directory")
    parser.add_argument("--icu-uc-library", type=Path, help="optional ICU uc library file")
    parser.add_argument("--toolchain-note", help="optional operator-supplied note, e.g. local SDK compatibility workaround")
    parser.add_argument("--jobs", type=int, default=2, help="parallel build jobs (default: 2)")
    parser.add_argument("--timeout", type=int, default=3600, help="total CMake and image-verification time budget in seconds (default: 3600)")
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("this build evidence harness requires Linux and Ninja")
    if any(not SM.fullmatch(sm) for sm in [*args.sm, args.reject_sm]):
        parser.error("SM must be generic and numeric (e.g. 120)")
    if args.jobs < 1 or args.timeout < 1:
        parser.error("--jobs and --timeout must be positive")
    try:
        result = evidence(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"CUDA build evidence failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
