"""Offline Studio diagnostics. Only allowlisted values enter the shareable report."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys

try:
    if __package__:
        from . import local_service
    else:
        import local_service
except ImportError:
    local_service = None


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "anti-entropy.doctor.v1"
TIMEOUT = 10
GPU_MODEL = re.compile(
    r"(?:NVIDIA )?(?:GeForce |Tesla |Quadro )?"
    r"(?:RTX (?:PRO )?A?\d{3,4}(?: Ti)?(?: SUPER)?(?: Laptop GPU| Ada Generation)?|"
    r"GTX \d{3,4}(?: Ti)?|[ABHLTV]\d{1,3}(?:-PCIE|-SXM[2345])?(?:-\d{1,3}GB)?)",
    re.ASCII | re.IGNORECASE)


def check(name, status, message, **details):
    return dict(name=name, status=status, message=message, **details)


def find_engine():
    name = "ae.exe" if os.name == "nt" else "ae"
    folders = [ROOT / "bin", ROOT / "out/studio", ROOT / "out/cuda"]
    if ROOT.parent.name == "doc" and ROOT.parent.parent.name == "share":
        folders.insert(0, ROOT.parents[2] / "bin")
    return next((folder / name for folder in folders if (folder / name).is_file()), folders[0] / name)


def environment():
    env = local_service.benchmark_environment()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if os.name == "nt":
        bins = []
        if env.get("CUDACXX"):
            bins.append(Path(env["CUDACXX"]).parent)
        if env.get("CUDA_PATH"):
            bins.append(Path(env["CUDA_PATH"]) / "bin")
        paths = [str(p) for folder in dict.fromkeys(bins) for p in (folder, folder / "x64")]
        env["PATH"] = os.pathsep.join([*paths, env.get("PATH", "")])
    return env


def libraries(engine, env):
    """Look up files only. Do not load third-party libraries into Python."""
    folders = [engine.parent]
    system = env.get("SYSTEMROOT") or env.get("SystemRoot")
    if system:
        folders.append(Path(system) / "System32")
    folders.extend(Path(p) for p in env.get("PATH", "").split(os.pathsep)
                   if p and not p.startswith(("\\\\", "//")))

    def locate(name):
        return next((folder for folder in folders if (folder / name).is_file()), None)

    def pair(major):
        first, second = (locate(f"{name}64_{major}.dll") for name in ("cublas", "cublasLt"))
        if not first or not second:
            return "incomplete" if first or second else "missing"
        return "present" if first == second else "mixed"

    vc = ("VCRUNTIME140.dll", "VCRUNTIME140_1.dll", "MSVCP140.dll", "MSVCP140_ATOMIC_WAIT.dll")
    cuda12, cuda13 = pair(12), pair(13)
    details = dict(cublas12=cuda12, cublas13=cuda13, missing_msvc=[dll for dll in vc if not locate(dll)])
    if cuda12 == "mixed":
        return check("libraries", "warning", "两份 cuBLAS 12 来自不同目录。请在 bin 中使用同一套运行库。", **details)
    if "present" not in (cuda12, cuda13):
        cuda11 = pair(11)
        if cuda11 != "missing":
            details["cublas11"] = cuda11
            return check("libraries", "warning",
                         "未找到成套 cuBLAS 12/13（检测到旧版 cuBLAS 11，不支持）。Windows 预览包可用 Install.cmd -InstallCuBLAS 补齐。",
                         **details)
        return check("libraries", "warning", "未找到成套 cuBLAS。Windows 预览包可用 Install.cmd -InstallCuBLAS 补齐。", **details)
    return check("libraries", "ok", "已找到成套 cuBLAS。静态链接的引擎无需额外的 MSVC 运行库。", **details)


def _is_source_checkout():
    return (ROOT / "CMakeLists.txt").is_file() and (ROOT / "src").is_dir()


def _cuda_version_from_root(root):
    version_file = root / "version.json"
    if version_file.is_file():
        try:
            with version_file.open("rb") as stream:
                raw = stream.read(65537)
            if len(raw) <= 65536:
                version = json.loads(raw).get("cuda", {}).get("version")
                if isinstance(version, str) and re.fullmatch(r"\d{1,3}\.\d{1,3}(?:\.\d{1,3})?", version):
                    return version
        except (OSError, ValueError, TypeError, AttributeError):
            pass
    if match := re.fullmatch(r"(?:v|cuda-)(\d{1,3}\.\d{1,3}(?:\.\d{1,3})?)", root.name, re.IGNORECASE):
        return match.group(1)
    return "unknown"


def _cuda_major(version):
    return int(version.split(".", 1)[0]) if version and version[0:1].isdigit() else None


def _discover_cuda_toolkit(env):
    """Match install.ps1/start-studio.ps1 candidate order without subprocesses."""
    nvcc_name = "nvcc.exe" if os.name == "nt" else "nvcc"
    search_path = env.get("PATH", "")
    explicit_cxx = env.get("CUDACXX")
    if explicit_cxx:
        if explicit_cxx.startswith(("\\\\", "//")):
            return "missing", None
        candidate = Path(explicit_cxx)
        if not candidate.is_absolute():
            resolved = shutil.which(explicit_cxx, path=search_path)
            candidate = Path(resolved) if resolved else None
        if candidate and candidate.is_file():
            return _cuda_version_from_root(candidate.parent.parent), None
        return "missing", None

    candidates = []
    for var in ("CUDA_PATH",):
        raw = env.get(var)
        if raw and not raw.startswith(("\\\\", "//")) and Path(raw).is_absolute():
            candidates.append((Path(raw) / "bin" / nvcc_name, True))
    for entry in search_path.split(os.pathsep):
        if entry and not entry.startswith(("\\\\", "//")) and Path(entry).is_absolute():
            candidates.append((Path(entry) / nvcc_name, False))
    for var in ("CUDA_PATH_V12_9", "CUDA_PATH_V12_8"):
        raw = env.get(var)
        if raw and not raw.startswith(("\\\\", "//")) and Path(raw).is_absolute():
            candidates.append((Path(raw) / "bin" / nvcc_name, True))

    seen = set()
    legacy = None
    saw_unknown = False
    saw_incomplete = False
    for nvcc, check_incomplete in candidates:
        key = os.path.normcase(os.path.abspath(str(nvcc)))
        if key in seen:
            continue
        seen.add(key)
        if not nvcc.is_file():
            if check_incomplete and (nvcc.parent.parent / "version.json").is_file():
                saw_incomplete = True
            continue
        version = _cuda_version_from_root(nvcc.parent.parent)
        major = _cuda_major(version)
        if major is None:
            saw_unknown = True
            continue
        if major >= 12:
            return version, legacy
        if legacy is None:
            legacy = version
    if legacy is not None:
        return legacy, None
    if saw_unknown:
        return "unknown", None
    if saw_incomplete:
        return "incomplete", None
    return "missing", None


def build_tools(env):
    """Filesystem-only source build readiness check. Never invoke subprocesses or leak paths."""
    search_path = env.get("PATH", "")

    def on_path(name):
        return shutil.which(name, path=search_path) is not None

    cuda_version, skipped_legacy = _discover_cuda_toolkit(env)
    tools_dir = ROOT / ".local/tools"
    cmake_glob = "cmake-*/*/bin/cmake.exe" if os.name == "nt" else "cmake-*/*/bin/cmake"
    ninja_glob = "ninja-*/ninja.exe" if os.name == "nt" else "ninja-*/ninja"
    cmake_present = on_path("cmake") or (tools_dir.is_dir() and any(p.is_file() for p in tools_dir.glob(cmake_glob)))
    ninja_present = on_path("ninja") or (tools_dir.is_dir() and any(p.is_file() for p in tools_dir.glob(ninja_glob)))
    details = dict(cuda_toolkit=cuda_version,
                   cmake="present" if cmake_present else "missing",
                   ninja="present" if ninja_present else "missing")
    if skipped_legacy is not None:
        details["skipped_legacy_cuda"] = skipped_legacy
    if os.name == "nt":
        if on_path("cl"):
            details["msvc"] = "present"
        else:
            pf86 = env.get("ProgramFiles(x86)") or env.get("PROGRAMFILES(X86)")
            vswhere = Path(pf86) / "Microsoft Visual Studio/Installer/vswhere.exe" if pf86 and not pf86.startswith(("\\\\", "//")) else None
            details["msvc"] = "vs_installer" if vswhere and vswhere.is_file() else "missing"
    major = _cuda_major(cuda_version)
    if cuda_version == "incomplete":
        message = "检测到 CUDA 目录或版本文件，但缺少 nvcc，无法用于源码构建；请重新安装 CUDA 12.0+（已验证 12.8）。"
        status = "warning"
    elif major is not None and major < 12:
        message = f"检测到旧版 CUDA {cuda_version}，源码构建最低需要 CUDA 12.0（12.0–12.7 未逐一实测，已验证 12.8）；可运行 Install.cmd -CheckOnly 查看全部缺项。"
        status = "warning"
    elif cuda_version in ("missing", "unknown") or details["cmake"] != "present" or details["ninja"] != "present" or details.get("msvc") == "missing":
        message = "源码构建工具链未就绪。Windows 可运行 Install.cmd -CheckOnly 查看缺项（libraries.missing_msvc 仅检查运行库 DLL）。"
        status = "warning"
    elif details.get("msvc") == "vs_installer":
        message = "检测到 Visual Studio 安装器，未在 PATH 中找到 cl.exe；请确认已安装 C++ 桌面开发工具。"
        status = "warning"
    elif skipped_legacy is not None:
        message = f"跳过旧版 CUDA {skipped_legacy}，检测到可用 CUDA {cuda_version}。可运行 Install.cmd 或 tools/start-studio.ps1 编译。"
        status = "ok"
    else:
        message = "未发现明显的构建工具缺项。可运行 Install.cmd 或 tools/start-studio.ps1 编译。"
        status = "ok"
    return check("build_tools", status, message, **details)


def native(engine, command, env):
    # Check again between commands. A host pause can arrive during --version.
    if any(local_service.block_reason(folder) for folder in (ROOT, *engine.parents[:3])):
        raise RuntimeError("paused")
    local_service.check_benchmark_host()
    return subprocess.run([str(engine), command], env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
                          timeout=TIMEOUT).stdout


def number(value):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError
    return value


def windows_memory():
    """Keep RAM totals available when the executable is missing or cannot load."""
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                    ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                    ("other", ctypes.c_uint64 * 5)]

    state = MemoryStatus(ctypes.sizeof(MemoryStatus))
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
        return dict(ram_mib=state.total >> 20, available_mib=state.available >> 20)
    return {}


def architecture_build(host, cards, family, sms, rebuild):
    """Configured architecture coverage, not proof of CUDA execution.

    Only expose numeric targets (or documented CMake selectors), never raw
    strings from another executable. Old binaries lack this optional field.
    """
    targets = host.get("cuda_targets")
    if not isinstance(targets, str) or len(targets) > 256 or not re.fullmatch(
            r"(?:[0-9]{2,3}(?:a|f)?(?:-real|-virtual)?)(?:,[0-9]{2,3}(?:a|f)?(?:-real|-virtual)?)*|native|all|all-major|OFF",
            targets):
        targets = None
    matching = [card for card in cards if card["sm"] in sms]
    if not matching:
        return None
    exact = set(targets.split(",")) if targets else set()
    known = targets is not None and targets not in ("native", "all", "all-major", "OFF")
    for card in matching:
        sm = str(card["sm"])
        # PTX-only targets and architecture-specific a/f code do not prove
        # that this generic architecture's native cubin was built.
        card["native_target"] = ("configured" if sm in exact or sm + "-real" in exact else
                                 "not_listed" if known else "unknown")
    if any(card["native_target"] == "not_listed" for card in matching):
        message = (f"{family} 原生编译目标未全部显式列出，可能依赖兼容代码或 PTX 即时编译。"
                   + rebuild)
    elif any(card["native_target"] == "unknown" for card in matching):
        message = (f"检测到 {family}，但无法从当前引擎确认原生编译目标。"
                   "请核对构建配置及 cuobjdump 的 cubin 列表。")
    else:
        message = f"{family} 对应原生构建目标已配置；这不代表实卡运行或性能验收通过。"
    return dict(status="warning", message=message, targets=targets)


def blackwell_build(host, cards):
    return architecture_build(host, cards, "Blackwell", (100, 103, 120, 121),
                              "推荐 CUDA 12.8+（SM100/120）或 12.9+（SM103/121），重新构建并核对 cubin。")


def hopper_build(host, cards):
    return architecture_build(host, cards, "Hopper", (90,),
                              "推荐 CUDA 12.0+，重新构建 SM90 通用原生目标并核对 cubin。")


def pascal_build(host, cards):
    result = architecture_build(host, cards, "Pascal", (60, 61),
                                "请按 Pascal 源码构建指南重新编译并核对 cubin。")
    if result is not None:
        result["message"] += (" Pascal 仅严格矩阵模式；推荐 CUDA 12.8/12.9 显式构建，"
                              "CUDA 13 不支持该目标。")
    return result


def device_advice(host, cards, details, advice):
    for name, probe in (("blackwell_build", blackwell_build), ("hopper_build", hopper_build),
                        ("pascal_build", pascal_build)):
        if result := probe(host, cards):
            details[name] = result
            advice = dict(status="warning" if advice["status"] == "ok" else advice["status"],
                          message=advice["message"] + " " + result["message"])
    return check("devices", advice["status"], advice["message"], **details)


def inventory(raw, *, variant="q6_k_xl", model_id="qwen4-35b-a3b"):
    host = json.loads(raw)
    cards = []
    for row in host["devices"]:
        card = dict(gpu=number(row["gpu"]), sm=number(row["sm"]),
                    vram_mib=number(row["vram_bytes"]) >> 20, free_mib=None)
        if row.get("free_bytes") is not None:
            card["free_mib"] = number(row["free_bytes"]) >> 20
        if isinstance(row.get("name"), str) and GPU_MODEL.fullmatch(row["name"]):
            card["model"] = row["name"]
        cards.append(card)
    details = dict(physical_cores=number(host["physical_cores"]), ram_mib=number(host["ram_bytes"]) >> 20,
                   available_mib=number(host["available_bytes"]) >> 20, devices=cards)
    if model_id == "qwen3.8-flash-next-q8g":
        try:
            if __package__:
                from .studio_recommend import flash_readiness
            else:
                from studio_recommend import flash_readiness
        except ImportError:
            return check("devices", "warning", "未找到 Flash Next 推荐模块，请完整解压工具目录。", **details)
        advice = flash_readiness(host, host["devices"])
        return device_advice(host, cards, details, advice)
    if not cards:
        if host.get("cuda") == "cpu_build":
            return check("devices", "blocked", "当前为 CPU 构建。请使用启用 CUDA 的 Windows 预览包。", **details)
        return check("devices", "blocked", "未发现可用显卡。请检查 NVIDIA 驱动与 CUDA_VISIBLE_DEVICES 设置。", **details)
    try:
        if __package__:
            from .studio_recommend import qwen4_readiness
        else:
            from studio_recommend import qwen4_readiness
    except ImportError:
        return check("devices", "warning", "未找到本机推荐模块，请完整解压工具目录。", **details)
    advice = qwen4_readiness(host, host["devices"], variant=variant)
    return device_advice(host, cards, details, advice)


def engine_checks(engine, *, variant="q6_k_xl", model_id="qwen4-35b-a3b", explicit_ae=False):
    if local_service is None:
        yield check("engine", "blocked", "缺少主机检查模块。请完整解压工具目录，已跳过原生命令。")
        return
    engine = engine.absolute()
    env = environment()
    if os.name == "nt":
        yield libraries(engine, env)
    if not engine.is_file():
        if not explicit_ae and _is_source_checkout():
            yield check("engine", "blocked",
                        "未找到引擎。当前为源码目录，可运行 Install.cmd 或 tools/start-studio.ps1 构建；"
                        "使用预编译包时请完整解压，或用 Install.cmd -Doctor -Exe 指定程序。")
            yield build_tools(env)
        else:
            yield check("engine", "blocked", "未找到引擎。请完整解压 Windows 包，或用 Install.cmd -Doctor -Exe 指定程序。")
        return
    stage = "engine"
    try:
        version = native(engine, "--version", env).decode("utf-8").split()
        if (len(version) < 2 or version[0] != "Anti-Entropy"
                or not re.fullmatch(r"\d{1,4}\.\d{1,4}\.\d{1,4}", version[1])):
            raise ValueError
        features = [feature for feature in ("cuda", "cublas", "server") if "+" + feature in version]
        fields = dict(version=version[1], features=features)
        if "server" not in features or "cuda" not in features:
            yield check(stage, "blocked", "工作台需要带 +cuda 和 +server 的引擎。请用源码启动脚本重新构建。", **fields)
        elif "cublas" not in features:
            yield check(stage, "warning", "已启动引擎，部分预填选项需要带 +cublas 的构建。", **fields)
        else:
            yield check(stage, "ok", "引擎可启动，包含工作台所需功能。", **fields)
        stage = "devices"
        yield inventory(native(engine, "devices", env), variant=variant, model_id=model_id)
    except RuntimeError:
        yield check(stage, "blocked", "已暂停原生命令。请检查 PAUSE-CUDA、UPDATE-SOURCE 关联及进程是否至少可用两个逻辑 CPU。"
                                  "若升级来源无法核实，仅在手工确认主机正常及旧安装确实已不存在或已核实来源后，"
                                  "才可手动移走 UPDATE-SOURCE；不要自动清除 PAUSE-CUDA。")
    except subprocess.TimeoutExpired:
        yield check(stage, "blocked", "本机查询超时，未继续探测。请先确认主机和驱动状态。")
    except (OSError, subprocess.CalledProcessError):
        message = ("引擎无法启动。请核对 x64 引擎、配套 cuBLAS 和 Microsoft Visual C++ x64 运行库。"
                   if stage == "engine" else "设备读取失败。请核对 NVIDIA 驱动、CUDA 版本和可见设备。")
        yield check(stage, "blocked", message)
    except (ValueError, KeyError, TypeError, AttributeError):
        yield check(stage, "blocked", "无法识别引擎返回的版本或设备清单。请使用与此工作台配套的引擎。")


def weights_check(path, *, require_qwen4=False, require_recommendable=False):
    try:
        if __package__:
            from . import gguf_qwen4, gguf_flash
            from .gguf_files import gguf_files
            from .studio_weights import VARIANTS, shards
        else:
            import gguf_qwen4, gguf_flash
            from gguf_files import gguf_files
            from studio_weights import VARIANTS, shards
    except ImportError:
        return check("weights", "blocked", "缺少权重检查模块。请完整解压工具目录后再试。")
    known = {name.lower(): (kind, size) for kind in VARIANTS for name, size, _ in shards(kind)}
    try:
        if not path.is_file() and not path.is_dir():
            return check("weights", "blocked", "未找到权重。请指定本机 GGUF 文件或分片目录。")
        files = gguf_files(path)
        if not files or files[0].suffix.lower() != ".gguf":
            return check("weights", "blocked", "没有完整 GGUF 文件。若仍有 .part 文件，请在原目录继续下载。")
        if path.is_dir() and set(files) != set(gguf_files(files[0])):
            return check("weights", "blocked", "目录混有多组权重，请直接指定目标模型的一片 GGUF。")
        parts = [(file, file.stat().st_size) for file in files]
        named = set()
        for file, length in parts:
            if not (expected := known.get(file.name.lower())):
                continue
            kind, size = expected
            named.add(kind)
            if length != size:
                family = "Flash Next" if kind == gguf_flash.VARIANT else "Qwen4"
                return check("weights", "blocked", f"预览版 {family} 分片大小不符。请保留已有文件并检查下载进度与版本。")
        details = dict(shards=len(files), total_mib=sum(length for _, length in parts) >> 20)
        # The download catalog now contains both families. A known Flash
        # filename is not a request to validate it against the Qwen4 layout.
        if variant := gguf_qwen4.identify(parts, required=require_qwen4 or bool(named & gguf_qwen4.LAYOUTS.keys())):
            if named and named != {variant}:
                return check("weights", "blocked", "Qwen4 分片名称与实际量化版本不符。请核对下载来源。")
            count = len(gguf_qwen4.LAYOUTS[variant])
            label = VARIANTS[variant]
            message = f"Qwen4 35B A3B {label} 元数据和 {count} 个张量布局通过检查。未计算完整哈希。"
            return check("weights", "ok", message, model_id="qwen4-35b-a3b", quantization=label, variant=variant,
                         nextn=True, tensors=count, **details)
        if gguf_flash.identify(parts, required=gguf_flash.VARIANT in named):
            if named and named != {gguf_flash.VARIANT}:
                return check("weights", "blocked", "Flash Next 分片名称与实际权重布局不符。请核对下载来源。")
            count = len(gguf_flash.MAIN_TENSORS) + 1
            return check("weights", "ok", f"Flash Next Q8G IQ3_S 元数据、{count} 个张量布局和独立 PLE 分片通过检查。未计算完整哈希，实际部署仍需引擎预览。",
                         model_id=gguf_flash.MODEL_ID, quantization="Q8G IQ3_S", variant=gguf_flash.VARIANT,
                         nextn=False, tensors=count, **details)
        if require_recommendable:
            return check("weights", "blocked", "自动推荐仅支持已识别的 Qwen4 或 Flash Next Q8G IQ3_S 布局。其他模型请使用手动预览。", **details)
        try:
            gguf_qwen4.check_manual_directory(parts)
        except gguf_qwen4.ManualScanDeferred:
            return check("weights", "ok", "GGUF 目录超出工作台扫描上限，尚未核对全部结构。请在手动预览中确认权重完整性与兼容性。", **details)
        return check("weights", "ok", "GGUF 目录结构通过初步检查。未知编码的数据长度、模型与引擎兼容性仍需手动预览。", **details)
    except gguf_qwen4.Incompatible as error:
        return check("weights", "blocked", str(error))
    except (struct.error, OverflowError, UnicodeError):
        return check("weights", "blocked", "GGUF 文件头或元数据不完整，或版本不受支持。请检查下载是否完成。")
    except ValueError:
        return check("weights", "blocked", "分片缺失或编号异常。请补齐同一版本的全部分片，再指定其中一片。")
    except OSError:
        return check("weights", "blocked", "无法读取权重。请检查文件位置和读取权限。")


def qwen4_receipt(path, plan=None):
    """Attach the on-disk variant to local tests without changing the public benchmark."""
    if plan is not None and plan.get("model_id") != "qwen4-35b-a3b":
        return {}
    result = weights_check(path, require_qwen4=True)
    if result["status"] != "ok":
        raise ValueError(result["message"])
    if plan is not None and plan.get("variant", "q6_k_xl") != result["variant"]:
        raise ValueError("引擎与 GGUF 量化版本不符，请核对所选权重和引擎版本。")
    return {key: result[key] for key in ("variant", "quantization")}


def diagnose(ae=None, weights=None):
    bits = struct.calcsize("P") * 8
    platform = {"win32": "Windows", "linux": "Linux", "darwin": "macOS"}.get(sys.platform, "other")
    checks = [
        check("python", "ok" if sys.version_info >= (3, 10) else "blocked", "工作台需要 Python 3.10 或更新版本。",
              version=".".join(map(str, sys.version_info[:3]))),
        check("platform", "ok" if platform == "Windows" and bits == 64 else "warning",
              "预览包在 Windows x64 上验证。", system=platform, python_bits=bits),
    ]
    weight = weights_check(weights) if weights is not None else {}
    try:
        checks.extend(engine_checks(ae or find_engine(), variant=weight.get("variant", "q6_k_xl"),
                                    model_id=weight.get("model_id", "qwen4-35b-a3b"), explicit_ae=ae is not None))
    except OSError:
        checks.append(check("engine", "blocked", "无法检查引擎或运行库。请确认文件位置和读取权限。"))
    if os.name == "nt" and not any("ram_mib" in row for row in checks):
        checks[1].update(windows_memory())
    if weight:
        checks.append(weight)
    status = max((row["status"] for row in checks), key=("ok", "warning", "blocked").index)
    return dict(schema=SCHEMA, status=status, checks=checks)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ae", type=Path, help="local Anti-Entropy executable")
    parser.add_argument("--weights", type=Path, help="check a GGUF file or shard directory")
    parser.add_argument("--report", type=Path, help="write a new UTF-8 JSON file")
    args = parser.parse_args(argv)
    report = diagnose(args.ae, args.weights)
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    print(text, end="")
    if args.report:
        try:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(text)
        except OSError:
            print("无法保存报告。请指定可写目录中的新文件名，已有文件不会覆盖。", file=sys.stderr)
            return 2
    return 1 if report["status"] == "blocked" else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
