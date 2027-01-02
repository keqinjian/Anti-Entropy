"""Studio's local adapter. Only control a child that this process started."""
import json
import sys

# The Tk file picker is launched with -I -S, which deliberately excludes
# the script directory from sys.path. Handle it before adapter imports.
if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("file", "directory"):
        print("usage: studio_runtime.py file|directory", file=sys.stderr)
        raise SystemExit(2)

    from tkinter import Tk, filedialog

    root = Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        if sys.argv[1] == "file":
            selected = filedialog.askopenfilename(parent=root, title="选择本地 GGUF", filetypes=[("GGUF", "*.gguf")])
        else:
            selected = filedialog.askdirectory(parent=root, title="选择本地模型或草稿目录", mustexist=True)
    finally:
        root.destroy()
    print(json.dumps(selected))
    raise SystemExit(0)

from contextlib import contextmanager, suppress
from dataclasses import dataclass
import http.client
from importlib.util import find_spec
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import threading
import time

if __package__:
    from . import device_inventory
    from .studio_plan import (bunny_handoff, bunny_layout, bunny_owner_options, check_inference, check_stage_cuts,
                              check_volta_cuts, flash_rt_pair, helper_sms, helpers, needs_phase, qwen_boost_mode,
                              qwen_initial_layout, qwen_tuning_base, replica_specs)
    from .local_service import benchmark_environment, cuda_order
    from .studio_config import (BONSAI27, BOOST_LAYOUTS, BOOST_MODES, CODECS, FLASH, FLASH_IQ, FLASH_KV_HINT,
                                GOALS, LEGACY_DEFAULTS, LIMITS, MIXED, PERFORMANCE, QWEN, QWEN_KV_HINT,
                                Error, _default_gpu, check_kv, check_limits, compact_config, defaults,
                                deployment, expert_pair, gpu_budget_mib, integer, matmul, normalize,
                                qwen_boost_layout, reset_kv, reset_matmul, reset_stage_cuts, unbind_devices, valid_cuts)
else:
    import device_inventory
    from studio_plan import (bunny_handoff, bunny_layout, bunny_owner_options, check_inference, check_stage_cuts,
                             check_volta_cuts, flash_rt_pair, helper_sms, helpers, needs_phase, qwen_boost_mode,
                             qwen_initial_layout, qwen_tuning_base, replica_specs)
    from local_service import benchmark_environment, cuda_order
    from studio_config import (BONSAI27, BOOST_LAYOUTS, BOOST_MODES, CODECS, FLASH, FLASH_IQ, FLASH_KV_HINT,
                               GOALS, LEGACY_DEFAULTS, LIMITS, MIXED, PERFORMANCE, QWEN, QWEN_KV_HINT,
                               Error, _default_gpu, check_kv, check_limits, compact_config, defaults,
                               deployment, expert_pair, gpu_budget_mib, integer, matmul, normalize,
                               qwen_boost_layout, reset_kv, reset_matmul, reset_stage_cuts, unbind_devices, valid_cuts)


ROOT = Path(__file__).resolve().parents[1]
LOOPBACK = "127.0.0.1"
MAX_HISTORY_TURNS = 32
TK_PICKER = bool((sys.platform in ("win32", "darwin") or os.environ.get("DISPLAY"))
                 and find_spec("tkinter") and find_spec("_tkinter"))
POWERSHELL = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
PICKER = TK_PICKER or (sys.platform == "win32" and POWERSHELL.is_file())
RECENT_FIELDS = ("id", "reason", "replica", "input_tokens", "output_tokens", "cached_tokens", "total_ms",
                 "reasoning_effort", "reasoning_tokens", "max_tokens",
                 "end_at_ms", "queue_ms", "first_visible_ms", "model_first_ms", "prompt_ms", "decode_ms",
                 "prefill_tps", "decode_tps", "handoff_bytes", "handoff_ms", "ple_read_ms", "decode_ple_ms",
                 "flash_checkpoint", "flash_ahead",
                 "prefill_step", "relay_tokens", "relay_ms", "decoding_on_arrival",
                 "prefill_expert_rows", "prefill_dense_rows", "flash_iq_down_rows", "qsa_interval_rows",
                 "cpu_picks", "cpu_gate_batches", "cpu_gate_late",
                 "expert_cpu_prefill", "expert_cpu_rows", "expert_cpu_single", "expert_cpu_wire_bytes", "expert_host_hit_bytes",
                 "expert_demand_bytes",
                 "flash_prefix", "flash_triple", "document_prefix", "history_common_tokens", "pipelined_tokens",
                 "helper_stages_ms", "prefix_stage_ms", "suffix_stage_ms", "shared_prefix_tokens", "image_count",
                 "expert_h2d_bytes", "expert_prefill_bytes", "expert_shadow_bytes", "expert_down_hits", "expert_prefetch_bytes",
                 "expert_panel_bytes", "expert_panel_reuse_bytes", "expert_promoted_bytes",
                 "verified_batches", "verified_rows", "screened_rows", "drafted", "draft_cost", "draft_confidence",
                 "prefill_stage_ms", "prefill_chunks",
                 "proposed", "accepted", "replayed", "repaired", "lookup_proposed", "lookup_accepted", "lookup_batches",
                 "joint_batches", "joint_proposed", "joint_accepted")


def executable():
    name = "ae.exe" if os.name == "nt" else "ae"
    # Standalone CMake install: <prefix>/share/doc/AntiEntropy/tools/.
    choices = [ROOT / "bin" / name, ROOT / "out/cuda" / name]
    if ROOT.parent.name == "doc" and ROOT.parent.parent.name == "share":
        choices.insert(0, ROOT.parent.parent.parent / "bin" / name)
    return next((p for p in choices if p.is_file()), choices[0])


def environment(*, all_gpus=False, **keys):
    env = benchmark_environment(inherit_operators=False)
    if all_gpus:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    env["CUDA_DEVICE_ORDER"] = cuda_order(env)
    env.update(keys)
    return env


# Embeddable CPython omits Tk. Only a validated kind crosses into this fixed script.
WINDOWS_PICKER = """
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Windows.Forms
[Windows.Forms.Application]::EnableVisualStyles()
$file = $env:AE_PICKER_KIND -eq 'file'
if ($file) {
    $dialog = [Windows.Forms.OpenFileDialog]::new()
    $dialog.Title = '选择本地 GGUF'
    $dialog.Filter = 'GGUF (*.gguf)|*.gguf'
} else {
    $dialog = [Windows.Forms.FolderBrowserDialog]::new()
    $dialog.Description = '选择本地模型或草稿目录'
    $dialog.ShowNewFolderButton = $false
}
$selected = ''
if ($dialog.ShowDialog() -eq 'OK') {
    $selected = if ($file) { $dialog.FileName } else { $dialog.SelectedPath }
}
ConvertTo-Json -InputObject $selected -Compress
"""


def pick_weights(kind, observer):
    if kind not in ("file", "directory"):
        raise Error("invalid_picker", "请选择 GGUF 文件或分片目录。")
    if not PICKER:
        raise Error("picker_unavailable", "本机没有可用的文件选择器，请直接粘贴本地路径。")
    command = ([sys.executable, "-I", "-S", __file__, kind] if TK_PICKER else
               [POWERSHELL, "-NoProfile", "-STA", "-NonInteractive", "-Command", WINDOWS_PICKER])
    # Give the dialog its own process without hiding Studio's console.
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    unavailable = "无法打开本机选择器，请直接粘贴本地路径。"
    try:
        process = subprocess.Popen(command, env=environment(AE_PICKER_KIND=kind), creationflags=flags,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError as exc:
        raise Error("picker_unavailable", unavailable) from exc
    with process as child:
        try:
            observer.attach(child)
            output, _ = child.communicate(timeout=300)
        except subprocess.TimeoutExpired as exc:
            raise Error("timeout", "等待选择已超时，请重新选择或粘贴本地路径。") from exc
        finally:
            if child.poll() is None:
                child.kill()
    if child.returncode:
        raise Error("picker_unavailable", unavailable)
    try:
        return json.loads(output) or None
    except ValueError as exc:
        raise Error("picker_unavailable", "无法读取选择结果，请直接粘贴本地路径。") from exc


def check_cuda_command(command):
    if command[1] != "devices" and "--gpu" not in command and command[1:3] != ["control", "load"]:
        return
    # The isolated file picker runs with -I and does not load sibling modules.
    if __package__:
        from .local_service import check_benchmark_host
    else:
        from local_service import check_benchmark_host
    try:
        check_benchmark_host()
    except (OSError, RuntimeError) as exc:
        raise Error("cuda_host", str(exc)) from exc


def run(command, timeout=30, *, all_gpus=False, **keys):
    check_cuda_command(command)
    env = environment(all_gpus=all_gpus, **keys)
    p = subprocess.run(command, env=env, capture_output=True, timeout=timeout,
                       encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    if p.returncode:
        message = p.stderr.strip().splitlines()
        raise Error("engine_error", message[-1][:500] if message else f"ae 退出码 {p.returncode}")
    return p


def explain(error):
    text = str(error)
    image = re.search(r"CUDA kernel probe failed on GPU (\d+) \(SM (\d+)\): (\w+)", text)
    if image and image[3] in ("cudaErrorNoKernelImageForDevice", "cudaErrorInvalidDeviceFunction"):
        return Error("kernel_image", f"GPU {image[1]} 需要兼容 SM {image[2]} 的 CUDA 程序。"
                     f"请换用包含该架构的安装包，或用 -DCMAKE_CUDA_ARCHITECTURES={image[2]} 重新编译。")
    if image and image[3] == "cudaErrorUnsupportedPtxVersion":
        return Error("kernel_ptx", f"GPU {image[1]} 的驱动无法编译此版本的 PTX。请更新驱动或换用含 SM {image[2]} 原生代码的安装包。")
    if "mapped IQ experts require" in text:
        return Error("draft_mismatch", "IQ3 直取专家需要原文查找和 MTP 均不超过两步。建议关闭原文查找，MTP 选自动。")
    if "UD-IQ3_XXS needs one GPU" in text:
        return Error("unsupported_layout", "IQ3_XXS 请选择单卡、单路和默认驻留或 GPU 直取专家，关闭 CPU 协助、辅助预填与批量验证。")
    if error.code == "context_length_exceeded":
        counts = re.search(r"window of (\d+) tokens \(input (\d+) \+ requested output (\d+)\)", text)
        detail = f"输入 {counts[2]} 加输出上限 {counts[3]} 超过 {counts[1]} token。" if counts else "上下文容量不足。"
        return Error(error.code, detail + "请缩短输入、调低输出上限或开始新对话。")
    gap = re.search(r"(pinned RAM|VRAM|RAM) short by (\d+) bytes \(need (\d+), available (\d+)\)", text)
    if gap:
        resource = {"VRAM": "显存", "RAM": "主存", "pinned RAM": "锁页内存"}[gap[1]]
        short, need, available = (int(gap[i]) / 2**20 for i in range(2, 5))
        return Error("budget_shortfall", f"{resource}预算不足。本次分配需要 {need:,.2f} MiB，"
                     f"预算内可用 {available:,.2f} MiB，还差 {short:,.2f} MiB。")
    if "STALE_CONTEXT" in text or "STALE_PLAN" in text:
        return Error("stale_context", "设备、引擎、调优脚本或资源计划已变化。旧试验仍保留，请在新的 --state 目录中重新校准。")
    if "STALE_REVISION" in text:
        return Error("stale_revision", "策略版本已变化，请刷新后再决定是否切换。")
    if "insufficient evidence" in text:
        return Error("ineligible", "试验未通过独立留出验证，保留原方案。")
    if "Bonsai MTP requires" in text:
        return Error("missing_nextn", "这份 GGUF 没有 NextN 草稿头。请关闭 MTP，可单独使用文本查找。")
    if "Flash boost requires a resident packed IQ plan" in text:
        return Error("unsupported_matmul", "Flash Boost 需要常驻 IQ 专家布局和至少 512 行预填窗口。请切回日用重新预览。")
    if "Flash boost requires SGEMM" in text or "boost requires cuBLAS" in text:
        return Error("unsupported_matmul", "Boost 需要 cuBLAS。Qwen4 支持 SM 70 及以上显卡，Flash Next 需要至少一张 SM 80 及以上显卡。也可切回日用。")
    if "non-strict --matmul" in text:
        return Error("unsupported_matmul", "当前引擎或模型不支持所选计算档。请切回日用并重新预览。")
    if "Qwen4 compressed KV requires" in text:
        return Error("invalid_kv_format", QWEN_KV_HINT)
    if "Flash KV fit and adaptive require" in text:
        return Error("invalid_kv_format", FLASH_KV_HINT)
    if "Compressed KV requires" in text:
        return Error("invalid_kv_format", "仅 Qwen4 和 Flash Next 支持自适应 KV。请改用 FP32。")
    if "streamed CPU experts need" in text:
        return Error("cpu_experts", "动态缓存的 CPU 协助需要至少 4 个支持 AVX2 的核心，主存需能放下至少一层专家。")
    if "lookup above 8" in text or "lookup 0..8" in text:
        return Error("lookup_limit", "此构建的 Qwen4 查找长度最多为 8。更长查找需要启用 AE_SOLO_JOURNAL，并关闭拒绝后重放。")
    if match := re.search(r"replica ([012]) exceeds resident memory limits", text):
        group = "ABC"[int(match[1])]
        return Error("budget_shortfall", f"副本 {group} 无法全驻留。请核对该组显存和按组均分的主存、锁页额度。")
    if "fully resident primary" in text:
        return Error("helper_primary", "辅助预填需要首卡常驻全部 40 层。请把大显存卡移到首位，或关闭辅助预填改用分层。")
    if "no resident prefill prefix" in text:
        return Error("helper_prefix", "辅助卡无法容纳分配的预填层。请缩小窗口、改用自动分层或调整辅助卡顺序。")
    if "prefill helper needs" in text:
        return Error("helper_devices", "辅助预填需同架构 SM 8.0 以上显卡，每卡至少一核，窗口至少 128 行。"
                     "分阶段布局也支持 SM 8.9 主卡与 SM 7.0 副卡。Boost 需 cuBLAS，请关闭 CPU 专家与映射驻留。")
    if "Flash ahead needs a resident" in text:
        return Error("flash_ahead", "提前验证需要双卡全驻留、首卡至少 22 层和足够的回退空间。请调整显存预算或关闭提前验证。")
    if "Flash ahead needs" in text or "--flash-ahead requires" in text:
        return Error("flash_ahead", "提前验证需要双卡单流、分阶段驻留和 RT 三行验证。请核对计划或关闭此选项。")
    if "Flash draft requires CUDA, --flash-draft DIR and --mtp 1" in text:
        return Error("flash_chain", "当前引擎仅支持 RT 单步。请关闭三行验证后重新预览。")
    if "Flash draft reuse needs" in text:
        return Error("flash_draft", "Flash RT 需要双卡 Graph、Q4_0 草稿和显式断点预算。请核对当前引擎的上下文与窗口上限。")
    if "Flash turn cache" in text:
        return Error("flash_turn", "加速追问需要 Graph、断点和至少 512 行预填窗口。请调高窗口或关闭加速。")
    if "Flash graph needs" in text:
        return Error("flash_graph", "Graph 需要各层 512 个常驻专家槽。请核对显存预算或关闭 Graph。")
    if "Flash draft checkpoint requires" in text or "Flash checkpoint budget cannot" in text:
        return Error("flash_checkpoint", "断点可用空间不足。请核对主存和断点预算，RT 还需容纳完整的一窗。")
    return error


def windows_adapters():
    """Read driver inventory once per probe. Never use SMI ordinals for execution."""
    if os.name != "nt":
        return []
    smi = Path(os.environ["SystemRoot"]) / "System32" / "nvidia-smi.exe"
    try:
        result = subprocess.run([smi, "--query-gpu=pci.bus_id,name", "--format=csv,noheader"],
                                stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                                creationflags=subprocess.CREATE_NO_WINDOW, check=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return []
    cards = []
    for line in result.stdout.splitlines():
        pci, _, name = line.partition(",")
        if name.strip():
            cards.append(dict(pci=pci.lower().strip()[-12:], name=name.strip()))
    return cards


def inventory(ae, *, all_gpus=False):
    if not ae.is_file():
        raise Error("engine_missing", "未找到 ae，请用 --ae 指定已安装的程序。")
    version = run([ae, "--version"]).stdout.strip()
    host = json.loads(run([ae, "devices"], all_gpus=all_gpus).stdout)
    return version, host.pop("devices"), host


def engine_features(source):
    """Older builds advertised switches only through human-readable help."""
    if not isinstance(source, str):
        return frozenset(source)
    names = set(re.findall(r"(?:--)?[a-z0-9]+(?:-[a-z0-9]+)*", source))
    for phrase, name in (("devices [--gpu N", "device-probe"),
                         ("2+ groups", "replica-groups"),
                         ("SM89 + SM70 phase", "flash-rt-phase"),
                         ("--lookup 0..15", "lookup15")):
        if phrase in source:
            names.add(name)
    if re.search(r"--kv-format[^\n]*\badaptive\b", source):
        names.add("kv-adaptive")
    return frozenset(names)


def probe_selected(ae, cfg, cards, features=None):
    if not features:
        features = engine_features(run([ae, "--help"]).stdout)
    if "device-probe" not in features:
        return cards, features
    command = [ae, "devices"]
    for grant in cfg["gpus"]:
        command.extend(["--gpu", str(grant["gpu"])])
    selected = json.loads(run(command).stdout)["devices"]
    by_id = {d["gpu"]: d for d in selected}
    requested = {g["gpu"] for g in cfg["gpus"]}
    if len(selected) != len(requested) or by_id.keys() != requested:
        raise Error("device_changed", "显卡探测结果与所选设备不符。请重新探测后再预览。")
    return [by_id.get(d["gpu"], dict(d, free_bytes=None)) for d in cards], features


def local_path(path):
    if (not isinstance(path, str) or not path.strip() or "\0" in path or "://" in path
            or path.replace("\\", "/").startswith("//")):
        raise Error("invalid_weights", "请指定本机文件或目录。")
    return Path(path).resolve()


def granted_cards(raw, devices):
    """Return cards in user order, retaining the distinction between capacity and free memory."""
    cards = device_inventory.selected(raw, devices)
    for grant, card in zip(raw["gpus"], cards):
        gpu = grant["gpu"]
        if not card:
            raise Error("invalid_gpu", "显卡不可见，请重新探测设备。")
        if grant["vram_mib"] > card.get("vram_bytes", 0) >> 20:
            raise Error("invalid_budget", f"GPU {gpu} 的显存上限超过物理容量，请重新分配显存。")
        if raw["reserve_mib"] << 20 >= card["vram_bytes"]:
            raise Error("invalid_budget", f"GPU {gpu} 的显存预留已达到物理容量，请减小预留。")
    return cards


def configuration(source, host, devices, *, require_weights=True):
    """Apply live device and file checks to the same contract used by saved deployments."""
    raw = deployment(source, host=host, require_weights=require_weights)
    if require_weights:
        model = local_path(raw["weights"])
        if not (model.is_dir() or (model.suffix.lower() == ".gguf" and model.is_file())):
            raise Error("invalid_weights", "权重路径不存在，或文件不是 GGUF。")
        raw["weights"] = str(model)
    cards = granted_cards(raw, devices)
    opts = raw["inference"]
    if matmul(raw) == FLASH_IQ:
        roles = [device_inventory.capabilities(d)["flash_boost"] for d in cards if "capabilities" in d or d.get("sm")]
        if not all(roles) or (len(roles) == len(cards) and "primary" not in roles):
            raise Error("invalid_matmul", "Flash Boost 需要至少一张 SM 80 及以上显卡，其余显卡最低为 SM 70。")
    if matmul(raw) in MIXED and not opts.get("prefill_helper"):
        supported = qwen_boost_mode(raw, devices)
        # Old probes omitted SM. Honour an explicit single-card staged preset
        # on that interface, but never infer a Boost recommendation from it.
        legacy = (matmul(raw) == PERFORMANCE and raw["codec_policy"] == "baseline"
                  and helper_sms(raw, devices) == [0] and "capabilities" not in cards[0])
        if (not supported and not legacy) or (matmul(raw) == "guarded" and supported != "guarded"):
            raise Error("invalid_matmul", "Boost 需单卡或双卡单路，显卡均为 SM 70 及以上。guarded 需至少一张 SM 70 或 SM 80 及以上显卡。")
    if opts.get("prefill_helper"):
        if needs_phase(raw, devices):
            if raw["codec_policy"] != "phase" or opts["window"] != 4096:
                raise Error("manual_codec", "混合预填或 SM 70 副卡需要 4,096 行窗口和分阶段驻留。")
            staged = matmul(raw) == PERFORMANCE
            supported = qwen_boost_mode(raw, devices) if staged else device_inventory.staged_helpers(cards)
            if not supported:
                raise Error("helper_devices", "请选择相同的 SM 80 及以上显卡。SM 89 主卡可搭配 SM 70 副卡。")
            if staged:
                check_volta_cuts(raw, devices, [opts["split"]] if opts["split"] else opts.get("cuts", ()))
        elif not device_inventory.staged_helpers(cards, phased=False):
            raise Error("helper_devices", "严格档常规辅助预填需要主卡支持同架构分段，请检查设备选择。")
    if opts.get("draft_dir"):
        if opts.get("rt_chain"):
            pair = device_inventory.flash_rt_pair(cards)
            mixed = (pair == "phase" and raw["codec_policy"] == "phase" and opts["rt_chain"] is True
                     and not opts.get("duet"))
            if pair != "auto" and not mixed:
                raise Error("flash_chain", "当前组合无法启用三行验证。SM 8.9 主卡搭配 SM 7.0 副卡需要配对算子，"
                            "请选择分阶段驻留、单流固定双步，或切回 RT 单步。")
        directory = local_path(opts["draft_dir"])
        if not directory.is_dir():
            raise Error("invalid_draft_dir", "请选择本机已存在的 Flash RT 草稿目录。")
        opts["draft_dir"] = str(directory)
    return raw


def serve_args(ae, config, profile=None, model_id=None, *, supports_kv=True):
    opts = config["inference"]
    model_id = model_id or opts.get("model_id")
    check_kv(config, model_id)
    math = matmul(config)
    if math == FLASH_IQ or (profile and math in MIXED):
        math = "boost"
    args = [ae, "serve", config["weights"], "--port", str(config["port"]), "--matmul", math]
    if supports_kv:
        args.extend(["--kv-format", config.get("kv_format", "f32")])
    elif config.get("kv_format") == "adaptive":
        raise Error("unsupported_kv", "当前引擎缺少 --kv-format，请升级引擎或改用 FP32。")
    for grant in config["gpus"]:
        args.extend(["--gpu", str(grant["gpu"]), "--vram-mib", str(grant["vram_mib"])])
    for field in LIMITS:
        if field == "parallel" and opts.get("duet"):
            # Flash keeps a single submitter. The engine decides whether a peer fits.
            args.append("--flash-duet")
        else:
            args.extend(["--" + field.replace("_", "-"), str(config[field])])
    mode = config.get("codec_policy", "baseline")
    if profile:
        owner = bunny_owner_options(config)
        if owner is None or not bunny_layout(config):
            raise Error("manual_inference", "手选推理参数不能叠加 Bunny 方案。")
        return [*args, *owner, "--bunny-state", profile]
    if opts.get("replica_lanes"):
        args.extend(["--sgemm", "--projection-cache-mib", "auto", "--mtp", "auto", "--lookup", "7", "--batch-verify"])
        for group, lanes, window in replica_specs(config):
            args.extend(["--replica", f"{len(group)}:{lanes}:{window}"])
        return args  # Per-group windows replace global --goal and --window.
    if opts.get("model_id") == FLASH:
        if opts["graph"]:
            args.append("--graph")
        if opts["checkpoint_mib"]:
            args.extend(["--flash-checkpoint-mib", str(opts["checkpoint_mib"])])
        if opts.get("turn_cache"):
            args.append("--flash-turn-cache")
        if opts["draft_dir"]:
            chain = opts.get("rt_chain")
            depth = "auto" if chain == "auto" else "2" if chain else "1"
            args.extend(["--flash-draft", opts["draft_dir"], "--mtp", depth, "--temperature", "0"])
            if opts.get("ahead"):
                args.append("--flash-ahead")
            # Keep short presets compatible with the original RT layout.
            # Long sessions let the native planner fit a wider double buffer.
            if config["goal"] not in ("balanced", "decode") and 1024 < config["context"] <= 16384:
                args.extend(["--window", "1024"])
    elif opts:
        for cut in opts.get("stage_cuts", ()):
            args.extend(["--stage-cut", str(cut)])
        if expert_pair(config):
            args.extend(["--sgemm", "--window", "512", "--prefill-slice", "512", "--batch-decode", "--no-prefix-cache"])
        elif matmul(config) in MIXED or opts.get("wide_cache") or (mode == "phase" and opts.get("prefill_helper")):
            args.append("--sgemm")
        if opts.get("wide_cache"):
            args.extend(["--window", "4096", "--projection-cache-mib", "auto"])
        elif opts.get("prefill_helper"):
            args.extend(["--prefill-helper", "--projection-cache-mib", "auto"])
            if mode == "phase":
                args.extend(["--handoff", "adaptive"])
            for field in ("split", "window"):
                if opts[field] is not None:
                    args.extend(["--" + field, str(opts[field])])
            for cut in opts.get("cuts", ()):
                args.extend(["--prefill-cut", str(cut)])
        elif matmul(config) in MIXED:
            args.extend(["--projection-cache-mib", "auto"])
        if opts.get("cpu_experts"):
            args.extend(["--cpu-experts", str(opts["cpu_experts"])])
        if opts["mtp"] != "engine":
            args.extend(["--mtp", opts["mtp"]])
        if opts["lookup"] is not None:
            args.extend(["--lookup", str(opts["lookup"])])
        if opts.get("batch_verify"):
            args.append("--batch-verify")
    if mode != "baseline":
        if mode not in CODECS:
            raise Error("invalid_codec", "手选策略不能叠加 Bunny 方案。")
        args.extend(["--codec-policy", mode])
        if mode == "mapped" and config["parallel"] == 2 and config["kv_pool_tokens"]:
            args.append("--no-batch-decode")
        if model_id == QWEN and not expert_pair(config) and "--projection-cache-mib" not in args and mode in (
                "representation", "joint", "phase", "elastic", "mapped", "adaptive"):
            args.extend(["--projection-cache-mib", "128"])
    args.extend(["--goal", config["goal"]])
    return args


def operator_env(ops, demand=None):
    env = {"AE_BUNNY_OPS": str(ops)} if ops else {}
    if ops and demand and demand.get("enabled") and "verify_two" in demand:
        env["AE_BUNNY_DEMAND"] = " ".join(format(demand[k], ".8g") for k in ("mean_fresh", "verify_two", "verify_three"))
    return env


def preview(command, *, ops=None, demand=None):
    env = operator_env(ops, demand)
    for line in run([*command, "--plan"], **env).stderr.splitlines():
        if line.startswith("{") and "stages" in (plan := json.loads(line)):
            return plan
    raise Error("missing_plan", "ae 未返回容量计划，请检查版本及权重。")


def _powershell(command, environment, runtime_dirs=()):
    """A local invocation with a temporary device selection and runtime search path."""
    def literal(text):
        # PowerShell treats curly single quotes as string delimiters too.
        return "'" + re.sub("['‘’‚‛]", r"\g<0>\g<0>", text) + "'"

    args = " ".join(w if re.fullmatch("[a-zA-Z0-9_-]+", w) else literal(w) for w in map(str, command))
    updates = {name: literal(value) for name, value in environment.items()}
    if runtime_dirs:
        prefix = literal(";".join(runtime_dirs) + ";")
        updates["PATH"] = f"({prefix} + $env:PATH)"
    names = ", ".join("$env:" + name for name in updates)
    values = ", ".join(updates.values())
    return f"""& {{
    $before = {names}
    try {{
        {names} = {values}
        & {args}
    }} finally {{
        {names} = $before
    }}
}}"""


def preview_command(command):
    """Copy a local PowerShell preview, preserving CUDA numbering and no keys."""
    cuda = {"CUDA_DEVICE_ORDER": cuda_order()}
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        cuda["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    return _powershell([*command, "--plan"], cuda)


def deep_trial(config, active):
    """Replay the actual deployment. A local build cannot load the stock
    executable's approved state, so give it the same recipe as a trial."""
    profile = (active["profile"] if active.get("trial") and bunny_layout(config)
               and bunny_owner_options(config) is not None else None)
    args = serve_args(None, config, profile, QWEN)[1:]
    if profile:
        args[args.index("--bunny-state")] = "--bunny-trial"
    elif config["parallel"] == 1 and not config["kv_pool_tokens"] and "--batch-verify" not in args:
        # The single-lane CLI accepts the same limits except the service
        # port and shared KV pool. Preserve even the operator's token cap.
        args[0] = "run"
        for flag in ("--port", "--kv-pool-tokens"):
            i = args.index(flag)
            del args[i:i+2]
        args += ["--prompt", "用一句话概括异构多卡推理中的数据搬运成本。"]
    return args


def deep_command(deep):
    """Verify a separately compiled candidate with the same GPU numbering and operator table."""
    env = deep.get("environment", {})
    cuda = {"CUDA_DEVICE_ORDER": env.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID")}
    for key in ("CUDA_VISIBLE_DEVICES", "AE_Q8_MATRIX", "AE_BUNNY_OPS"):
        if key in env:
            cuda[key] = env[key]
    return _powershell(deep["command"], cuda, deep.get("runtime_dirs"))


def stop_process(child):
    if child.poll() is not None:
        return
    try:
        child.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        child.wait(timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        child.kill()
        child.wait(timeout=8)


def chat_messages(text, history):
    if not isinstance(text, str) or not text.strip():
        raise Error("empty_text", "请填写一条消息。")
    if not isinstance(history, (list, tuple)) or len(history) % 2:
        raise Error("invalid_history", "历史需要完整的用户和助手消息对。")
    if len(history) > 2*MAX_HISTORY_TURNS:
        raise Error("history_too_long", f"最多携带 {MAX_HISTORY_TURNS} 轮历史，请开始新对话。")
    for index, item in enumerate(history):
        role = "assistant" if index % 2 else "user"
        if (not isinstance(item, dict) or set(item) != {"role", "content"} or item["role"] != role
                or not isinstance(item["content"], str) or not item["content"].strip()):
            raise Error("invalid_history", "历史只接受用户、助手交替的非空纯文本消息。")
    return [*history, dict(role="user", content=text)]


class LoadTrace:
    """Times on Studio's clock. A layer mark means submitted, never device-ready."""

    def __init__(self):
        self.start = time.perf_counter()
        self.prepare_ms = self.ready_ms = self.serving_ms = None
        self.segments = {}
        self.weights = {}
        self.lock = threading.Lock()

    def elapsed(self):
        return round((time.perf_counter() - self.start) * 1000, 1)

    def record(self, event):
        with self.lock:
            at = self.elapsed()
            if event["ae_load"] == "prepare":
                self.prepare_ms = at
            elif event["ae_load"] == "ready":
                self.ready_ms = at
            elif event["ae_load"] == "bytes":
                key = event["gpu"], event["begin"], event["end"]
                self.weights.setdefault(key, []).append((event["bytes"], event["total"], at))
            elif event["ae_load"] == "layers":
                key = event["gpu"], event["begin"], event["end"]
                marks = self.segments.setdefault(key, [])
                if not marks or marks[-1][0] < event["done"]:
                    marks.append((event["done"], at))

    def snapshot(self):
        with self.lock:
            serving = self.serving_ms
            return dict(prepare_ms=self.prepare_ms, ready_ms=self.ready_ms, serving_ms=serving,
                        elapsed_ms=serving if serving is not None else self.elapsed(),
                        segments=[dict(gpu=gpu, begin=a, end=b, marks=marks.copy(),
                                       byte_marks=list(self.weights.get((gpu, a, b), ())))
                                  for (gpu, a, b), marks in self.segments.items()])


@dataclass
class ChatStream:
    request_id: str
    transport: socket.socket
    cancelled: bool = False

    def interrupt(self):
        self.cancelled = True
        # HTTPResponse keeps a file reference. close() alone cannot wake its reader.
        with suppress(OSError):
            self.transport.shutdown(socket.SHUT_RDWR)


def chat_chunks(reply):
    try:
        for line in reply:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                return
            chunk = json.loads(data)
            if "error" in chunk:
                raise Error(chunk["error"]["code"], chunk["error"]["message"])
            yield chunk
    except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise Error("stream_interrupted", "生成连接已中断，请查看服务状态后重试。") from exc
    raise Error("stream_interrupted", "生成流已中断，未收到完整结束事件。")


class Service:
    def __init__(self, config, command, api_key=None, *, ops=None, demand=None):
        if api_key and not re.fullmatch(r"[!-~]+", api_key):
            raise Error("invalid_key", "AE_API_KEY 需要使用可打印的 ASCII 字符，不能包含空格或换行。")
        self.ae, self.config = command[0], config
        self.port = self.model = self.plan = self.incarnation = None
        self.ready = threading.Event()
        self.plan_ready = threading.Event()
        self.closing = threading.Lock()
        self.stream = None
        self.restart_required = False
        self.problem = None
        self.api_key = api_key or secrets.token_hex(32)
        self.control_key = secrets.token_hex(32)
        env = environment(AE_API_KEY=self.api_key, AE_CONTROL_KEY=self.control_key, AE_LOAD_PROGRESS="1")
        env.update(operator_env(ops, demand))
        check_cuda_command(command)
        self.load_trace = LoadTrace()
        self.child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
                                      creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self):
        try:
            with self.child.stderr as lines:
                for line in lines:
                    if not line.startswith("{"):
                        if self.port is None:
                            self.problem = line.strip()[:500]
                        continue
                    record = json.loads(line)
                    if "ae_load" in record:
                        self.load_trace.record(record)
                        continue
                    if "stages" in record:
                        self.plan = record
                        self.plan_ready.set()
                    if record.get("listening") == LOOPBACK:
                        self.port = record["port"]
                        self.ready.set()
        except (OSError, ValueError):
            self.problem = "无法读取 ae 启动记录。"
        finally:
            self.ready.set()

    def start(self):
        if not self.ready.wait(timeout=300):
            raise Error("startup_timeout", "五分钟内未收到本机服务的监听记录。")
        if not self.port or not self.plan or self.child.poll() is not None:
            raise Error("startup_failed", self.problem or "ae 在启动前退出，请检查预算或端口。")
        self.model = self.call("/v1/models")["data"][0]
        if self.plan.get("model_id") == QWEN:
            fields = ("model_id", "parallel", "kv_pool_tokens", "mtp_max", "lookup_max", "adaptive_mtp",
                      "batch_decode", "batch_verify", "codec_policy", "matmul")
            expected = {k: self.plan[k] for k in fields if k in self.plan}
            expected.update(context_length=self.config["context"], max_tokens=self.config["max_tokens"])
            if any(k in self.model and self.model[k] != v for k, v in expected.items()):
                raise Error("layout_mismatch", "Qwen4 的服务参数与启动计划不一致，请停止服务并重新预览。")
        self.load_trace.serving_ms = self.load_trace.elapsed()
        self.incarnation = secrets.token_hex(12)
        return self.plan

    @contextmanager
    def response(self, route, body=None, timeout=3, *, admin=False):
        if not self.port or self.child.poll() is not None:
            raise Error("offline", "本次启动的服务未运行。")
        conn = http.client.HTTPConnection(LOOPBACK, self.port, timeout=timeout)
        stream = None
        try:
            key = self.control_key if admin else self.api_key
            headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
            if body is None:
                conn.request("GET", route, headers=headers)
            else:
                payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                conn.request("POST", route, payload, headers)
            # A Connection: close response detaches the socket from HTTPConnection.
            transport = conn.sock
            with conn.getresponse() as reply:
                if reply.status >= 400:
                    problem = json.load(reply)["error"]
                    raise Error(problem["code"], problem["message"])
                if body and body.get("stream"):
                    self.stream = stream = ChatStream(reply.getheader("X-Request-Id"), transport)
                yield reply
        except Error as exc:
            if stream and stream.cancelled and exc.code == "stream_interrupted":
                raise Error("cancelled", "已取消本次生成。") from None
            raise
        finally:
            if stream:
                self.stream = None
            conn.close()

    def call(self, route, body=None):
        with self.response(route, body) as reply:
            return json.load(reply)

    def unload_if_idle(self):
        # Direct unload checks all accounts and closes admission in one queue
        # transaction. CLI "unload" deliberately drains, even if a job just arrived.
        with self.response("/v1/admin/unload", {}, timeout=320, admin=True) as reply:
            result = json.load(reply)
        self.incarnation = None
        return result

    def control(self, action):
        if not self.port or self.child.poll() is not None:
            raise Error("offline", "本次启动的服务未运行。")
        cmd = [self.ae, "control", action, "--port", str(self.port)]
        reload = action == "load" and not self.incarnation
        if reload:
            self.load_trace = LoadTrace()
            self.plan_ready.clear()
        result = json.loads(run(cmd, timeout=320, AE_CONTROL_KEY=self.control_key).stdout)
        if reload:
            # The control reply can overtake the plan reader on the stderr pipe.
            if ("kv_format" in self.plan or "replicas" in self.plan) and not self.plan_ready.wait(timeout=3):
                raise Error("missing_plan", "重新加载后未收到新的容量计划，请重新预览。")
            self.load_trace.serving_ms = self.load_trace.elapsed()
            self.incarnation = secrets.token_hex(12)
        elif action == "unload" or (action == "try-unload" and result.get("acquired")):
            self.incarnation = None
        return result

    def cancel(self, request_id):
        if not isinstance(request_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", request_id):
            raise Error("invalid_id", "请求编号无效。")
        result = self.call(f"/v1/requests/{request_id}/cancel", {})
        stream = self.stream
        if stream and stream.request_id == request_id:
            stream.interrupt()
        return result

    def chat(self, text, limit, update, *, history=(), incarnation=None,
             reasoning_effort="off", response_format="text", temperature=0, top_k=0, top_p=1, seed=42):
        messages = chat_messages(text, history)
        if (history or incarnation is not None) and (not self.incarnation or incarnation != self.incarnation):
            raise Error("stale_chat", "模型已重新装载或服务已变化，请开始新对话。")
        integer(limit, "max_tokens", 1, self.config["max_tokens"])
        efforts = self.model.get("reasoning_efforts") or ("off",)
        formats = self.model.get("response_formats") or ("text",)
        if not isinstance(reasoning_effort, str) or reasoning_effort not in efforts:
            raise Error("unsupported_effort", "当前模型不支持所选思考档位，请按本次装载的能力重新选择。")
        if response_format not in ("text", "json_object", "json_array") or response_format not in formats:
            raise Error("unsupported_format", "当前模型不支持所选输出格式，请切回普通文本。")
        if response_format != "text" and reasoning_effort != "off" and not self.model.get("json_with_reasoning"):
            raise Error("json_requires_off", "此版本使用 JSON 格式需要关闭思考。")
        if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
            raise Error("invalid_sampling", "温度需在 0 到 2 之间。")
        if type(top_p) not in (int, float) or not 0 < top_p <= 1:
            raise Error("invalid_sampling", "Top P 需大于 0 且不超过 1。")
        for field, value in (("Top K", top_k), ("种子", seed)):
            if type(value) is not int or not 0 <= value < 2**32:
                raise Error("invalid_sampling", f"{field} 需为 0 到 4294967295 之间的整数。")
        if temperature and top_k != 1 and self.plan.get("flash_draft_bytes") and not self.plan.get("flash_rt_sampling"):
            raise Error("flash_rt_greedy", "此版本的 Flash RT 仅支持贪心，请将温度设为 0。")
        body = dict(model=self.model["id"], messages=messages, max_tokens=limit,
                    temperature=temperature, top_k=top_k, top_p=top_p, seed=seed,
                    reasoning_effort=reasoning_effort, stream=True, stream_options={"include_usage": True})
        # Preserve Bonsai's empty thought markers so a follow-up can reuse the answer.
        if reasoning_effort == "off" and self.model["id"].startswith("ternary-bonsai"):
            body["chat_template_kwargs"] = {"preserve_thinking": True}
        if response_format != "text":
            body["response_format"] = {"type": response_format}
        started = time.monotonic()
        with self.response("/v1/chat/completions", body, timeout=600) as reply:
            result = dict(text="", thinking=False, first_answer_ms=None, request_id=reply.getheader("X-Request-Id"),
                          finish_reason=None, usage=None)
            update(result.copy())
            next_update = 0.
            try:
                for chunk in chat_chunks(reply):
                    if chunk.get("usage"):
                        result["usage"] = chunk["usage"]
                    thinking = result["thinking"]
                    for choice in chunk.get("choices", []):
                        delta = choice["delta"]
                        if delta.get("content"):
                            if result["first_answer_ms"] is None and delta["content"].strip():
                                result["first_answer_ms"] = (time.monotonic() - started) * 1000
                            result["text"] += delta["content"]
                            result["thinking"] = False
                        elif not result["text"] and delta.get("reasoning_content"):
                            result["thinking"] = True
                        if choice.get("finish_reason"):
                            result["finish_reason"] = choice["finish_reason"]
                            result["thinking"] = False
                    if thinking != result["thinking"] or (result["text"] and time.monotonic() >= next_update):
                        update(result.copy())
                        next_update = time.monotonic() + .08
                if not result["finish_reason"]:
                    raise Error("stream_interrupted", "生成流已中断，未收到完整结束事件。")
                return result
            except Error:
                # Flush any visible text still waiting for the next UI update.
                update(dict(result, thinking=False))
                raise

    def snapshot(self):
        state = dict(status="loading", port=self.port, model=None, config=self.config, incarnation=self.incarnation,
                     plan=self.plan, active=0, queued=0, restart_required=self.restart_required,
                     load_trace=self.load_trace.snapshot())
        if self.child.poll() is not None:
            raise Error("unexpected_exit", f"本次启动的 ae 已退出，退出码 {self.child.returncode}。")
        if not self.model:
            return dict(service=state)
        queue = self.call("/v1/requests")
        health = queue.pop("health", None)
        state.update(health if health is not None else self.call("/health"),
                     model=self.model["id"], capabilities=self.model)
        # The native ledger can include long per-chunk traces. The UI only needs
        # the compact timing and usage record for each of the last 32 requests.
        queue["recent"] = [{k: row[k] for k in RECENT_FIELDS if k in row} for row in queue["recent"]]
        return dict(service=state, **queue)

    def close(self):
        with self.closing:
            if stream := self.stream:
                stream.interrupt()
            stop_process(self.child)
