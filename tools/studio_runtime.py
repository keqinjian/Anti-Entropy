"""Studio's local adapter. Only control a child that this process started."""
from contextlib import contextmanager, suppress
from dataclasses import dataclass
import http.client
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time


GOALS = ("balanced", "decode", "ttft", "prefill", "throughput")
CODECS = ("baseline", "residency", "representation", "joint", "phase", "phase-fused", "elastic", "mapped", "adaptive")
QWEN = "qwen4-35b-a3b"
PERFORMANCE = "staged"
MIXED = (PERFORMANCE, "guarded")
BOOST_LAYOUTS = ("mapped", "elastic", "adaptive", "phase")
FLASH_IQ = "flash-iq"
BOOST_MODES = (*MIXED, FLASH_IQ)
FLASH = "qwen3.8-flash-next-q8g"
BONSAI27 = "ternary-bonsai-2.5-27b"
LEGACY_DEFAULTS = dict(kv_pool_tokens=0, kv_format="f32", codec_policy="baseline")
QWEN_KV_HINT = "Qwen4 自适应 KV 需要单卡单路、上下文大于 2,048。请关闭共享池、辅助预填和合批，或改用 FP32。"
FLASH_KV_HINT = "Flash 自适应 KV 需要单流和新建的 Graph 计划。请打开 Graph、关闭双流交错，或改用 FP32。"
LIMITS = ("ram_mib", "pinned_mib", "reserve_mib", "cores", "context", "max_tokens", "parallel", "kv_pool_tokens")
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


class Error(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def integer(value, field, minimum=1, maximum=2**31-1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise Error("invalid_budget", f"{field} 需要 {minimum}–{maximum} 之间的整数。")
    return value


def executable():
    name = "ae.exe" if os.name == "nt" else "ae"
    # Standalone CMake install: <prefix>/share/doc/AntiEntropy/tools/.
    choices = [ROOT / "bin" / name, ROOT / "out/cuda" / name]
    if ROOT.parent.name == "doc" and ROOT.parent.parent.name == "share":
        choices.insert(0, ROOT.parent.parent.parent / "bin" / name)
    return next((p for p in choices if p.is_file()), choices[0])


def environment(**keys):
    env = os.environ.copy()
    # CLI-only experiments are not part of the published plan/profile identity.
    for name in ("AE_API_KEY", "AE_CONTROL_KEY", "AE_CLIENT_KEYS", "AE_BUNNY_OPS", "AE_BUNNY_DEMAND",
                 "AE_TURING_MMA", "AE_TURING_Q5_DP4A", "AE_QWEN_PROMPT_WINDOW", "AE_TEST_EXPECT_TURING"):
        env.pop(name, None)
    return dict(env, CUDA_DEVICE_ORDER="PCI_BUS_ID", **keys)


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
    env = environment(**keys)
    if all_gpus:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    p = subprocess.run(command, env=env, capture_output=True, timeout=timeout,
                       encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    if p.returncode:
        message = p.stderr.strip().splitlines()
        raise Error("engine_error", message[-1][:500] if message else f"ae 退出码 {p.returncode}")
    return p


def explain(error):
    text = str(error)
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
        return Error("helper_devices", "请核对显卡数量与预算。辅助预填需相同的 SM 8.0 或更高架构，每卡至少一核，窗口至少 128 行。")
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


def probe_selected(ae, cfg, cards, help_text=""):
    # M5t has the lightweight inventory only. Do not initialize CUDA during polling.
    help_text = help_text or run([ae, "--help"]).stdout
    if "devices [--gpu N" not in help_text:
        return cards, help_text
    command = [ae, "devices"]
    for grant in cfg["gpus"]:
        command.extend(["--gpu", str(grant["gpu"])])
    selected = json.loads(run(command).stdout)["devices"]
    by_id = {d["gpu"]: d for d in selected}
    return [by_id.get(d["gpu"], dict(d, free_bytes=None)) for d in cards], help_text


def gpu_budget_mib(device, reserve_mib):
    """Inventory has no free-byte reading until the owner probes a selected GPU."""
    total, free = device["vram_bytes"], device.get("free_bytes")
    available = total if free is None else min(total, free)
    return max(0, (available >> 20) - reserve_mib)


def _default_gpu(devices, reserve):
    candidates = []
    for card in devices:
        budget = gpu_budget_mib(card, reserve)
        if budget:
            candidates.append((budget, card))
    if not candidates:
        return []
    # Prefer devices covered by the CUDA preview, then capacity and architecture.
    def priority(candidate):
        mib, device = candidate
        sm = device.get("sm") or 0
        return sm >= 70, (mib + 512) // 1024, sm, mib

    budget, card = max(candidates, key=priority)
    return [dict(gpu=card["gpu"], vram_mib=budget)]


def defaults(host, devices, weights=""):
    reserve = 256
    available = host.get("available_bytes")
    if available is None:
        ram = min(16 * 1024, host.get("ram_bytes", 32 << 30) >> 21)
    else:
        # Leave 6 GiB or half the available RAM on small hosts. With room,
        # 26 GiB covers Qwen4's 40 x 630 MiB experts and staging without disk spill.
        mib = available >> 20
        ram = min(26 * 1024, max(mib // 2, mib - 6 * 1024))
    return dict(weights=weights, gpus=_default_gpu(devices, reserve), ram_mib=max(1, ram),
                pinned_mib=min(128, ram), reserve_mib=reserve, cores=min(4, host.get("physical_cores", 4)),
                context=8192, max_tokens=512, parallel=1, goal="balanced", port=0, inference={}, **LEGACY_DEFAULTS)


def valid_cuts(cuts, minimum):
    return (isinstance(cuts, list) and minimum <= len(cuts) <= 3
            and all(type(c) is int and 2 <= c < 40 for c in cuts)
            and cuts == sorted(set(cuts)))


def normalize(raw, *, portable=False):
    """Read pre-U2 Bonsai settings, then use one model-bound option object."""
    if not isinstance(raw, dict):
        raise Error("invalid_config", "请提交完整的部署配置。")
    cfg = {**LEGACY_DEFAULTS, "inference": {}, **raw}
    opts = cfg["inference"]
    mtp, lookup = cfg.pop("bonsai_mtp", "engine"), cfg.pop("bonsai_lookup", None)
    if mtp != "engine" or lookup is not None:
        legacy = dict(model_id=BONSAI27, mtp=mtp, lookup=lookup)
        if opts and opts != legacy:
            raise Error("invalid_inference", "新旧草稿参数不一致，请重新选择。")
        opts = legacy
    if opts == {}:
        return cfg
    if not isinstance(opts, dict):
        raise Error("invalid_inference", "请选择当前模型的推理参数。")
    model = opts.get("model_id")
    if "replica_lanes" in opts:
        if model != QWEN or opts.keys() - {"model_id", "replica_lanes", "replica_count"}:
            raise Error("replicas", "多副本仅适用于 Qwen4，不能叠加其他推理设置。")
        count = integer(opts.get("replica_count", 2), "副本组数", 2, 3)
        parallel = integer(cfg.get("parallel", 8), "并发路数", 1, 8)
        bounds = {(4, 2): (2, 3), (8, 2): (5, 6), (8, 3): (4, 5)}.get((parallel, count))
        if not bounds:
            raise Error("replicas", "四路支持双副本，八路支持双副本或三副本。")
        integer(opts["replica_lanes"], "首组并发路数", *bounds)
        cfg["inference"] = {} if portable else dict(opts)
        return cfg
    draft_fields = {"model_id", "mtp", "lookup"}
    if model == QWEN:
        draft_fields.update(("matmul", "cpu_experts", "wide_cache", "batch_verify", "prefill_helper",
                             "split", "window", "cuts", "stage_cuts"))
    if model in (QWEN, BONSAI27) and opts.keys() <= draft_fields:
        cpu = integer(opts.get("cpu_experts", 0), "CPU 协助预算", 0, 4)
        mtp, lookup = opts.get("mtp", "0" if cpu else "engine"), opts.get("lookup", 0 if cpu else None)
        if mtp not in ("engine", "auto", "0", "1", "2", "3", "4"):
            raise Error("invalid_draft", "MTP 支持引擎选择、自动调节或 0–4。")
        if lookup is not None:
            integer(lookup, "文本查找长度", 0, 30 if model == QWEN else 31)
        helper, wide = opts.get("prefill_helper", False), opts.get("wide_cache", False)
        split, window, cuts = opts.get("split"), opts.get("window"), opts.get("cuts")
        if type(helper) is not bool or (not helper and any(x is not None for x in (split, window, cuts))):
            raise Error("invalid_helper", "请先开启辅助预填，再指定分层或窗口。")
        if type(wide) is not bool or (wide and helper):
            raise Error("invalid_wide_cache", "单卡宽窗与辅助预填不能同时启用。")
        verify = opts.get("batch_verify", False)
        if type(verify) is not bool or (verify and (helper or (mtp in ("engine", "0") and not lookup))):
            raise Error("batch_verify", "单卡联合验证需要明确开启 MTP 或原文查找，不能搭配辅助预填。")
        math = opts.get("matmul", "strict")
        stage_cuts = opts.get("stage_cuts")
        if "stage_cuts" in opts:
            if portable:
                raise Error("stage_cuts", "固定分层与本机显卡顺序绑定，请移除偏好中的切点并在本机重新预览。")
            if not valid_cuts(stage_cuts, 1):
                raise Error("stage_cuts", "固定分层需要 1–3 个严格递增的整数切点，范围为 2–39。")
            if helper or wide or verify or (math != "strict" and len(stage_cuts) != 1):
                raise Error("stage_cuts", "固定分层仅双卡支持 Boost，不能搭配辅助预填、单卡宽窗或联合验证。")
            grants = cfg.get("gpus")
            if grants is not None and (not isinstance(grants, list) or len(grants) != len(stage_cuts) + 1):
                raise Error("stage_cuts", "固定分层需要 2–4 张显卡，切点数应比显卡数少一。请核对显卡顺序。")
        if math not in ("strict", *MIXED) or (helper and math != "strict" and (window != 4096 or math != PERFORMANCE)):
            raise Error("invalid_matmul", "Boost 适用于单卡、双卡单路 Qwen4 或 4,096 行的辅助预填。")
        if cpu and cfg["codec_policy"] == "elastic" and (math != "strict" or wide or helper or verify or mtp != "0" or lookup != 0):
            raise Error("cpu_experts", "双路动态缓存需使用日用档，关闭 MTP、原文查找、大窗口、辅助预填和联合验证。")
        if cpu and (wide or helper or verify or mtp not in ("0", "1", "2", "auto") or lookup != 0):
            raise Error("cpu_experts", "CPU 协助需关闭大窗口、辅助预填、联合验证和原文查找。单路 MTP 可选自动、1 或 2 步。")
        custom = math != "strict" or wide or helper or verify or stage_cuts is not None or mtp != "engine" or lookup is not None
        opts = dict(model_id=model, mtp=mtp, lookup=lookup) if custom else {}
        if stage_cuts:
            opts["stage_cuts"] = stage_cuts.copy()
        if cpu and not portable:
            opts["cpu_experts"] = cpu
        if math != "strict":
            opts["matmul"] = math
        if wide:
            opts["wide_cache"] = True
        if verify:
            opts["batch_verify"] = True
        if helper:
            if split is not None:
                integer(split, "辅助卡层数", 2, 39)
            if window is not None:
                integer(window, "辅助预填窗口", 128, 4096)
            opts.update(prefill_helper=True, split=split, window=window)
            if cuts is not None:
                if split is not None or not valid_cuts(cuts, 2):
                    raise Error("helper_cuts", "分界需为 2–39 之间的递增整数，不能与双卡层数同时指定。")
                opts["cuts"] = cuts.copy()
    elif model == FLASH and opts.keys() <= {
            "model_id", "graph", "checkpoint_mib", "draft_dir", "turn_cache", "duet", "rt_chain", "ahead", "matmul"}:
        math = opts.get("matmul", "strict")
        if math not in ("strict", FLASH_IQ):
            raise Error("invalid_matmul", "Flash 仅支持日用严格档或预览确认的 Flash Boost。")
        graph, path = opts.get("graph", False), opts.get("draft_dir", "")
        if type(graph) is not bool or not isinstance(path, str) or (portable and "draft_dir" in opts):
            raise Error("invalid_flash", "请核对 Graph 设置。导入偏好不能包含 RT 目录。")
        checkpoint = integer(opts.get("checkpoint_mib", 0), "断点上限", 0)
        turn = opts.get("turn_cache", False)
        if type(turn) is not bool or (turn and not (graph and checkpoint)):
            raise Error("flash_turn", "加速追问需要开启 Graph 并设置正数断点预算。")
        duet = opts.get("duet", False)
        if type(duet) is not bool or (duet and not path.strip()):
            raise Error("flash_duet", "双流交错需要先配置本机 Flash RT 草稿。")
        chain = False if portable else opts.get("rt_chain", False)
        if (type(chain) is not bool and chain != "auto") or (chain and not path.strip()):
            raise Error("flash_chain", "三行验证需要先配置本机 Flash RT 草稿。")
        ahead = False if portable else opts.get("ahead", False)
        if type(ahead) is not bool or (ahead and (duet or not graph or not chain)):
            raise Error("flash_ahead", "提前验证需要开启 Graph、选择 RT 自动或双步，并关闭双流交错。")
        opts = (dict(model_id=FLASH, graph=graph, checkpoint_mib=checkpoint, draft_dir=path)
                if graph or checkpoint or path or math == FLASH_IQ else {})
        if math == FLASH_IQ:
            opts["matmul"] = math
        if turn:
            opts["turn_cache"] = True
        if duet:
            opts["duet"] = True
        if chain:
            opts["rt_chain"] = chain
        if ahead:
            opts["ahead"] = True
    else:
        raise Error("invalid_inference", "未知的模型或推理选项。")
    cfg["inference"] = opts
    return cfg


def matmul(config):
    return config.get("inference", {}).get("matmul", "strict")


def expert_pair(config):
    return (config.get("codec_policy") == "elastic" and config["parallel"] == 2
            and bool(config["inference"].get("cpu_experts")))


def qwen_initial_layout(config):
    """Translate single-lane layouts exactly representable by Bunny's recipe axes."""
    opts, codec = config.get("inference", {}), config.get("codec_policy")
    cards = len(config.get("gpus", ()))
    if (opts.get("model_id") != QWEN or codec not in BOOST_LAYOUTS or config.get("goal") != "balanced"
            or config.get("parallel") != 1 or cards not in (1, 2)
            or (cards == 2 and (codec == "elastic" or opts.get("wide_cache")))
            or (opts.get("cpu_experts") and codec != "mapped")
            or opts.keys() - {"model_id", "matmul", "wide_cache", "cpu_experts", "mtp", "lookup"}):
        return None
    mtp, lookup = opts.get("mtp", "engine"), opts.get("lookup")
    if mtp not in ("engine", "auto", "0", "1", "2") or lookup not in (None, 0, 7, 15):
        return None
    recipe = dict(codec=codec)
    if matmul(config) in MIXED or opts.get("wide_cache"):
        recipe["cache"] = "auto"
    if opts.get("wide_cache"):
        recipe["window"] = 4096
    if opts.get("cpu_experts"):
        recipe["cpu_experts"] = opts["cpu_experts"]
    if mtp != "engine":
        recipe["mtp"] = mtp
    if lookup is not None:
        recipe["lookup"] = lookup
    return recipe


def bunny_layout(config):
    """Both Flash Boost and ahead require phase for the entire trial."""
    if qwen_initial_layout(config):
        return True
    required = "phase" if matmul(config) == FLASH_IQ or config.get("inference", {}).get("ahead") else "baseline"
    return config.get("codec_policy", "baseline") == required


def bunny_owner_options(config):
    """Return options owned by the operator, or None for a conflicting manual plan."""
    opts = config["inference"]
    if not opts or qwen_initial_layout(config):
        return []
    if (opts.get("model_id") == QWEN and len(config["gpus"]) in (1, 2)
            and opts.keys() <= {"model_id", "matmul", "mtp", "lookup", "wide_cache"}
            and opts["mtp"] == "engine" and opts["lookup"] is None):
        if opts.get("wide_cache"):
            # Native recipes always start from the balanced goal.
            return [] if len(config["gpus"]) == 1 and config["goal"] == "balanced" and config["parallel"] == 1 else None
        if matmul(config) in MIXED and config["parallel"] == 1:
            return []
    if (opts.get("model_id") == FLASH and opts["draft_dir"] and opts.get("turn_cache")
            and len(config["gpus"]) == 2 and not opts.get("duet")):
        flags = ["--flash-checkpoint-mib", str(opts["checkpoint_mib"]), "--flash-draft", opts["draft_dir"]]
        if opts.get("ahead") and opts.get("rt_chain") == "auto" and config["goal"] == "balanced":
            return [*flags, "--flash-ahead"]
        if not opts.get("rt_chain"):
            return flags
    return None


def qwen_tuning_base(config, plan=None, *, keep_cache=True):
    """Keep the operator's precision and grants. Bunny owns layout, draft and CPU work."""
    opts = config["inference"]
    keep = {k: opts[k] for k in ("matmul", "wide_cache") if k in opts}
    if not keep_cache or (plan and plan.get("projection_cache_bytes") == 0):
        keep.pop("wide_cache", None)
    if keep:
        keep["model_id"] = QWEN
    return normalize(dict(config, inference=keep, codec_policy="baseline", goal="balanced"))


def bunny_handoff(config, *, supports_ahead=False, plan=None):
    """Offer a separate calibration setup without changing the saved deployment."""
    opts = config["inference"]
    if opts.get("model_id") == FLASH and opts.get("draft_dir") and config["codec_policy"] in ("baseline", "phase"):
        if supports_ahead and opts.get("ahead"):
            keep, mode = dict(opts, rt_chain="auto"), "phase"
        else:
            keep = {k: v for k, v in opts.items() if k not in ("rt_chain", "ahead")}
            mode = "phase" if matmul(config) == FLASH_IQ else "baseline"
        target = normalize(dict(config, inference=keep, codec_policy=mode, goal="balanced"))
    elif (opts.get("model_id", (plan or {}).get("model_id", QWEN)) == QWEN
          and config["parallel"] == 1 and len(config["gpus"]) <= 2
          and not opts.get("prefill_helper") and (opts or config["codec_policy"] in BOOST_LAYOUTS)):
        target = qwen_tuning_base(config, plan)
    else:
        return None
    if target != config and bunny_owner_options(target) is not None:
        return dict(inference=target["inference"], codec_policy=target["codec_policy"], goal=target["goal"])


def reset_matmul(config, notes):
    """A saved preference describes the previous choice, never a new authorization."""
    if matmul(config) in BOOST_MODES:
        opts = {k: v for k, v in config["inference"].items() if k != "matmul"}
        config["inference"] = normalize({"inference": opts})["inference"]
        notes.append("原配置使用高性能档，本次已回到日用。预览确认模型后，可手动重新选择高性能。")


def reset_stage_cuts(config, notes):
    if config["inference"].get("stage_cuts"):
        options = {k: v for k, v in config["inference"].items() if k != "stage_cuts"}
        config["inference"] = normalize({"inference": options})["inference"]
        notes.append("显卡已变化，已清除固定分层。请按新显卡顺序重新预览。")


def reset_kv(config, notes):
    if config.get("kv_format") == "adaptive":
        config["kv_format"] = "f32"
        notes.append("原配置允许自适应 KV。更换权重或设备后已恢复 FP32，如需压缩历史请重新选择。")


def check_kv(config, model_id=None):
    """Validate the operator's grant before the engine decides the physical layout."""
    policy = config.get("kv_format", "f32")
    if policy == "f32":
        return
    if policy != "adaptive":
        raise Error("invalid_kv_format", "历史精度请选择 FP32 或自适应 KV。")
    opts = config["inference"]
    model = model_id or opts.get("model_id")
    single = config["parallel"] == 1 and not config["kv_pool_tokens"]
    if model == FLASH:
        if not single or not opts.get("graph") or opts.get("duet"):
            raise Error("invalid_kv_format", FLASH_KV_HINT)
    elif model and model != QWEN:
        raise Error("invalid_kv_format", "仅 Qwen4 和 Flash Next 支持自适应 KV。请改用 FP32。")
    elif (not single or len(config.get("gpus", config.get("vram_mib", ()))) != 1 or config["context"] <= 2048
          or opts.get("prefill_helper") or opts.get("batch_verify") or opts.get("replica_lanes")):
        raise Error("invalid_kv_format", QWEN_KV_HINT)


def check_limits(raw, host=None):
    if raw["goal"] not in GOALS:
        raise Error("invalid_goal", "请选择已登记的运行目标。")
    if raw["codec_policy"] not in CODECS:
        raise Error("invalid_codec", "请选择已登记的压缩与驻留策略。")
    if matmul(raw) in MIXED:
        if not qwen_boost_layout(raw):
            raise Error("invalid_matmul", "Boost 的低显存或双卡分层方案需单路。辅助预填需分阶段布局。")
    if raw["inference"].get("model_id") in (BONSAI27, FLASH) and raw["parallel"] != 1:
        raise Error("invalid_draft", "Bonsai 草稿和 Flash 推理选项仅支持单路。")
    for field in LIMITS:
        integer(raw[field], field, 0 if field in ("pinned_mib", "reserve_mib", "kv_pool_tokens") else 1)
    if host:
        integer(raw["cores"], "cores", 1, host["physical_cores"])
    integer(raw["parallel"], "parallel", 1, 8)
    if raw["inference"].get("ahead") and (raw["codec_policy"] != "phase" or raw["cores"] < 2):
        raise Error("flash_ahead", "提前验证需要分阶段驻留和至少两个 CPU 核心。")
    if raw["inference"].get("cpu_experts") and raw["codec_policy"] == "elastic":
        if raw["parallel"] != 2 or raw["kv_pool_tokens"] or raw["cores"] < 4 or raw["context"] < 512:
            raise Error("cpu_experts", "动态缓存的 CPU 协助需要双路、独立 KV、至少 4 个物理核和每路 512 个上下文位置。")
    elif raw["inference"].get("cpu_experts"):
        pair = raw["parallel"] == 2 and raw["kv_pool_tokens"]
        if pair and raw["inference"]["mtp"] != "0":
            raise Error("cpu_experts", "双路 CPU 协助需关闭 MTP。请改为单路或关闭草稿。")
        if raw["codec_policy"] != "mapped" or raw["cores"] < 4 or (raw["parallel"] != 1 and not pair):
            raise Error("cpu_experts", "CPU 协助需要 GPU 直取专家、至少 4 个物理核，选择单路或开启共享 KV 池的双路。")
    if raw["inference"].get("replica_lanes"):
        count = raw["inference"].get("replica_count", 2)
        integer(raw["context"], "多副本每路上下文", 4096, 262144)
        if raw["kv_pool_tokens"] or raw["cores"] < count or raw["codec_policy"] != "baseline":
            raise Error("replicas", f"多副本需要默认分配、独立上下文和至少 {count} 个物理核，请关闭共享 KV 池。")
    if raw["inference"].get("batch_verify") and raw["parallel"] < 2:
        raise Error("batch_verify", "联合验证需要 2–8 路并发。")
    if raw["max_tokens"] >= raw["context"] or raw["pinned_mib"] > raw["ram_mib"]:
        raise Error("invalid_budget", "输出上限需小于上下文，锁页内存需计入 RAM。")
    if raw["inference"].get("wide_cache") and (
            raw["goal"] not in ("balanced", "decode") or raw["codec_policy"] not in ("baseline", "phase")
            or raw["context"] < 4096 or (raw["codec_policy"] == "phase" and raw["parallel"] != 1)):
        raise Error("invalid_wide_cache", "单卡宽窗需均衡或连续生成、至少 4,096 个上下文位置，支持默认布局或单路分阶段驻留。")
    pool, context, lanes = raw["kv_pool_tokens"], raw["context"], raw["parallel"]
    capacity = ((context + 63) // 64) * 64 * lanes
    if pool and (lanes < 2 or context <= 2048 or pool % 64 or not context <= pool <= capacity):
        raise Error("invalid_budget", "共享 KV 池要求多路、每路上下文大于 2048，"
                    f"池大小为 {context}–{capacity} 之间的 64 倍数。填 0 可关闭。")


def compact_config(config):
    """New default controls must not fork old state or invalidate old presets."""
    result = {k: v for k, v in config.items() if k not in LEGACY_DEFAULTS or v != LEGACY_DEFAULTS[k]}
    if not result.get("inference"):
        result.pop("inference", None)
    return result


def helpers(plan):
    head = plan.get("prefill_helper")
    return [head, *head.get("following", ())] if head else []


def helper_sms(config, devices):
    by_gpu = {d["gpu"]: d.get("sm", 0) for d in devices}
    return [by_gpu.get(g["gpu"], 0) for g in config["gpus"]]


def qwen_boost_layout(config):
    opts = config.get("inference", {})
    mode = config.get("codec_policy", "baseline")
    if opts.get("prefill_helper"):
        return mode == "phase" and opts.get("window") == 4096
    if opts.get("replica_lanes"):
        return False
    if mode == "baseline":
        return True
    return config["parallel"] == 1 and mode in BOOST_LAYOUTS


def qwen_boost_mode(config, devices):
    """Choose a candidate on known devices. The native preview confirms feasibility."""
    if config.get("inference", {}).get("model_id", QWEN) != QWEN or not qwen_boost_layout(config):
        return None
    sms = helper_sms(config, devices)
    if config.get("inference", {}).get("prefill_helper"):
        if len(sms) >= 2 and sms[0] >= 80 and all(s == sms[0] or (sms[0], s) == (89, 70) for s in sms[1:]):
            return PERFORMANCE
        return None
    if (len(sms) == 1 or (len(sms) == 2 and config["parallel"] == 1)) and min(sms) >= 70:
        return "guarded" if 70 in sms or max(sms) >= 80 else PERFORMANCE


def needs_phase(config, devices):
    return config["inference"].get("prefill_helper") and (
        matmul(config) == PERFORMANCE or 70 in helper_sms(config, devices))


def check_volta_cuts(config, devices, ends):
    for sm, end in zip(helper_sms(config, devices)[1:], ends):
        if sm == 70 and end > 20:
            raise Error("helper_cuts", "高性能档的 SM 70 副卡只能处理第 0–19 层。请将其结束切点调至 20 以内或恢复自动分段。")


def check_staged_helpers(config, plan, devices, chain):
    primary = plan["stages"][0]
    parts = [primary, *chain]
    ends = [s.get("layers", s.get("end", 0)) for s in chain]
    if (not plan.get("sgemm") or plan.get("batch_verify") or plan.get("codec_policy") != "phase"
            or plan.get("resident_expert_layers") != 40 or primary.get("end") != 40 or primary.get("begin") != 0
            or ends[0] < 2 or any(s.get("begin", 0) != a or not a < b < 40
                                  for s, a, b in zip(chain, [0, *ends[:-1]], ends))
            or any(not 0 < s.get("bytes", 0) <= (g["vram_mib"] << 20) for s, g in zip(parts, config["gpus"]))
            or plan.get("vram_bytes") != sum(s["bytes"] for s in parts)):
        raise Error("helper_mismatch", "混合预填未按所选显存分配、主卡全驻留和连续分层执行。请重新预览或改用日用。")
    check_volta_cuts(config, devices, ends)


def replica_specs(config):
    gpus, first = config["gpus"], config["inference"]["replica_lanes"]
    if config["inference"].get("replica_count") == 3:
        return ((gpus[:1], first, 4096), (gpus[1:-1], 7-first, 2048), (gpus[-1:], 1, 2048))
    return ((gpus[:1], first, 4096), (gpus[1:], config["parallel"]-first, 2048))


def check_replicas(config, plan):
    specs = replica_specs(config)
    count = len(specs)
    groups = plan.get("replicas") or []
    expected = dict(model_id=QWEN, matmul="strict", context_per_lane=config["context"], kv_pool_tokens=0,
                    sgemm=True, adaptive_mtp=True, lookup_max=7,
                    resident_expert_layers=40, max_expert_h2d_per_step=0)
    if (plan.get("replica_count") != count or len(groups) != count or plan.get("parallel") != config["parallel"]
            or not plan.get("batch_decode") or not plan.get("batch_verify")
            or any(p.get(k) != v for p in [plan, *groups] for k, v in expected.items())
            or any(p.get("prefill_helper") or p.get("cpu_gate_slots") for p in [plan, *groups])):
        raise Error("replicas", "副本数量、计算档、独立上下文或联合验证与设置不符。请重新预览。")

    def share(n, i):
        return n // count + (i < n % count)

    ram = sum(p.get("ram_limit_bytes", 0) for p in groups)
    pinned = peak = total = 0
    stages = []
    for i, (grants, lanes, window) in enumerate(specs):
        p = groups[i]
        required = dict(replica=i, parallel=lanes, prefill_window=window, codec_policy="baseline",
                        batch_decode=lanes > 1, batch_verify=lanes > 1,
                        cores=share(config["cores"], i), ram_limit_bytes=share(ram, i),
                        pinned_limit_bytes=share(config["pinned_mib"] << 20, i))
        if (any(p.get(k) != v for k, v in required.items()) or ram > config["ram_mib"] << 20
                or not 0 <= p.get("pinned_bytes", -1) <= p.get("peak_pinned_bytes", -1) <= p["pinned_limit_bytes"]
                or max(p.get("peak_host_bytes", 0), p["peak_pinned_bytes"] + p.get("ple_mapping_bytes", 0)
                       + (256 << 20)) > p["ram_limit_bytes"]
                or any(p.get(k) for k in ("mapped_embedding_bytes", "mapped_expert_bytes", "ssd_backing_bytes",
                                          "expert_cache_slots", "decode_extra_slots"))):
            raise Error("replicas", f"副本 {'ABC'[i]} 的并发、窗口、驻留或主机配额与预算不符。")
        # Stages may be reordered within a group. Charge each physical GPU exactly once.
        caps = {g["gpu"]: g["vram_mib"] << 20 for g in grants}
        end = used = 0
        for s in p.get("stages", ()):
            if (s.get("replica") != i or s.get("begin") != end or s.get("end", 0) <= end
                    or not 0 < s.get("bytes", 0) <= caps.pop(s.get("gpu"), 0)
                    or s.get("kv_loan_slots") or s.get("decode_extra_slots")):
                raise Error("replicas", f"副本 {'ABC'[i]} 的显卡、分层或显存用量与预算不符。")
            end = s["end"]
            used += s["bytes"]
            stages.append(s)
        if caps or end != 40 or used != p.get("vram_bytes"):
            raise Error("replicas", f"副本 {'ABC'[i]} 未按选卡和显存额度常驻全部 40 层。")
        total += used
        if plan.get("parallel_load"):
            peak += p["peak_pinned_bytes"]
        else:
            peak = max(peak, pinned + p["peak_pinned_bytes"])
        pinned += p["pinned_bytes"]
    if (stages != plan.get("stages") or total != plan.get("vram_bytes")
            or pinned != plan.get("pinned_bytes") or peak != plan.get("peak_pinned_bytes")):
        raise Error("replicas", "各组分配与副本总账不符。请重新预览。")


def check_kv_plan(config, plan):
    # A Bunny grant opens a choice. An omitted action still runs the FP32 control.
    requested = chosen = config.get("kv_format", "f32")
    grant = plan.get("bunny", {})
    if grant.get("format") == "bunny-service-v2":
        chosen = plan.get("bunny_recipe", {}).get("kv", "f32")
        if grant.get("requested_kv_format", "f32") != requested or chosen not in ("f32", requested):
            raise Error("kv_mismatch", "Bunny 的 KV 授权与当前配置不同。请重新预览并校准。")
    elif grant and requested != "f32":
        raise Error("kv_mismatch", "自适应 KV 需要 Bunny v2。请重新校准或改用 FP32。")
    if chosen == "f32" and any(p.get("kv_format", "f32") != "f32" or p.get("kv_fp16_layers")
                               or p.get("kv_i8_layers") for p in (plan, *plan.get("replicas", ()))):
        raise Error("kv_mismatch", "本次应使用 FP32 历史，引擎却报告了压缩的 KV。请重新预览。")
    if requested == "f32":
        return

    model = plan.get("model_id")
    check_kv(config, model)
    if (model not in (QWEN, FLASH) or plan.get("parallel") != 1 or plan.get("context_per_lane") != config["context"]
            or plan.get("kv_pool_tokens") != 0 or plan.get("batch_decode") or plan.get("batch_verify")
            or plan.get("prefill_helper") or plan.get("flash_duet") or (model == FLASH and not plan.get("graph"))):
        raise Error("kv_mismatch", "引擎未按配置提供单路私有 KV。请核对模型、上下文和 Graph 设置。")
    layers, half, i8 = (plan.get(k, -1) for k in ("kv_layers", "kv_fp16_layers", "kv_i8_layers"))
    if i8 == layers:
        layout = "prefix8" if plan.get("kv_prefix_tokens") else "i8"
    elif half == layers:
        layout = "f16"
    else:
        layout = "mixed" if half or i8 else "f32"
    used, full = plan.get("kv_bytes", 0), plan.get("kv_f32_bytes", 0)
    if (layers <= 0 or min(half, i8) < 0 or half + i8 > layers or plan.get("kv_format") != layout
            or not 0 < used <= full or (layout == "f32") != (used == full)):
        raise Error("kv_mismatch", "引擎返回的 KV 精度、层数或占用不完整或不一致。请升级引擎后重新预览。")


def check_stage_cuts(config, plan):
    stages = plan.get("stages") or []
    grants = config["gpus"]
    bounds = [0, *config["inference"]["stage_cuts"], 40]
    if (plan.get("prefill_helper") or len(stages) != len(grants) or len(bounds) != len(stages) + 1
            or (len(stages) >= 3 and plan.get("resident_expert_layers") != 40)
            or any(stage.get("gpu") != grant["gpu"] or stage.get("begin") != bounds[i]
                   or stage.get("end") != bounds[i+1] or not 0 < stage.get("bytes", 0) <= (grant["vram_mib"] << 20)
                   for i, (stage, grant) in enumerate(zip(stages, grants)))
            or plan.get("vram_bytes") != sum(stage["bytes"] for stage in stages)):
        raise Error("stage_mismatch", "引擎未按指定显卡顺序、切点和显存预算分配 40 层。请重新预览。")


def check_inference(config, plan, devices=()):
    """Inspect both the engine's preview and its actual startup plan."""
    check_kv_plan(config, plan)
    if plan.get("model_id") == QWEN:
        limits = dict(context_per_lane=config["context"], parallel=config["parallel"],
                      kv_pool_tokens=config["kv_pool_tokens"])
        if any(k in plan and plan[k] != v for k, v in limits.items()):
            raise Error("layout_mismatch", "Qwen4 的上下文、并发或共享 KV 池与所选预算不同，请重新预览。")
    math = matmul(config)
    if plan.get("matmul", "strict") != math:
        raise Error("matmul_mismatch", "引擎报告的计算档与所选设置不同。请重新预览或改用日用。")
    opts = config["inference"]
    ahead = opts.get("ahead", False)
    if plan.get("flash_ahead", False) is not ahead or (ahead and (
            plan.get("parallel") != 1 or plan.get("codec_policy") != "phase"
            or plan.get("flash_duet") or plan.get("mtp_cost"))):
        raise Error("flash_ahead", "提前验证与引擎计划不符，请核对双卡单流设置或关闭此选项。")
    if opts.get("replica_lanes"):
        return check_replicas(config, plan)
    if plan.get("replicas"):
        raise Error("replicas", "当前配置未选择多副本。请重新预览。")
    assist = opts
    if (plan.get("bunny", {}).get("format") == "bunny-service-v2"
            and (not opts or (opts.get("model_id") == QWEN and bunny_layout(config)
                              and bunny_owner_options(config) is not None))):
        assist = plan.get("bunny_recipe", {})
    cpu = assist.get("cpu_experts", 0)
    if plan.get("cpu_gate_slots", 0) != cpu:
        raise Error("cpu_experts", "CPU 协助预算与所选设置不符。请核对 AVX2/FMA、锁页额度和显存，或关闭协助。")
    if expert_pair(config):
        # The native plan sees the actual upload slots after other reservations.
        loaders = plan.get("cpu_upload_workers", 0)
        workers = config["cores"] - 1 - loaders
        expected = dict(model_id=QWEN, matmul="strict", codec_policy="elastic", parallel=2,
                        batch_decode=True, batch_verify=False, graph=False, sgemm=True,
                        prefill_window=512, prefill_slice=512, prefix_cache=False, kv_pool_tokens=0,
                        mtp_max=0, lookup_max=0, adaptive_mtp=False, mapped_expert_bytes=0, cpu_gate_workers=workers)
        if (loaders < 0 or workers < 3 or any(plan.get(k) != v for k, v in expected.items())
                or plan.get("elastic_slots", 0) < 256
                or plan["elastic_slots"] != plan.get("expert_cache_slots")):
            raise Error("cpu_experts", "双路动态缓存的合批、预填窗口或 CPU 分工与所选设置不符。请重新预览。")
    elif cpu and plan.get("model_id") == FLASH:
        stages = plan.get("stages", [])
        if (len(stages) != 1 or not stages[0].get("host_slots") or plan.get("codec_policy") != "phase"
                or plan.get("cpu_gate_workers") != config["cores"] - 3 or plan.get("parallel") != 1
                or config["parallel"] != 1 or plan.get("graph") or plan.get("mtp_max")):
            raise Error("cpu_experts", "Flash 预填协助需要单卡、单路和主存专家缓存。请重新预览。")
    elif cpu:
        depth = plan.get("mtp_max", 0)
        single = plan.get("parallel") == 1 and plan.get("model_id") == QWEN and plan.get("codec_policy") == "mapped"
        expected = str(assist.get("mtp", "0"))
        auto = expected == "auto"
        if (str(depth) != ("2" if auto else expected) or bool(plan.get("adaptive_mtp")) != auto or plan.get("lookup_max")
                or plan.get("batch_verify") or (depth and (not single or depth not in (1, 2)))):
            raise Error("cpu_experts", "CPU 协助时，单路 MTP 可选自动、1 或 2 步。请核对计划并关闭原文查找。")
        # MTP verification stays on the GPU, releasing the decode coordinator for prefill.
        workers = config["cores"] - (1 if depth else 2)
        if (plan.get("cpu_gate_workers") != workers or plan.get("parallel") != config["parallel"]
                or not plan.get("graph") or not plan.get("mapped_expert_bytes")):
            raise Error("cpu_experts", "未按指定核数和路数启用 CPU 协助和 GPU 直取。请重新预览。")
    if cpu and not expert_pair(config) and config["parallel"] == 2 and (plan.get("batch_decode")
            or plan.get("kv_pool_tokens") != config["kv_pool_tokens"]):
        raise Error("cpu_experts", "双路直取需要按预算共享 KV，逐路执行解码。请重新预览。")
    if math == FLASH_IQ and plan.get("boost_matmul") != FLASH_IQ:
        raise Error("matmul_mismatch", "本次计划未确认 Flash Boost，请切回日用重新预览。")
    adaptive = config.get("kv_format") == "adaptive"
    if adaptive or cpu or (math in BOOST_MODES and not opts.get("prefill_helper")):
        caps = {g["gpu"]: g["vram_mib"] << 20 for g in config["gpus"]}
        stages = plan.get("stages", [])
        if ((math in BOOST_MODES and not plan.get("sgemm")) or plan.get("prefill_helper")
                or len(stages) != len(caps) or {s.get("gpu") for s in stages} != caps.keys()
                or any(not 0 < s.get("bytes", 0) <= caps[s["gpu"]] for s in stages)
                or not 0 < plan.get("vram_bytes", 0) <= sum(caps.values())
                or (adaptive and not plan["kv_bytes"] <= plan["vram_bytes"] == sum(s["bytes"] for s in stages))):
            raise Error("kv_mismatch" if adaptive else "matmul_mismatch",
                        "计算方式、显卡或显存分配与所选设置不符。请重新预览。")
    if not opts:
        return
    if plan.get("model_id") != opts["model_id"]:
        raise Error("inference_model", "推理选项与当前模型不匹配，请重置推理参数后再预览。")
    if opts.get("stage_cuts"):
        check_stage_cuts(config, plan)
    if opts.get("wide_cache") and plan.get("prefill_window") != 4096:
        raise Error("wide_cache_mismatch", "引擎未采用 4096 行预填窗口，请核对预算或关闭单卡宽窗。")
    if opts.get("batch_verify") and not plan.get("batch_verify"):
        raise Error("batch_verify", "引擎未启用联合验证，请核对版本或关闭此选项。")
    if opts["model_id"] == FLASH:
        cap = opts["checkpoint_mib"] << 20
        calibrated = plan.get("bunny", {}).get("format") == "bunny-service-v2"
        if calibrated and plan["bunny"].get("flash_ahead", False) is not ahead:
            raise Error("flash_ahead", "Bunny 未按当前部署绑定提前验证，请重新校准。")
        chain = plan.get("bunny_recipe", {}).get("mtp", "1") if calibrated else opts.get("rt_chain")
        depth = 2 if chain in (True, "auto", "cost", "2") else 1
        if depth == 2:
            stages = plan.get("stages", [])
            if (plan.get("adaptive_mtp", False) != (chain in ("auto", "cost"))
                    or plan.get("mtp_cost", False) != (chain == "cost")
                    or plan.get("flash_rt_max_proposals", 1) != 2 or len(stages) != 2
                    or not plan.get("resident_expert_layers") or plan["resident_expert_layers"] != stages[-1].get("end")
                    or any(s.get("gpu") != g["gpu"] or not 0 < s.get("bytes", 0) <= (g["vram_mib"] << 20)
                           for s, g in zip(stages, config["gpus"]))):
                raise Error("flash_chain", "当前计划不支持所选双卡常驻三行验证。请核对显存或切回 RT 单步。")
        if opts.get("duet") and type(plan.get("flash_duet")) is not bool:
            raise Error("flash_duet", "引擎未报告双流交错状态，请升级引擎或关闭此选项。")
        if opts.get("turn_cache") and not plan.get("flash_turn_cache"):
            raise Error("flash_turn", "当前引擎未启用追问加速，请核对版本或关闭此选项。")
        if ((opts["graph"] and not plan["graph"])
                or (cap and not 0 < plan["flash_checkpoint_bytes"] <= cap)
                or (opts["draft_dir"] and (plan["mtp_max"] != depth or not plan["flash_draft_bytes"]))):
            raise Error("flash_mismatch", "实际计划未采用指定的 Graph、断点预算或 RT 草稿，请重新预览。")
        return
    if opts.get("prefill_helper"):
        chain = helpers(plan)
        order = [stage["gpu"] for stage in (*plan["stages"], *chain)]
        requested = [opts["split"]] if opts["split"] else opts.get("cuts")
        if (len(plan["stages"]) != 1 or order != [g["gpu"] for g in config["gpus"]]
                or (requested and [s.get("layers", s.get("end")) for s in chain] != requested)
                or (opts["window"] and plan["prefill_window"] != opts["window"])):
            raise Error("helper_mismatch", "引擎未按所选顺序、分层和窗口分配辅助卡。请检查版本并重新预览。")
        if math == PERFORMANCE:
            check_staged_helpers(config, plan, devices, chain)
    mtp, lookup = opts["mtp"], opts["lookup"]
    if mtp == "engine" and lookup is None:
        return
    actual = "auto" if plan["adaptive_mtp"] else str(plan["mtp_max"])
    if ((mtp != "engine" and mtp != actual) or (mtp == "auto" and plan.get("mtp_max") != 2)
            or (lookup is not None and lookup != plan["lookup_max"])):
        raise Error("draft_mismatch", "引擎计划与手动指定的草稿参数不符，请核对权重及预算。")


def local_path(path):
    if (not isinstance(path, str) or not path.strip() or "\0" in path or "://" in path
            or path.replace("\\", "/").startswith("//")):
        raise Error("invalid_weights", "请指定本机文件或目录。")
    return Path(path).resolve()


def configuration(source, host, devices, *, require_weights=True):
    raw = normalize(source)
    if not require_weights:
        raw.setdefault("weights", "")
    if set(raw) != {"weights", "gpus", "goal", "port", "inference", *LEGACY_DEFAULTS, *LIMITS}:
        raise Error("invalid_config", "请提交完整的设备、预算、目标和模型路径。")
    if require_weights:
        model = local_path(raw["weights"])
        if not (model.is_dir() or (model.suffix.lower() == ".gguf" and model.is_file())):
            raise Error("invalid_weights", "权重路径不存在，或文件不是 GGUF。")
        raw["weights"] = str(model)
    check_limits(raw, host)
    if not isinstance(raw["gpus"], list) or not 1 <= len(raw["gpus"]) <= 4:
        raise Error("invalid_gpu", "请选择 1 到 4 张可用显卡。")
    check_kv(raw, source.get("inference", {}).get("model_id"))
    available = {d["gpu"] for d in devices}
    for grant in raw["gpus"]:
        if not isinstance(grant, dict) or set(grant) != {"gpu", "vram_mib"}:
            raise Error("invalid_gpu", "每张卡都需要设备编号和显存上限。")
        gpu = integer(grant["gpu"], "gpu", 0)
        if gpu not in available:
            raise Error("invalid_gpu", "显卡不可见或重复，请重新探测设备。")
        available.remove(gpu)
        integer(grant["vram_mib"], "vram_mib")
    opts = raw["inference"]
    if opts.get("replica_lanes"):
        if raw["parallel"] == 4 and len(raw["gpus"]) != 2:
            raise Error("replicas", "四路双副本需要两张显卡，每组独占一张。")
        if len(raw["gpus"]) < opts.get("replica_count", 2):
            raise Error("replicas", "每组副本至少需要一张独立显卡。")
    if raw["codec_policy"] == "elastic" and raw["parallel"] == 2 and (not opts.get("cpu_experts") or len(raw["gpus"]) != 1):
        raise Error("cpu_experts", "双路动态缓存需选一张显卡并指定 CPU 协助预算，或切回默认分配。")
    if opts.get("cpu_experts") and len(raw["gpus"]) > 1 and (len(raw["gpus"]) != 2 or raw["parallel"] != 1):
        raise Error("cpu_experts", "CPU 协助支持单卡或双卡单路 Qwen4。请调整配置或关闭协助。")
    if matmul(raw) in MIXED and not opts.get("prefill_helper"):
        supported = qwen_boost_mode(raw, devices)
        # Old probes omitted SM. Honour an explicit single-card staged preset
        # on that interface, but never infer a Boost recommendation from it.
        legacy = (matmul(raw) == PERFORMANCE and raw["codec_policy"] == "baseline"
                  and helper_sms(raw, devices) == [0])
        if (not supported and not legacy) or (matmul(raw) == "guarded" and supported != "guarded"):
            raise Error("invalid_matmul", "Boost 需单卡或双卡单路，显卡均为 SM 70 及以上。guarded 需至少一张 SM 70 或 SM 80 及以上显卡。")
    if opts.get("wide_cache") and len(raw["gpus"]) != 1:
        raise Error("invalid_wide_cache", "单卡宽窗仅支持一张显卡。请重新选卡或关闭此预设。")
    if opts.get("batch_verify") and len(raw["gpus"]) != 1:
        raise Error("batch_verify", "工作台的联合验证仅支持单卡。请重新选卡或关闭此选项。")
    if opts.get("prefill_helper"):
        count = len(raw["gpus"])
        if raw["codec_policy"] not in ("baseline", "phase"):
            raise Error("manual_codec", "辅助预填支持默认分配与按长度分段。请切回默认后重新预览。")
        if count < 2 or raw["cores"] < count:
            raise Error("helper_devices", "辅助预填需要 2–4 张显卡，每张卡至少分配一个物理核。")
        if opts["split"] and count != 2:
            raise Error("helper_split", "双卡层数只适用于两卡。三、四卡请按顺序指定分界或改为自动分层。")
        if opts.get("cuts") and len(opts["cuts"]) != count-1:
            raise Error("helper_cuts", "每张辅助卡都需要一个分界。请核对显卡顺序或改为自动分层。")
        if needs_phase(raw, devices):
            primary, *aux = helper_sms(raw, devices)
            if raw["codec_policy"] != "phase" or opts["window"] != 4096:
                raise Error("manual_codec", "混合预填或 SM 70 副卡需要 4,096 行窗口和分阶段驻留。")
            if primary < 80 or any(sm != primary and (primary, sm) != (89, 70) for sm in aux):
                raise Error("helper_devices", "请选择相同的 SM 80 及以上显卡。SM 89 主卡可搭配 SM 70 副卡。")
            if matmul(raw) == PERFORMANCE:
                check_volta_cuts(raw, devices, [opts["split"]] if opts["split"] else opts.get("cuts", ()))
    if opts.get("draft_dir"):
        if len(raw["gpus"]) != 2 or not opts["graph"] or not opts["checkpoint_mib"]:
            raise Error("flash_draft", "使用 RT 草稿请选两张卡、打开 Graph 并预留断点。")
        if opts.get("rt_chain"):
            sms = helper_sms(raw, devices)
            mixed = (sms == [89, 70] and raw["codec_policy"] == "phase" and opts["rt_chain"] is True
                     and not opts.get("duet"))
            if sms != [89, 89] and not mixed:
                raise Error("flash_chain", "三行验证需要两张 SM 8.9 显卡。SM 8.9 主卡搭配 SM 7.0 副卡时，"
                            "请选择分阶段驻留、单流固定双步，或切回 RT 单步。")
        directory = local_path(opts["draft_dir"])
        if not directory.is_dir():
            raise Error("invalid_draft_dir", "请选择本机已存在的 Flash RT 草稿目录。")
        opts["draft_dir"] = str(directory)
    integer(raw["port"], "port", 0, 65535)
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
    cuda = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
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
    def response(self, route, body=None, timeout=3):
        if not self.port or self.child.poll() is not None:
            raise Error("offline", "本次启动的服务未运行。")
        conn = http.client.HTTPConnection(LOOPBACK, self.port, timeout=timeout)
        stream = None
        try:
            headers = {"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"}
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
        state.update(self.call("/health"), model=self.model["id"], capabilities=self.model)
        queue = self.call("/v1/requests")
        # The native ledger can include long per-chunk traces. The UI only needs
        # the compact timing and usage record for each of the last 32 requests.
        queue["recent"] = [{k: row[k] for k in RECENT_FIELDS if k in row} for row in queue["recent"]]
        return dict(service=state, **queue)

    def close(self):
        with self.closing:
            if stream := self.stream:
                stream.interrupt()
            stop_process(self.child)


if __name__ == "__main__":
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    if sys.argv[1] == "file":
        selected = filedialog.askopenfilename(parent=root, title="选择本地 GGUF", filetypes=[("GGUF", "*.gguf")])
    else:
        selected = filedialog.askdirectory(parent=root, title="选择本地模型或草稿目录", mustexist=True)
    root.destroy()
    print(json.dumps(selected))
