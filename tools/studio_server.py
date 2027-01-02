"""Serve the independent Studio UI and its versioned control API on IPv4 loopback."""
import argparse
from copy import copy
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import re
import secrets
import subprocess
import sys
import threading
import time
import webbrowser

if __package__:
    from . import device_inventory
    from .studio_plan import changed_layout
    from . import studio_runtime as native, studio_bunny as tuning, studio_presets as library
    from . import doctor, studio_weights, studio_custom_download, studio_recommend, studio_calibration, studio_partition, studio_layout_trial
    from . import studio_benchmark, studio_observatory, studio_report_origin, studio_optimization, studio_update, studio_keys, studio_models
else:
    import device_inventory
    from studio_plan import changed_layout
    import studio_runtime as native
    import studio_bunny as tuning
    import studio_presets as library
    import studio_weights
    import studio_custom_download
    import studio_models
    import studio_recommend
    import studio_calibration
    import studio_partition
    import studio_layout_trial
    import studio_benchmark
    import studio_observatory
    import studio_report_origin
    import studio_optimization
    import studio_update
    import studio_keys
    import doctor


API = "/api/studio/v1"
MAX_REQUEST_BYTES = 2 << 20
WINDOWS_UPDATE = sys.platform == "win32"
PRESETS = {"save_config", "load_config", "delete_config", "import_config"}
CHAT_OPTIONS = {"history", "incarnation", "reasoning_effort", "response_format", "temperature", "top_k", "top_p", "seed"}
SERVICE_ACTIONS = {"stop", "load", "unload", "resume", "drain", "chat"}
TRIAL_ACTIONS = {"trial", "trial_plan", "activate", "rollback"}
ACTIONS = PRESETS | SERVICE_ACTIONS | TRIAL_ACTIONS | {
    "refresh", "models", "pick_weights", "check_weights", "calibrate", "recommend", "plan", "start", "shutdown",
    "cancel", "learning", "layout_trial", "benchmark", "community", "autonomy", "kernels", "check_update", "install_update",
}
EMPTY_BUNNY = dict(revision=0, profile="default", can_rollback=False, trials=[])
NO_MEASUREMENT = dict(source="none", gpus=[], rows=[])
STOPPED = dict(status="stopped", port=None, model=None, active=0, queued=0, config=None, plan=None, incarnation=None)
PLAN_SUMMARY = (*tuning.KV_FIELDS, "model_id", "variant", "matmul", "codec_policy", "parallel", "context_per_lane",
                "prefill_window", "vram_bytes", "stages", "host_weights", "pinned_bytes", "peak_pinned_bytes",
                "peak_host_bytes", "ple_cache_bytes", "ple_mapping_bytes",
                "ssd_backing_bytes", "resident_expert_layers", "expert_cache_slots", "expert_cache_bytes",
                "expert_full_bytes", "expert_work_bytes", "max_expert_h2d_per_step", "projection_cache_bytes", "mapped_expert_bytes",
                "mapped_embedding_bytes", "file_embedding_bytes", "embedding_staging_bytes",
                "cpu_gate_slots", "cpu_gate_workers", "mtp_max", "adaptive_mtp", "lookup_max", "bunny_profile")
RECOMMEND_LIMITS = dict(recommend_gpu=0, ram_mib=257, pinned_mib=1, vram_mib=1, cores=1)
Error = native.Error


def problem(exc):
    if isinstance(exc, Error):
        return native.explain(exc)
    if isinstance(exc, subprocess.TimeoutExpired):
        return Error("timeout", "本机命令超时，请检查服务进度和资源占用。")
    if isinstance(exc, tuning.bunny.BudgetEnd):
        return Error("cancelled" if str(exc) == "cancelled" else "time_budget", str(exc))
    if isinstance(exc, (OSError, RuntimeError, ValueError)):
        return native.explain(Error("operation_failed", str(exc)[:500]))
    return Error("protocol_error", f"本机接口返回异常，请检查版本。({type(exc).__name__})")


class Studio:
    def __init__(self, ae, state, weights="", api_key=None, cases=(), *, desktop=False):
        self.ae, self.root, self.cases = ae, state, cases
        self.desktop = desktop
        self.inference_key = studio_keys.InferenceKey(state, api_key)
        self.lock = threading.Lock()
        self.closing = False
        self.csrf = secrets.token_hex(24)
        self.worker = self.service = self.task = self.observer = self.adviser = None
        self.config = None
        self.invalidate_preview()
        self.features = frozenset()
        self.bunny = EMPTY_BUNNY
        self.store = library.Presets(state)
        self.download = studio_weights.Download(state)
        self.custom_download = studio_custom_download.CustomDownload(state)
        self.models = studio_models.Library(state)
        self.calibration = studio_calibration.Calibration(state, ae)
        self.observatory = studio_observatory.Observatory(state)
        self.optimizer = studio_optimization.Optimization(ae)
        self.update_info = None
        self.updater = None
        self.hints = []
        self.devices, self.device_ids = [], {}
        self.refresh(weights)

    def invalidate_preview(self):
        # Trial and baseline comparisons are only meaningful for the plan they priced.
        self.plan = self.trial_plan = self.codec_baseline = self.command = None

    def bind_inventory(self, host, cards, weights, notes, show_all):
        """Refresh and unmask use the same physical matching, including the default profile."""
        # Only one-to-one matches can inherit a previous budget or a draft handle.
        matches = {}
        for old in self.devices:
            card = device_inventory.locate(old, cards)
            if card:
                matches.setdefault(card["gpu"], []).append(old)
        owners = {gpu: rows[0] for gpu, rows in matches.items() if len(rows) == 1}
        if self.config is None:
            self.config = native.defaults(host, cards, weights)
            self.first_gpu_pending = not cards
        else:
            grants = device_inventory.remap(self.config["gpus"], owners.values(), cards)
            if show_all:
                if len(owners) != len(self.devices) or grants is None:
                    raise Error("gpu_changed", "无法确认原有显卡的物理位置，已保留原筛选。请退出并重新启动工作台。")
                if not cards:
                    raise Error("no_gpu", "取消筛选后仍无可用显卡，请检查 NVIDIA 驱动和引擎版本。")
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            if self.first_gpu_pending and cards:
                self.first_gpu_pending = False
                self.config = native.defaults(host, cards, self.config["weights"])
            elif grants is None:
                messages = []
                self.config = native.unbind_devices(self.config, messages)
                notes.append(dict(code="gpu_changed", level="warning", message="".join(messages)))
            elif grants != self.config["gpus"]:
                self.config = dict(self.config, gpus=grants)
                notes.append(dict(code="gpu_remapped", level="info", message="设备编号已变化，已按原显卡顺序保留预算。"))

        # Keep opaque handles local to Studio. Never export CUDA identifiers.
        handles = {}
        for card in cards:
            old = owners.get(card["gpu"])
            handles[card["gpu"]] = self.device_ids[old["gpu"]] if old else secrets.token_hex(8)
        self.device_ids = handles

    def display_devices(self):
        result = []
        for card in self.devices:
            row = {k: v for k, v in card.items() if k != "uuid"}
            row["identity"] = self.device_ids.get(card["gpu"])
            row["capabilities"] = device_inventory.capabilities(card)
            result.append(row)
        return result

    def refresh(self, weights="", *, show_all=False):
        notes, adapters = [], []
        binaries = studio_report_origin.packaged_fingerprint(self.ae, self.calibration.probe)
        try:
            version, cards, host = native.inventory(self.ae, all_gpus=True) if show_all else native.inventory(self.ae)
            if "+cuda" in version.split():
                if not cards and host.get("cuda") not in (None, "no_cuda_device"):
                    raise Error("cuda_probe", f"CUDA 探测失败，{host['cuda']}")
                adapters = native.windows_adapters()
            if "+server" not in version.split():
                notes.append(dict(code="server_missing", message="此版本缺少 HTTP 服务。请用带 +server 的 ae 重开工作台。", level="error"))
            if not cards:
                message = ("未发现 CUDA 设备。核对启动环境的 CUDA_VISIBLE_DEVICES，再重新探测。"
                           if "+cuda" in version.split() else
                           "此版本未编译 CUDA。请换用带 +cuda 的 ae，或用 -DAE_CUDA=ON 重新构建。")
                notes.append(dict(code="no_gpu", message=message, level="warning"))
        except Exception as exc:
            if show_all:
                raise
            err = problem(exc)
            if self.devices:
                # A failed query is not a topology change. Keep physical grants for the retry.
                message = f"显卡探测失败，保留上次的设备和预算。请重新探测。{err}"
                with self.lock:
                    self.invalidate_preview()
                    self.caps = dict(self.caps, inventory_error=message)
                raise Error("inventory_stale", message) from exc
            version, cards, host = "", [], {}
            notes.append(dict(code=err.code, message=str(err), level="error"))
        try:
            self.presets = self.store.catalog(warnings=notes)
        except (OSError, ValueError, KeyError, TypeError):
            self.presets = []
            notes.append(dict(code="invalid_library", message="无法读取本机配置库，请核对 --state 目录。", level="error"))
        origin = studio_report_origin.identify(
            version, binaries, studio_report_origin.packaged_fingerprint(self.ae, self.calibration.probe) if binaries else None)
        server = "+server" in version.split()
        caps = dict(engine=version, server=server, bunny=False, model_id=None, pick_weights=native.PICKER,
                    adapters=adapters, desktop=self.desktop,
                    recommend=server and bool(cards),
                    calibrate=server and bool(cards) and self.calibration.available,
                    kv_formats=["f32"], trial_min_context=None,
                    bonsai_draft=False, has_nextn=None, draft_lookup_max=None, flash_options=False,
                    prefill_helper=False, prefill_cuts=False, flash_rt_context_max=0, flash_rt_max_proposals=1,
                    flash_rt_fixed_pair=False,
                    goals=native.GOALS, profiles=tuning.PROFILES, trial_goals=tuning.GOALS,
                    single_profiles=tuning.SINGLE, dual_profiles=tuning.DUAL, codec_policies=["baseline"])
        with self.lock:
            self.bind_inventory(host, cards, weights, notes, show_all)
            self.caps, self.devices, self.host, self.notes = caps, cards, host, notes
            self.observatory.bind(origin)
            self.set_hardware(self.config)
            self.invalidate_preview()
            self.features = native.engine_features(host.get("features", ()))
            self.bunny = EMPTY_BUNNY

    def measurements(self, config):
        return self.calibration.read(self.host, self.devices, config) or NO_MEASUREMENT

    def set_hardware(self, config, profile=None):
        self.hardware = profile or self.measurements(config)
        self.observatory.refresh(config, self.devices, self.hardware)

    def check_report_origin(self, origin):
        if origin is None:
            raise Error("report_origin", self.observatory.origin_reason)
        if studio_report_origin.packaged_fingerprint(self.ae, self.calibration.probe) != origin.binaries:
            with self.lock:
                self.observatory.invalidate()
            raise Error("report_origin", studio_report_origin.CHANGED)

    def requires_restart(self, svc):
        if svc.restart_required or svc.config != self.config:
            return True
        return bool(self.plan and (svc.studio_scope != (self.bunny["scope"], self.bunny["revision"])
                                   or changed_layout(svc.approved_plan, self.plan)))

    def load(self, svc):
        if self.requires_restart(svc):
            raise Error("restart_required", "部署配置或方案已改变，请先停止服务，再按新预览启动。")
        workspace = tuning.Workspace(self.root, self.ae, svc.config, self.devices)
        if svc.studio_scope != (workspace.scope, workspace.active()["revision"]):
            svc.restart_required = True
            raise Error("restart_required", "设备、权重、引擎或 Bunny 策略已变化，请停止服务并重新预览。")
        try:
            result = svc.control("load")
        except Error as exc:
            if exc.code != "missing_plan":
                raise
        else:
            if not changed_layout(svc.approved_plan, svc.plan):
                return result
        self.release_service(svc, invalidate=True)
        raise Error("layout_mismatch", "重新加载时未能确认原有精度和资源分配，已停止服务。请重新预览。")

    def stop(self, svc, *, idle_only=False):
        if idle_only and svc.child.poll() is None:
            try:
                svc.unload_if_idle()
            except Error as exc:
                if exc.code in ("model_busy", "transition_in_progress"):
                    raise Error("model_busy", "当前服务仍有请求或正在切换，请等空闲后再应用。") from exc
                raise
            self.save_observations(svc)
        elif svc.child.poll() is None:
            self.emit("正在排空并卸载模型")
            try:
                svc.control("unload")
            except (Error, OSError, subprocess.TimeoutExpired) as exc:
                if svc.child.poll() is None:
                    # A slow control plane can still be serving requests. Only an
                    # explicit refusal confirms that the listener is gone.
                    try:
                        health = svc.call("/health")
                    except ConnectionRefusedError:
                        self.emit("控制连接已中断，正在关闭本次启动的进程")
                    except OSError:
                        raise exc from None
                    else:
                        if health.get("status") != "unloaded":
                            raise exc
            else:
                self.save_observations(svc)
        self.release_service(svc)
        return dict(status="stopped")

    def release_service(self, svc, *, invalidate=False):
        svc.close()
        with self.lock:
            if self.service is svc:
                # A clean stop preserves the last prefill measurements for replanning.
                self.service = None
                if invalidate:
                    self.adviser = None
                    self.invalidate_preview()

    def save_observations(self, svc):
        # Bind counters to the deployment that produced them, even when a
        # different preset has since been previewed in another browser tab.
        capture = getattr(svc, "capture", None)
        if not isinstance(capture, tuning.Capture) or svc.child.poll() is not None:
            return
        try:
            demand = capture.flush(svc)
        except (Error, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.hints.append(dict(level="warning", code="observations", message=f"本次用量摘要未写入。{exc}"))
            return
        with self.lock:
            if (demand and self.bunny.get("scope") == capture.workspace.scope and
                    self.bunny["profile"] == capture.profile):
                self.bunny = dict(self.bunny, demand=demand)
                self.trial_plan = None

    def snapshot(self):
        with self.lock:
            svc, adviser = self.service, self.adviser
            task = {**self.task, "events": list(self.task["events"])} if self.task else None
            caps = dict(self.caps, api_key=self.inference_key.mode, observatory=True,
                        benchmark=self.observatory.origin is not None and studio_benchmark.eligible(self.config, self.plan),
                        observatory_reason=self.observatory.origin_reason,
                        hardware_report_reason=self.observatory.hardware_reason,
                        update=WINDOWS_UPDATE, update_running=self.update_running(), current_version=studio_update.ENGINE)
            state = dict(version=1, csrf=self.csrf, capabilities=caps, host=self.host, hardware=self.hardware,
                         community=self.observatory.status, optimization=self.optimizer.state(self),
                         download=dict(self.download.snapshot(), custom=self.custom_download.snapshot()), update=self.update_info,
                         devices=self.display_devices(), config=self.config, plan=self.plan, trial_plan=self.trial_plan,
                         codec_baseline=self.codec_baseline, command=self.command if self.plan else None,
                         service=STOPPED, requests=[], recent=[], at_ms=None, token_sequence=None,
                         presets=self.presets, bunny=self.bunny, task=task, diagnostics=self.notes + self.hints)
        state["models"] = self.models.snapshot(state["download"])
        if svc:
            try:
                state.update(svc.snapshot())
                buckets = state.pop("observations", None)
                if isinstance(capture := getattr(svc, "capture", None), tuning.Capture):
                    state["bunny"] = capture.live(state["bunny"], buckets)
                state["service"]["restart_required"] = self.requires_restart(svc)
            except Exception as exc:
                err = problem(exc)
                state["service"] = dict(STOPPED, status="error", port=svc.port, config=svc.config,
                                        incarnation=svc.incarnation)
                state["diagnostics"].append(dict(code=err.code, message=str(err), level="error"))
        if task and task["status"] == "error":
            state["diagnostics"].append(dict(code=task["code"], message=task["message"], level="error"))
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            hint = "可在显卡模块取消本次筛选。" if self.desktop else "请在启动终端清除此变量后重新打开工作台。"
            state["diagnostics"].append(dict(code="gpu_filter", level="warning",
                message=f"启动环境设置了 CUDA_VISIBLE_DEVICES，当前可见 {len(state['devices'])} 张显卡。{hint}"))
        state["observations"] = self.observatory.reports
        state["prefill_advice"] = adviser.read(state) if adviser else None
        return state

    @staticmethod
    def download_running(download):
        with download.lock:
            return bool(download.worker and download.worker.is_alive())

    def manage_download(self, data):
        kind, mode = data.get("kind", "fixed"), data.get("mode")
        if kind not in ("fixed", "custom"):
            raise ValueError("未知下载类型。")
        custom = kind == "custom"
        job = self.custom_download if custom else self.download
        other = self.download if custom else self.custom_download
        # Metadata lookups and directory inspections cannot start downloads.
        # Never hold the app lock over an external network request.
        if mode in ("inspect", "lookup", "search"):
            info = job.control(data)
            if not custom and mode == "inspect":
                if info.get("model_id") == native.FLASH:
                    info["readiness"] = studio_recommend.flash_readiness(self.host, self.devices)
                else:
                    info["qwen4"] = studio_recommend.qwen4_readiness(self.host, self.devices, variant=info["variant"])
            return info
        with self.lock:
            if self.closing:
                raise Error("closing", "Studio 正在退出。")
            if mode in ("start", "resume", "verify", "verify_selection") and self.download_running(other):
                raise Error("busy", "已有另一项模型下载，请先暂停。")
            return job.control(data)

    def manage_key(self, data):
        # A copied value must never pass through tasks, diagnostics or the state poll.
        with self.lock:
            if self.closing or (data.get("action") != "copy" and self.task and self.task["status"] == "running"):
                raise Error("busy", "请等待当前操作结束后再管理密钥。")
            return self.inference_key.control(data.get("action"), self.service)

    def submit(self, data):
        action = data.get("action")
        if not isinstance(action, str) or action not in ACTIONS:
            raise Error("unknown_action", "未知的管理操作。")
        if action == "cancel":
            return self.cancel(data.get("id"))
        with self.lock:
            if self.closing:
                raise Error("closing", "Studio 正在退出。")
            if self.task and self.task["status"] == "running":
                raise Error("busy", "当前任务仍在执行，请等它结束或先取消。")
            task_id = secrets.token_hex(12)
            if action == "shutdown":
                if self.service:
                    raise Error("busy", "请先停止本次启动的服务，再关闭 Studio。")
                if self.download_running(self.download) or self.download_running(self.custom_download):
                    raise Error("busy", "请先暂停下载，再关闭 Studio。")
                self.closing = True
                return task_id
            self.begin(task_id, action, data)
            return task_id

    def begin(self, task_id, action, data, request=None):
        # Caller owns the task lock. A maintenance grant never comes from the request body.
        self.task = dict(id=task_id, action=action, status="running", message="正在执行", result=None, events=[])
        if action == "trial" and data.get("quick") is True:
            self.task["quick"] = True
        self.observer = tuning.Observer(self.emit)
        self.worker = threading.Thread(target=self.execute, args=(action, data, request), daemon=True)
        self.worker.start()

    def maintenance(self):
        with self.lock:
            if self.closing or (self.task and self.task["status"] == "running"):
                return
            if request := self.optimizer.take(self):
                self.begin(secrets.token_hex(12), "trial", dict(config=self.config, quick=True), request)

    def cancel(self, target):
        with self.lock:
            task = self.task
            if (task and task["id"] == target and task["status"] == "running"
                    and task["action"] in ("calibrate", "trial", "layout_trial", "benchmark", "kernels")):
                self.observer.cancel()
                task["message"] = "正在结束本次校准"
                return target
            svc = self.service
        if not svc:
            raise Error("not_running", "没有可取消的本机任务。")
        svc.cancel(target)
        return task["id"] if task else target

    def emit(self, message, **details):
        with self.lock:
            self.task["message"] = message
            self.task["events"].append(dict(at_ms=round(time.time()*1000), message=message, **details))

    def update(self, result):
        with self.lock:
            self.task["result"] = result

    def supports_performance(self, recipe):
        switch = "boost" if recipe == native.FLASH_IQ else recipe
        return recipe in native.BOOST_MODES and "+cublas" in self.caps["engine"].split() and switch in self.features

    def supports_replicas(self, count=2):
        return ("+cublas" in self.caps["engine"].split() and "--replica" in self.features
                and (count == 2 or "replica-groups" in self.features))

    def kv_formats(self, model_id):
        if (model_id in (None, native.QWEN, native.FLASH)
                and "kv-adaptive" in self.features):
            return ["f32", "adaptive"]
        return ["f32"]

    def trial_options(self, model_id, base, modes, rt_pair):
        """Quote tuning against the approved layout, before adding manual-only modes."""
        iq3 = model_id == native.QWEN and base.get("variant") == "iq3_xxs"
        family = not iq3 and model_id in (native.QWEN, native.BONSAI27, "ternary-bonsai-2-2b", native.FLASH)
        owner = native.bunny_owner_options(self.config) if family else None
        supports_ahead = "bunny-flash-ahead" in self.features
        if self.config["inference"].get("ahead") and not supports_ahead:
            owner = None
        initial_layout = native.qwen_initial_layout(self.config)
        if initial_layout and "qwen-stream-boost" not in self.features:
            owner = None
        if (not initial_layout and self.config["inference"].get("wide_cache")
                and not (self.plan or {}).get("projection_cache_bytes")):
            # Native "cache=auto" is admitted only when a panel actually fits.
            owner = None
        count = len(self.config["gpus"]) if family else 0
        streamed_flash = (model_id == native.FLASH and base.get("max_expert_h2d_per_step", 0) > 0
                          and self.config["parallel"] == 1 and not self.config["inference"])
        recipe = native.matmul(self.config)
        adaptive = self.config.get("kv_format") == "adaptive"
        capable = (family and "bunny-service-v2" in self.features and count <= 2
                   and (not adaptive or "adaptive" in self.kv_formats(model_id))
                   and (recipe == "strict" or recipe == (self.plan or {}).get("boost_matmul")))
        if recipe == native.FLASH_IQ or self.config["inference"].get("ahead"):
            capable = capable and (rt_pair == "auto" or (rt_pair == "phase" and not self.config["inference"].get("ahead")))
        layout = owner is not None and native.bunny_layout(self.config)
        handoff = None
        if capable and self.plan and not layout:
            handoff = native.bunny_handoff(self.config, supports_ahead=supports_ahead, plan=self.plan)
            if (handoff is None and recipe == "strict" and
                    (model_id == native.QWEN or (count == 1 and model_id in (native.BONSAI27, "ternary-bonsai-2-2b")))):
                handoff = dict(inference={}, codec_policy="baseline", goal="balanced")
        v2 = bool(capable and layout
                  and (model_id != native.FLASH or owner or streamed_flash)
                  and (model_id in (native.QWEN, native.FLASH) or count == 1))
        legacy = (model_id == tuning.MODEL and not iq3 and not adaptive and not self.config["inference"]
                  and self.config["codec_policy"] == "baseline" and count <= 2)
        # An existing state owns its protocol, including after a rollback.
        if self.bunny.get("revision"):
            active_v2 = self.bunny["profile"].partition(":")[0] == "v2"
            v2, legacy = v2 and active_v2, legacy and not active_v2
        bunny = v2 or legacy
        profiles = tuning.SINGLE
        if bunny and "codec-residency" in self.features and len(self.config["gpus"]) == 1:
            profiles += tuple("codec-" + mode for mode in modes[1:]
                              if "codec-" + mode in tuning.bunny.service.CODECS)
        quick = v2 or (model_id == native.QWEN and handoff and count <= 2 and self.config["parallel"] == 1)
        return dict(bunny=bunny, bunny_v2=v2, bunny_named=legacy, single_profiles=profiles,
                    bunny_handoff=handoff, quick=studio_recommend.quick_cost() if quick else None,
                    trial_min_context=None if self.cases else 4096 + 2*self.config["max_tokens"],
                    quick_min_context=None if self.cases else tuning.QUICK_INPUT + 2*self.config["max_tokens"])

    def select_model(self, model_id):
        base = self.codec_baseline or self.plan or {}
        iq3 = model_id == native.QWEN and base.get("variant") == "iq3_xxs"
        stream_boost = "qwen-stream-boost" in self.features
        modes = tuning.codec_policies(base, self.devices) if model_id and not iq3 else ["baseline"]
        if iq3 and "qwen-iq-pull" in self.features and base.get("expert_cache_slots"):
            modes.append("mapped")
        if not stream_boost and base.get("matmul") in native.MIXED:
            modes = ["baseline"]
        if model_id == native.QWEN and not iq3 and native.needs_phase(self.config, self.devices):
            modes = ["phase"]
        rt_pair = native.flash_rt_pair(self.config, self.devices) if model_id == native.FLASH else None
        trials = self.trial_options(model_id, base, modes, rt_pair)
        count = len(self.config["gpus"])
        draft = model_id == native.BONSAI27 and self.config["parallel"] == 1 and not base.get("batch_decode")
        lookup = 31 if draft else None
        qwen = model_id == native.QWEN and base.get("model_id") == native.QWEN
        q6 = qwen and not iq3
        cpu = q6 and "cpu_gate_slots" in base and "cpu_gate_workers" in base
        # Manual policy only. Leave the available Bunny recipes untouched.
        pair = (cpu and count == 1 and base.get("parallel") == 2 and not base.get("kv_pool_tokens")
                and base.get("matmul") == "strict" and base.get("expert_cache_slots", 0) >= 256
                and "elastic_slots" in base and base.get("sgemm") and "--batch-decode" in self.features)
        if pair:
            modes = [*modes, "elastic"]
        recipe = base.get("boost_matmul", native.PERFORMANCE) if qwen else None
        if iq3 and "boost_matmul" not in base:
            recipe = native.qwen_boost_mode(self.config, self.devices)
        # Flash support belongs to the selected layout, not its default-layout comparison.
        if recipe not in native.MIXED:
            recipe = None
        if model_id == native.FLASH and self.plan and self.plan.get("boost_matmul") == native.FLASH_IQ:
            recipe = native.FLASH_IQ
        if qwen:
            lookup = base.get("qwen_lookup_limit", 15 if "lookup15" in self.features else 8)
        self.caps = dict(self.caps, model_id=model_id, **trials,
                         variant=base.get("variant") if qwen else None,
                         kv_formats=self.kv_formats(model_id),
                         qwen_stream_boost=stream_boost,
                         layout_trial=bool(q6 and "--stage-cut" in self.features
                                           and studio_partition.eligible(self.config, self.plan)),
                         draft_lookup_max=lookup, flash_options=model_id == native.FLASH,
                         performance_mode=recipe if self.supports_performance(recipe) else None,
                         cpu_gate_option=pair or (cpu and "mapped" in modes and count <= 2),
                         batch_verify_option=q6 and "--batch-verify" in self.features,
                         replica_option=q6 and self.supports_replicas(),
                         triple_replica_option=q6 and self.supports_replicas(3),
                         flash_rt_sampling=model_id == native.FLASH and bool(base.get("flash_rt_sampling")),
                         flash_rt_fixed_pair=rt_pair == "phase" and (
                             "features" in self.host or "flash-rt-phase" in self.features),
                         flash_rt_max_proposals=((self.plan or base).get("flash_rt_max_proposals", 1)
                                                 if model_id == native.FLASH else 1),
                         flash_turn_option=model_id == native.FLASH and "flash_turn_cache" in base,
                         flash_duet_option=model_id == native.FLASH and "--flash-duet" in self.features,
                         flash_ahead_option=(model_id == native.FLASH and "phase" in modes
                                             and "--flash-ahead" in self.features),
                         flash_rt_context_max=base.get("flash_rt_context_max", 16384) if model_id == native.FLASH else 0,
                         prefill_helper=q6 and "--prefill-helper" in self.features,
                         prefill_cuts=q6 and "--prefill-cut" in self.features,
                         bonsai_draft=draft, has_nextn=base.get("has_nextn") if model_id == native.BONSAI27 else None,
                         codec_policies=modes)

    def boost_key(self, config, scope=None):
        # The existing scope already ties the budget and PCI order to the exact engine and weights.
        try:
            if not scope:
                scope = tuning.Workspace(self.root, self.ae, config, self.devices).scope
            draft = config["inference"].get("draft_dir")
            rt = tuning.stamp(Path(draft)) if draft else None
        except OSError:
            return None
        cards = {d["gpu"]: (d.get("sm"), d.get("vram_bytes")) for d in self.devices}
        return tuning.bunny.digest([scope, rt, platform.node(), self.host.get("physical_cores"),
                                    self.host.get("ram_bytes"), [cards[g["gpu"]] for g in config["gpus"]]])

    def preset(self, action, data, weights=None):
        name = data.get("name")
        if action in ("save_config", "delete_config"):
            if action == "save_config":
                cfg = data.get("config")
                if not self.plan or native.normalize(cfg) != self.config:
                    raise Error("preview_required", "请先按当前设置预览预算。")
                local = None
                if (data.get("remember_boost") is True and native.matmul(self.config) in native.BOOST_MODES
                        and self.plan.get("matmul") == native.matmul(self.config)):
                    local = self.boost_key(self.config, self.bunny.get("scope"))
                name = self.store.save(name, self.config, self.caps["model_id"], self.devices, boost_key=local)
            else:
                self.store.delete(name)
            self.presets = self.store.catalog()
            return dict(name=name)
        offer = None
        if action == "load_config":
            cfg, notes, offer = self.store.prepare(name, self.devices, None if weights else self.boost_key)
        else:
            cfg, notes = library.migrate(data.get("preset"))
        if weights:
            target = native.local_path(str(weights))
            # Windows may return a short (8.3) path for the same model.
            if action == "load_config" and (not cfg["weights"] or target != native.local_path(cfg["weights"])):
                native.reset_kv(cfg, notes)
                if cfg["inference"] or cfg["codec_policy"] != "baseline":
                    cfg.update(inference={}, codec_policy="baseline")
                    notes.append("已更换权重，保留设备和资源预算。请重新选择模型推理参数、RT 草稿和驻留策略。")
            cfg["weights"] = str(target)
        if self.host and cfg["cores"] > self.host["physical_cores"]:
            notes.append(f"本机有 {self.host['physical_cores']} 个物理核，请调整原先的 {cfg['cores']} 核上限。")
        notes.append("已填入部署页，请重新预览。正在运行的服务保持原配置。")
        with self.lock:
            self.first_gpu_pending = False
            self.config = cfg
            self.set_hardware(cfg)
            self.select_model(None)
            self.invalidate_preview()
            self.bunny = EMPTY_BUNNY
            self.hints = [dict(code="preset", message=msg, level="warning") for msg in notes]
        return dict(config=cfg, notes=notes, saved_boost=offer)

    def execute(self, action, data, request=None):
        try:
            result = self.optimizer.run(self, request, data) if request else self.perform(action, data)
            if action == "trial" and result.get("aborted"):
                self.update(result)
                reason = result["aborted"]
                if reason == "cancelled":
                    raise Error("cancelled", "已取消本次试验，保留原方案。")
                raise Error("trial_aborted", f"试验中止，保留原方案。{reason}")
            msg = "等待服务连续空闲 90 秒" if request and result.get("deferred") else "操作完成"
            outcome = dict(status="done", message=msg, result=result)
        except (Exception, SystemExit) as exc:
            err = problem(exc)
            outcome = dict(status="error", code=err.code, message=str(err))
        with self.lock:
            self.task.update(outcome)
            if action == "chat" and self.task["result"] and self.task["result"].get("thinking"):
                self.task["result"] = dict(self.task["result"], thinking=False)

    def update_running(self):
        return self.updater is not None and self.updater.poll() is None

    def manage_update(self, action, data):
        if not WINDOWS_UPDATE:
            raise Error("update_unavailable", "一键更新仅支持 Windows。")
        if self.update_running():
            raise Error("update_running", "更新窗口已打开，请在该窗口查看进度。")
        fields = {"action"} if action == "check_update" else {"action", "version"}
        if data.keys() - fields:
            raise Error("update_options", "更新仅支持官方发布版本。")
        if action == "check_update":
            with self.lock:
                self.update_info = None
            self.emit("正在检查 GitHub 官方发布版本")
            release = studio_update.check()
            info = {key: release[key] for key in ("current", "latest", "available", "size_bytes", "installed", "message")}
            with self.lock:
                self.update_info = info
            return info

        # Only launch the release shown in this session. The updater verifies it again.
        info = self.update_info
        if not info or not info["available"] or data.get("version") != info["latest"]:
            raise Error("update_required", "请先检查更新，确认有可用的新版本。")
        command = [sys.executable, "-B", "-E", "-S", "-X", "utf8", studio_update.__file__,
                   "--install", info["latest"], "--pause"]
        try:
            updater = subprocess.Popen(command, cwd=native.ROOT, env=native.environment(),
                                       creationflags=subprocess.CREATE_NEW_CONSOLE)
        except OSError:
            raise Error("update_launch", "无法打开更新窗口，请在安装目录双击 Update.cmd。") from None
        with self.lock:
            self.updater = updater
            self.update_info = None
        return dict(launched=True, version=info["latest"])

    def service_action(self, action, data, svc):
        if not svc:
            raise Error("offline", "请先启动本机服务。")
        if action != "chat" and "incarnation" in data and data["incarnation"] != svc.incarnation:
            raise Error("stale_service", "模型已重新装载或服务已变化。请确认当前实例后再操作。")
        if action == "chat":
            if data.keys() - {"action", "text", "max_tokens"} - CHAT_OPTIONS:
                raise Error("invalid_chat", "问答中含不支持的参数。")
            options = {key: data[key] for key in data.keys() & CHAT_OPTIONS}
            return svc.chat(data.get("text"), data.get("max_tokens", svc.config["max_tokens"]),
                            self.update, **options)
        if action == "stop":
            return self.stop(svc, idle_only=data.get("idle_only", False))
        if action == "load":
            return self.load(svc)
        result = svc.control(action)
        if action == "unload":
            self.save_observations(svc)
        return result

    def perform(self, action, data):
        if action in PRESETS:
            return self.preset(action, data)
        if action in ("check_update", "install_update"):
            return self.manage_update(action, data)
        if action == "pick_weights":
            self.emit("请在本机选择权重文件或分片目录")
            return dict(weights=native.pick_weights(data.get("kind"), self.observer))
        if action == "check_weights":
            return doctor.weights_check(native.local_path(data.get("weights")))
        if action == "models":
            return self.models.control(data)
        if action == "refresh":
            if data.get("show_all") is True:
                if not self.desktop or self.service or "CUDA_VISIBLE_DEVICES" not in os.environ:
                    raise Error("visibility_busy", "仅可在已停止服务的桌面版中取消本次显卡筛选。")
                self.refresh(show_all=True)
            else:
                self.refresh()
            return dict(devices=len(self.devices))
        if action == "community":
            self.observatory.catalog.update(data.get("enabled"))
            with self.lock:
                self.observatory.refresh(self.config, self.devices, self.hardware)
                return self.observatory.status
        svc = self.service
        if self.caps.get("inventory_error") and (action not in SERVICE_ACTIONS or action == "load"):
            raise Error("inventory_stale", self.caps["inventory_error"])
        if action in SERVICE_ACTIONS:
            return self.service_action(action, data, svc)
        if not self.caps["server"]:
            raise Error("server_missing", "请指定启用 HTTP 服务的 ae 程序。")
        if action == "recommend":
            return self.recommend(data.get("config"))
        if action == "autonomy":
            with self.lock:
                if data.get("mode") != "runtime" and data.get("config") != self.config:
                    raise Error("preview_required", "设置已变更，请按当前预算重新预览。")
                return self.optimizer.arm(self, data.get("mode"))
        if action == "kernels" and svc:
            raise Error("stop_required", "请先停止服务，再标定本机算子。")
        if action == "start" and svc and svc.child.poll() is None:
            raise Error("already_started", "本机服务已启动。请先停止，或直接加载已卸载的模型。")
        if svc and (action in TRIAL_ACTIONS or action in ("calibrate", "benchmark", "layout_trial")):
            if svc.child.poll() is None and svc.call("/health")["status"] != "unloaded":
                raise Error("model_loaded", "请先卸载模型或停止服务，再进行校准和切换。")
        if action == "calibrate":
            cfg = native.configuration(data.get("config"), self.host, self.devices, require_weights=False)
            self.emit("正在测量显存、计算与主存传输速度")
            profile = self.calibration.measure(self.host, self.devices, cfg, self.observer)
            with self.lock:
                self.set_hardware(cfg, profile)
                self.trial_plan = None
            return profile
        if action == "learning":
            if svc:
                raise Error("stop_required", "请先停止服务再更改记录设置。")
            if type(data.get("enabled")) is not bool or data.get("scope") != self.bunny.get("scope"):
                raise Error("stale_scope", "配置已变更，请重新预览。")
            workspace = tuning.Workspace(self.root, self.ae, self.config, self.devices, self.cases)
            if workspace.scope != data["scope"]:
                raise Error("stale_scope", "程序或权重已变化，请重新预览。")
            workspace.learning(data["enabled"])
            self.bunny = workspace.read()
            self.trial_plan = None
            return self.bunny["demand"]
        if action == "plan":
            # A failed validation must not leave the previous preview startable.
            with self.lock:
                self.invalidate_preview()
        cfg = self.config if action in ("activate", "rollback") else data.get("config")
        cfg = native.configuration(cfg, self.host, self.devices)
        if action in ("start", "benchmark", "kernels", "layout_trial", "trial_plan", "trial") and cfg != self.config:
            # An older tab cannot replace the deployment preview just by trying to use it.
            if action == "start":
                self.adviser = None
            raise Error("preview_required", "部署设置已变化，请按当前权重、显卡和预算重新预览。")
        if action == "benchmark":
            origin = self.observatory.origin
            self.check_report_origin(origin)
            if not studio_benchmark.eligible(cfg, self.plan):
                raise Error("preview_required", "请先预览标准跑分的 Qwen4 均衡单路方案。")
            profile = self.measurements(cfg)
            if not profile["rows"] or profile["cores"] != cfg["cores"] or not origin.matches(profile):
                self.emit("正在标定本次跑分使用的显卡")
                profile = self.calibration.measure(self.host, self.devices, cfg, self.observer)
            with self.lock:
                self.set_hardware(cfg, profile)
            self.check_report_origin(origin)
            if not origin.matches(profile):
                raise Error("report_origin", studio_report_origin.RECALIBRATE)
            result = studio_benchmark.run(self, cfg, changed_layout)
            report = studio_observatory.project(self.devices, profile, result, origin=origin)
            self.observer.check()
            self.check_report_origin(origin)
            if report is None:
                raise Error("report_origin", studio_report_origin.RECALIBRATE)
            self.observatory.save(report)
            return report
        if action == "layout_trial":
            if not self.caps.get("layout_trial") or not studio_partition.eligible(cfg, self.plan):
                raise Error("preview_required", "请先预览三卡或四卡的 Qwen4 均衡方案。")
            hardware = self.measurements(cfg)
            if not hardware["rows"]:
                raise Error("calibration_required", "请先标定本次选用的显卡。")
            return studio_layout_trial.compare(self, cfg, hardware["rows"], changed_layout)
        workspace = tuning.Workspace(self.root, self.ae, cfg, self.devices, self.cases)
        current = workspace.read()
        if action == "kernels":
            if workspace.scope != self.bunny.get("scope") or not self.optimizer.state(self)["kernels"]:
                raise Error("preview_required", "请先预览单卡 Qwen4 方案，并确认引擎包含算子标定工具。")
            result = self.optimizer.tune(workspace, data.get("mode"), self.observer, self.emit)
            # A measured HC layout can change projection bytes, even on clear.
            self.deploy("plan", cfg, workspace, current)
            return result
        self.optimizer.bind(workspace)
        with self.lock:
            self.hints = []
            if cfg != self.config or current["scope"] != self.bunny.get("scope"):
                if self.bunny.get("trial") and not current.get("trial"):
                    manual = cfg["inference"] or cfg["codec_policy"] != "baseline"
                    message = ("手选参数暂时停用 Bunny。原审批已保留，恢复默认选项后请重新预览。" if manual
                               else "模型、设备、预算或历史精度已变化。原策略已保留，本次按部署目标重新规划。")
                    self.hints.append(dict(code="scope_changed", level="warning", message=message))
                if cfg["weights"] != self.config["weights"] or action != "plan":
                    self.select_model(None)
                self.invalidate_preview()
            elif current["revision"] != self.bunny["revision"]:
                self.invalidate_preview()
            self.config, self.bunny = cfg, current
            self.set_hardware(cfg)
        if action in TRIAL_ACTIONS:
            return self.run_trial_action(action, data, workspace, current)
        return self.deploy(action, cfg, workspace, current)

    def run_trial_action(self, action, data, workspace, current):
        cfg = self.config
        if (self.plan or {}).get("variant") == "iq3_xxs":
            raise Error("unsupported_model", "IQ3_XXS 使用内置部署规划。单卡可在本机算子中标定超连接。")
        if len(cfg["gpus"]) > 2:
            raise Error("unsupported_devices", "三、四卡可在部署页标定并比较分层。模型实测调优支持单卡和双卡。")
        rollback = action == "rollback"
        if rollback and not current["can_rollback"]:
            raise Error("no_previous", "当前部署没有可撤回的策略。请核对权重、设备与历史精度。")
        if not rollback and not self.plan:
            raise Error("preview_required", "请先按当前配置预览部署预算，再使用 Bunny。")
        if not native.bunny_layout(cfg):
            raise Error("manual_codec", "Flash Boost 与提前验证需分阶段驻留，其余方案请切回基线后重新预览。")
        # A rejected preview of the new profile must not block restoring the previous one.
        composable = (current["profile"].partition(":")[0] == "v2" if rollback
                      else self.caps.get("bunny_v2", False))
        if cfg.get("kv_format") == "adaptive" and not composable:
            raise Error("bunny_kv", "当前配置无法使用 Bunny v2 自适应 KV。请核对引擎版本与手动推理设置。")
        if cfg["inference"] and not composable:
            raise Error("manual_inference", "手选推理参数已保留。请先恢复引擎选择并预览，再使用 Bunny。")
        if not rollback and not self.caps["bunny"]:
            raise Error("unsupported_model", "请先预览部署预算，核对模型、卡数与调优选项。")
        self.emit("正在核对设备、权重、策略和资源预算")
        if action == "trial_plan":
            self.trial_plan = None
        v2 = composable and (rollback or data.get("candidate", "auto") == "auto")
        if action == "activate":
            trial = next((t for t in current["trials"] if t["trial"] == data.get("trial")), None)
            if trial:
                v2 = trial["baseline"]["profile"].partition(":")[0] == "v2"
        if not rollback and not v2 and not self.caps.get("bunny_named", False):
            raise Error("invalid_candidate", "当前预算只接受原生组合校准。")
        opts = {}
        if v2 and action in ("trial_plan", "trial"):
            if self.hardware["rows"]:
                opts["calibration"] = self.hardware["rows"]
            if knowledge := self.observatory.catalog.prior():
                opts["knowledge"] = knowledge
            if table := self.optimizer.table(workspace):
                opts["operators"] = table
        result = workspace.execute(action, data, self.observer, current["trials"], v2=v2, **opts)
        updated = workspace.read() if action != "trial_plan" else current
        with self.lock:
            self.bunny = updated
            if action == "trial_plan":
                self.trial_plan = result
            if action in ("activate", "rollback"):
                self.invalidate_preview()
                if self.service:
                    self.service.restart_required = True
        return result

    def offers(self, config):
        report = doctor.weights_check(Path(config["weights"]), require_recommendable=True)
        if report["status"] != "ok":
            raise Error("invalid_weights", report["message"])
        model_id = report.get("model_id")
        if model_id not in (native.QWEN, native.FLASH):
            raise Error("unsupported_model", "自动推荐仅支持已识别的 Qwen4 与 Flash Next Q8G 权重。其它模型请使用手动预览。")
        devices, features = native.probe_selected(self.ae, config, self.devices, self.features)
        probed = devices, native.engine_features(features)
        svc = self.service
        if svc and svc.incarnation and isinstance(svc.plan, dict):
            probed = studio_recommend.after_unload(probed[0], svc.plan), probed[1]
        if model_id == native.FLASH:
            # Qwen placement estimates and operator calibration cannot price Flash.
            hardware = NO_MEASUREMENT
            offers = studio_recommend.recommend_flash(self.host, probed[0], config)
        else:
            hardware = self.measurements(config)
            offers = studio_recommend.recommend(self.host, probed[0], config, calibration=hardware["rows"],
                                               variant=report.get("variant", "q6_k_xl"))
        return probed, offers, hardware

    def preview_offer(self, offer, probed):
        if offer["config"] is None:
            raise Error("unavailable", offer["reason"])
        cfg = native.configuration(offer["config"], self.host, probed[0])
        workspace = tuning.Workspace(self.root, self.ae, cfg, self.devices, self.cases)
        # Run the normal preview including Bunny approvals and any codec control.
        # Only progress events are shared with an active API task.
        preview = copy(self)
        preview.task = self.task or dict(events=[])
        preview.config, preview.bunny = cfg, workspace.read()
        preview.caps, preview.hints = dict(self.caps, model_id=None), []
        preview.invalidate_preview()
        preview.deploy("plan", cfg, workspace, preview.bunny, probed=probed)
        expected = offer.get("model_id", native.QWEN)
        if preview.plan.get("model_id") != expected:
            raise Error("unsupported_model", "引擎识别出的模型与自动推荐不符，请核对权重和引擎版本。")
        if expected == native.FLASH:
            studio_recommend.check_flash_plan(preview.config, preview.plan)
        elif (offer.get("variant") == "iq3_xxs") != (preview.plan.get("variant") == "iq3_xxs"):
            raise Error("variant_mismatch", "引擎预览与所选 Qwen4 权重量化不符，请检查引擎版本和分片。")
        return preview

    def evaluate_offer(self, offer, probed, config, calibration, balanced=None):
        if offer.get("model_id") == native.FLASH:
            if offer["config"] is None:
                return offer, self.preview_offer(offer, probed)
            def preview_flash(cfg):
                if self.closing:
                    raise Error("closing", "Studio 正在退出。")
                if balanced and cfg == balanced.config:
                    return balanced
                return self.preview_offer(dict(offer, config=cfg), probed)
            boost = native.FLASH_IQ in probed[1] and "+cublas" in self.caps["engine"].split()
            return studio_recommend.preview_flash(offer, balanced, preview_flash, boost=boost)
        if offer["kind"] != "fast" or offer["config"] is None:
            return offer, self.preview_offer(offer, probed)
        devices, features = probed
        iq3 = offer.get("variant") == "iq3_xxs"
        if balanced and not iq3:
            offers = studio_recommend.recommend(self.host, devices, config,
                                                calibration=calibration, baseline=balanced.plan)
            offer = next(row for row in offers if row["kind"] == "fast")
        mode = native.qwen_boost_mode(offer["config"], devices)
        if iq3 and balanced:
            mode = balanced.plan.get("boost_matmul", mode)
        if not (mode in native.MIXED and mode in features and (iq3 or "qwen-stream-boost" in features)
                and "+cublas" in self.caps["engine"].split()):
            mode = None

        def preview(cfg):
            if self.closing:
                raise Error("closing", "Studio 正在退出。")
            if balanced and cfg == balanced.config:
                return balanced
            return self.preview_offer(dict(offer, config=cfg), probed)

        if iq3:
            granted = config["pinned_mib"] if "qwen-iq-pull" in features else 0
            return studio_recommend.preview_iq3(offer, balanced, mode, preview, pin_limit=granted)
        granted = config["pinned_mib"] if "qwen-sparse-input" in features else 0
        return studio_recommend.preview_fast(offer, balanced, devices, calibration, mode, preview, sparse_pin=granted)

    def recommend(self, raw):
        config = native.configuration(raw, self.host, self.devices)
        self.emit("正在核对已选显卡的可用显存")
        probed, offers, hardware = self.offers(config)
        rows, baseline = [], None
        for offer in offers:
            if self.closing:
                raise Error("closing", "Studio 正在退出。")
            row = dict(offer, ok=False, config=None, plan=None, error=None)
            row.pop("pin_offer", None)
            rows.append(row)
            self.emit(f"正在核算{offer['title']}方案", kind=offer["kind"])
            try:
                offer, preview = self.evaluate_offer(offer, probed, config, hardware["rows"], baseline)
            except Exception as exc:
                err = problem(exc)
                if err.code in ("cuda_host", "device_changed"):
                    raise err
                row["error"] = dict(code=err.code, message=str(err))
            else:
                if offer["kind"] == "measured":
                    revised = studio_partition.reprice(baseline.config, baseline.plan, preview.plan,
                                                       probed[0], hardware["rows"])
                    if not revised:
                        row.update(reason="实际分层的驻留、窗口或预期收益未达要求，保留自动分配。", estimate=None)
                        continue
                    suffix = offer["reason"].removeprefix(offer["estimate"]["reason"])
                    offer["reason"] = revised["reason"] + suffix
                    row["estimate"] = revised
                elif offer["kind"] == "community" and not studio_partition.preserves(baseline.plan, preview.plan):
                    row.update(reason="分层后驻留容量、窗口或草稿规格变化，保留自动分配。", estimate=None)
                    continue
                plan = {k: preview.plan[k] for k in PLAN_SUMMARY if k in preview.plan}
                row.update(ok=True, config=preview.config, plan=plan, reason=offer["reason"])
                if offer.get("pin_offer"):
                    row["pin_offer"] = offer["pin_offer"]
                if offer["kind"] == "balanced" and not preview.bunny["revision"]:
                    baseline = preview
            if (offer["kind"] == "fast" and baseline and offer.get("model_id") != native.FLASH
                    and offer.get("variant") != "iq3_xxs"):
                # Compare two-card Boost cuts against Boost with automatic cuts.
                # Three/four-card and community trials retain the strict control.
                control = rows[0]
                if (row["ok"] and len(config["gpus"]) == 2 and not preview.bunny["revision"]
                        and native.matmul(preview.config) in native.MIXED):
                    baseline, control = preview, row
                offers.extend(self.placements(baseline, probed[0], hardware["rows"], control))
        return dict(config=config, recommendations=rows, hardware=hardware)

    def placements(self, preview, devices, rows, balanced):
        config, plan = preview.config, preview.plan
        advice = self.observatory.advice(config, devices, rows)
        cuts = advice and advice["cuts"]
        if advice and (not cuts or cuts == [s["end"] for s in plan["stages"][:-1]]):
            balanced["reason"] += advice["message"]
            cuts = None
        if not rows or len(config["gpus"]) < 2 or "--stage-cut" not in preview.features:
            return
        local = studio_partition.suggest(config, plan, devices, rows)
        if local:
            reason = local["reason"]
            if cuts == local["cuts"]:
                reason += "社区候选与本机标定的切点一致。"
                cuts = None
            yield dict(kind="measured", title="标定分层", reason=reason, estimate=local,
                       config=studio_partition.fixed(config, local["cuts"]))
        if cuts and studio_partition.eligible(config, plan):
            yield dict(kind="community", title="社区候选", reason=advice["message"],
                       config=studio_partition.fixed(config, cuts))

    def prefill_recommendation(self, args):
        """Only an explicit quick trial adopts the freshly verified plan."""
        if not self.caps["recommend"]:
            return  # Inventory already reports the missing engine or GPU.
        if args.recommend_gpu is not None:
            cards = [d for d in self.devices if d["gpu"] == args.recommend_gpu]
            if not cards:
                raise Error("invalid_gpu", f"找不到 GPU {args.recommend_gpu}，请核对 --recommend-gpu。")
            self.config = native.defaults(self.host, cards, self.config["weights"])
        cfg = self.config
        if args.vram_mib and cfg["gpus"]:
            cfg["gpus"][0]["vram_mib"] = args.vram_mib
        cfg["ram_mib"] = args.ram_mib or cfg["ram_mib"]
        cfg["pinned_mib"] = min(args.pinned_mib or cfg["pinned_mib"], cfg["ram_mib"])
        cfg["cores"] = min(args.cores or cfg["cores"], self.host["physical_cores"])
        try:
            config = native.configuration(cfg, self.host, self.devices)
            probed, offers, hardware = self.offers(config)
            offer = next(row for row in offers if row["kind"] == args.recommend)
            baseline = None
            iq3 = offer.get("variant") == "iq3_xxs"
            flash = offer.get("model_id") == native.FLASH
            if args.recommend == "fast" and (flash or iq3 or "qwen-stream-boost" in probed[1]):
                balanced = (studio_recommend.try_flash_preview(offers[0], lambda row: self.preview_offer(row, probed))
                            if flash else self.preview_offer(offers[0], probed))
                if balanced is not None and not balanced.bunny["revision"]:
                    baseline = balanced
            offer, preview = self.evaluate_offer(offer, probed, config, hardware["rows"], baseline)
            if (not (flash or iq3) and getattr(args, "quick_tune", False) and args.recommend == "fast"
                    and not preview.caps.get("bunny_v2")):
                base = native.qwen_tuning_base(preview.config, preview.plan)
                if base != preview.config:
                    preview = self.preview_offer(dict(offer, config=base), probed)
        except Exception as exc:
            message = f"未能应用推荐方案，已保留手动设置。{problem(exc)}"
        else:
            self.config, self.devices = preview.config, preview.devices
            self.set_hardware(self.config)
            self.caps, self.features = preview.caps, preview.features
            grant = self.config["gpus"][0]
            detail = offer["reason"].rstrip("。")
            label = "Flash Next" if flash else "Qwen4"
            message = (f"已填入 {label}「{offer['title']}」方案，GPU {grant['gpu']} 显存上限 "
                       f"{grant['vram_mib']:,} MiB。{detail}。请预览确认后启动。")
            if getattr(args, "quick_tune", False) and flash:
                message += "Flash Next 暂不参加首次实测调优。已填入静态推荐，不会自动启动测试。"
            elif getattr(args, "quick_tune", False) and iq3:
                message += "IQ3_XXS 暂不参加自动调优的整模对照，可在调优页标定本机算子。"
            elif getattr(args, "quick_tune", False):
                print("首次实测 · 预览通过，独占所选显卡最多 180 秒、6 次。新方案需手动应用。", flush=True)
                self.plan, self.command, self.bunny = preview.plan, preview.command, preview.bunny
                self.codec_baseline = preview.codec_baseline
                self.submit(dict(action="trial", quick=True, config=self.config))
                return
        self.hints = [dict(code="preset", level="warning", message=message)]

    def deploy(self, action, cfg, workspace, current, *, probed=None):
        # A rollback can have a nonzero revision but no approved trial.
        if action == "start" and not self.plan:
            raise Error("preview_required", "请先按当前权重、显卡、预算和精度预览，再启动服务。")
        mode = cfg["codec_policy"]
        profile = workspace.folder if (native.bunny_layout(cfg) and native.bunny_owner_options(cfg) is not None
                                       and current.get("trial")) else None
        if profile and current["profile"] in tuning.bunny.service.CODECS:
            mode = current["profile"].removeprefix("codec-")
        if action == "plan":
            self.invalidate_preview()
            known = self.caps["model_id"]
            self.select_model(None)
            if probed is None:
                self.emit("正在核算各卡容量")
                probed = native.probe_selected(self.ae, cfg, self.devices, self.features)
            devices, features = probed
            self.features = native.engine_features(features)
            if not workspace.matches_devices(devices):
                raise Error("device_changed", "显卡编号对应的设备已变化。请重新探测设备，再确认预算和精度。")
            self.devices = devices
            self.caps = dict(self.caps, model_id=known, flash_options=known == native.FLASH,
                             kv_formats=self.kv_formats(known))
        elif any(card.get("uuid") for card in workspace.cards.values()):
            # Ordinals can change between preview and start. The unselected
            # inventory query avoids allocating a second CUDA context.
            actual = json.loads(native.run([self.ae, "devices"]).stdout)["devices"]
            current_grants = device_inventory.remap(cfg["gpus"], self.devices, actual)
            if current_grants != cfg["gpus"]:
                self.invalidate_preview()
                raise Error("device_changed", "启动前显卡顺序或设备发生变化，请重新探测并预览。")
        supports_kv = not self.features or "--kv-format" in self.features
        if cfg.get("kv_format") == "adaptive" and "adaptive" not in self.kv_formats(None):
            raise Error("unsupported_kv", "当前引擎未提供自适应 KV，请更新引擎或选择 FP32 后重新预览。")
        mixed = native.matmul(cfg) in native.BOOST_MODES
        cpu = cfg["inference"].get("cpu_experts")
        replicas = cfg["inference"].get("replica_lanes")
        if replicas:
            count = cfg["inference"].get("replica_count", 2)
            if not self.supports_replicas(count):
                raise Error("replicas", f"请使用支持 {count} 组副本和 cuBLAS 的引擎，或关闭多副本。")
        if mixed and not self.supports_performance(native.matmul(cfg)):
            raise Error("unsupported_matmul", "当前引擎不支持混合预填。请切回日用或使用带 cuBLAS 的新版引擎。")
        if cfg["inference"].get("duet") and self.features and "--flash-duet" not in self.features:
            raise Error("flash_duet", "当前引擎未提供双流交错。请关闭此选项后重新预览。")
        if cfg["inference"].get("ahead") and "--flash-ahead" not in self.features:
            raise Error("flash_ahead", "当前引擎未提供提前验证。请关闭此选项后重新预览。")
        if cfg["inference"].get("batch_verify") and self.features and "--batch-verify" not in self.features:
            raise Error("batch_verify", "当前引擎未提供联合验证。请关闭此选项后重新预览。")
        if cfg["inference"].get("cuts") and "--prefill-cut" not in self.features:
            raise Error("unsupported_cuts", "当前引擎未提供多卡分界选项。请恢复自动分层再预览。")
        if cfg["inference"].get("stage_cuts") and "--stage-cut" not in self.features:
            raise Error("unsupported_cuts", "当前引擎不支持固定分层。请恢复自动分层再预览。")
        # On activation the validated recipe owns the layout and draft settings.
        # Check the operator's original precision and grants against the effective plan.
        approved = profile and workspace.layout
        check = cfg
        if approved:
            mode = "baseline"
            check = native.qwen_tuning_base(cfg, keep_cache=False)
        # Volta helpers cannot run a baseline layout. Staged helpers also require phase.
        required_phase = native.needs_phase(cfg, self.devices)
        if mode != "baseline" and not required_phase and not self.codec_baseline:
            self.emit("正在按相同资源上限核算基线")
            base = dict(cfg, codec_policy="baseline", goal="balanced" if profile else cfg["goal"])
            if cpu or cfg["inference"].get("ahead") or native.matmul(cfg) == native.FLASH_IQ:
                # Keep draft depth, dropping only options tied to the selected layout.
                omit = {"cpu_experts", "ahead"}
                if native.matmul(cfg) == native.FLASH_IQ:
                    omit.add("matmul")
                base["inference"] = {k: v for k, v in cfg["inference"].items() if k not in omit}
            if base["inference"].get("rt_chain") and native.flash_rt_pair(cfg, self.devices) == "phase":
                # A mixed pair can verify two tokens only under phase placement.
                base["inference"] = dict(base["inference"], rt_chain=False)
            self.codec_baseline = native.preview(native.serve_args(self.ae, base, supports_kv=supports_kv))
            native.check_inference(base, self.codec_baseline)
            self.select_model(self.codec_baseline.get("model_id"))
        if not required_phase and mode not in self.caps["codec_policies"]:
            raise Error("codec_unavailable", "当前模型、显卡或并行设置不支持此策略，请切回基线后重新预览。")
        if cpu and not approved and not self.caps["cpu_gate_option"]:
            raise Error("cpu_experts", "当前配置未提供 CPU 协助。请关闭协助或调整资源。")
        if cpu and cfg["inference"].get("mtp") == "auto" and not self.caps.get("qwen_stream_boost"):
            raise Error("cpu_experts", "请升级引擎，或选择固定两步 MTP。")
        cmd = native.serve_args(self.ae, cfg, profile, self.caps["model_id"], supports_kv=supports_kv)
        table = self.optimizer.table(workspace)
        tuning_args = {"ops": table} if table else {}
        if table and "verify_two" in current.get("demand", {}):
            tuning_args["demand"] = current["demand"]
        if action == "plan":
            plan = native.preview(cmd, **tuning_args)
            native.check_inference(check, plan, self.devices)
            if plan.get("variant") == "iq3_xxs" and profile:
                raise Error("unsupported_model", "IQ3_XXS 仅使用引擎内置规划，请清除已套用的调优方案。")
            tuning.check_codec(plan, mode)
            model_id = plan.get("model_id")
            if not model_id and len(cfg["gpus"]) <= 2:
                # Older executables identify Qwen4 only via native Bunny admission.
                try:
                    legacy = plan if profile else native.preview([*cmd[:-2], "--bunny-trial", "default"])
                    if legacy.get("bunny", {}).get("format") == "bunny-service-v1":
                        model_id = tuning.MODEL
                except Error:
                    pass
            with self.lock:
                self.plan, self.command = plan, native.preview_command(cmd)
                self.select_model(model_id)
                self.hints.extend(tuning.prefill_notes(cfg, plan))
        else:
            plan = self.start_service(workspace, current, cmd, tuning_args, check, mode)
        return dict(config=cfg, plan=plan)

    def start_service(self, workspace, current, cmd, tuning_args, check, mode):
        cfg = self.config
        self.emit("正在启动独立的本机推理进程")
        with self.lock:
            if self.closing:
                raise Error("closing", "Studio 正在退出。")
            self.service = svc = native.Service(cfg, cmd, self.inference_key.load(), **tuning_args)
            svc.studio_scope = (workspace.scope, current["revision"])
            svc.approved_plan = self.plan
            self.adviser = None
        try:
            plan = svc.start()
            native.check_inference(check, plan, self.devices)
            if svc.model.get("matmul", "strict") != native.matmul(cfg):
                raise Error("matmul_mismatch", "服务报告的计算档与预览不一致，已停止服务。请重新预览。")
            mixed = native.matmul(cfg) in native.BOOST_MODES
            check_model = mixed or cfg["inference"].get("cpu_experts") or cfg["inference"].get("replica_lanes")
            if (check_model and svc.model.get("model_id") != cfg["inference"]["model_id"]
                    or changed_layout(self.plan, plan)):
                raise Error("matmul_mismatch" if mixed else "layout_mismatch",
                            "模型、历史精度或资源分配与预览不一致，已停止服务。请重新预览。")
            tuning.check_codec(plan, mode)
            model_id = svc.model["id"]
            with self.lock:
                if self.closing:
                    raise Error("closing", "Studio 正在退出。")
                self.plan = svc.approved_plan = plan
                self.select_model(model_id)
                if (self.caps.get("bunny_v2") or plan.get("variant") == "iq3_xxs") and current["demand"]["enabled"]:
                    svc.capture = tuning.Capture(workspace, current["profile"])
                if self.caps["prefill_cuts"] and cfg["inference"].get("prefill_helper") and len(cfg["gpus"]) >= 3:
                    self.adviser = tuning.PrefillAdvice(workspace.scope, cfg, plan)
                self.hints.extend(tuning.prefill_notes(cfg, plan))
            return plan
        except Exception:
            self.release_service(svc, invalidate=True)
            raise

    def close(self):
        with self.lock:
            self.closing = True
            self.download.stop.set()
            self.custom_download.stop.set()
            observer, svc, worker = self.observer, self.service, self.worker
        if observer:
            observer.cancel()
        if svc:
            self.save_observations(svc)
            svc.close()
        if worker:
            worker.join(timeout=10)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass  # Do not log the bootstrap URL or any request body.

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def send(self, status, data, content_type="application/json; charset=utf-8", **headers):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def reject(self, code, message, status=HTTPStatus.FORBIDDEN):
        self.send(status, dict(error=dict(code=code, message=message)))

    def local(self):
        origin = self.headers.get("Origin")
        if self.headers.get("Host") != self.server.authority or (origin and origin != self.server.origin):
            self.reject("local_only", "仅允许本机同源访问。")
            return False
        return True

    def signed_in(self):
        cookie = SimpleCookie(self.headers.get("Cookie", "")).get(self.server.cookie)
        if not cookie or not secrets.compare_digest(cookie.value, self.server.session):
            self.reject("session_required", "请使用 Studio 终端给出的本机入口。", HTTPStatus.UNAUTHORIZED)
            return False
        return True

    def do_GET(self):
        if not self.local():
            return
        path = self.path.partition("?")[0]
        server = self.server
        if path.startswith("/open/"):
            with server.auth_lock:
                if not server.ticket or not secrets.compare_digest(path, "/open/" + server.ticket):
                    if "text/html" in self.headers.get("Accept", ""):
                        return self.send(303, b"", Location="/")
                    return self.reject("invalid_ticket", "该入口已失效，请在原浏览器刷新 Studio。")
                server.ticket = None
            value = f"{server.cookie}={server.session}; Path={API}; HttpOnly; SameSite=Strict"
            return self.send(303, b"", Location="/", **{"Set-Cookie": value})
        if path == API + "/state":
            if self.signed_in():
                self.send(200, server.app.snapshot())
            return
        if path == "/":
            path = "/index.html"
        if re.fullmatch(r"/[A-Za-z0-9_.-]+\.(html|css|js)", path):
            file = native.ROOT / "studio" / path[1:]
            if file.is_file():
                mime = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
                return self.send(200, file.read_bytes(), mime[file.suffix] + "; charset=utf-8")
        self.reject("not_found", "未找到本机页面。", HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if not self.local() or not self.signed_in():
            return
        if self.path not in (API + "/action", API + "/download", API + "/api-key"):
            return self.reject("not_found", "未知管理接口。", HTTPStatus.NOT_FOUND)
        if not secrets.compare_digest(self.headers.get("X-Studio-CSRF", ""), self.server.app.csrf):
            return self.reject("csrf", "会话已变化，请刷新页面。")
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > MAX_REQUEST_BYTES:
                self.reject("request_too_large", "完整请求超过 2 MiB，请缩短输入或开始新对话。",
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                # Closing with unread bytes can reset the connection before Windows delivers the 413.
                while size and (chunk := self.rfile.read(min(size, 64*1024))):
                    size -= len(chunk)
                return
            if size <= 0 or self.headers.get_content_type() != "application/json":
                raise ValueError
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError
        except (ValueError, RecursionError):
            return self.reject("invalid_json", "请提交不超过 2 MiB 的 JSON 对象。", HTTPStatus.BAD_REQUEST)
        try:
            if self.path == API + "/api-key":
                return self.send(200, self.server.app.manage_key(data))
            if self.path == API + "/download":
                return self.send(200, self.server.app.manage_download(data))
            task_id = self.server.app.submit(data)
        except Exception as exc:
            err = problem(exc)
            status = HTTPStatus.CONFLICT if err.code == "busy" else HTTPStatus.BAD_REQUEST
            return self.reject(err.code, str(err), status)
        if data["action"] == "shutdown":
            try:
                self.send(HTTPStatus.ACCEPTED, dict(task_id=task_id, status="closing"))
            finally:
                self.server.shutdown()
        else:
            self.send(HTTPStatus.ACCEPTED, dict(task_id=task_id))


class Server(ThreadingHTTPServer):
    # Windows SO_REUSEADDR lets two listeners accept on the same loopback port.
    allow_reuse_address = os.name != "nt"

    def __init__(self, app, port=0):
        super().__init__((native.LOOPBACK, port), Handler)
        self.app = app
        self.authority = f"{native.LOOPBACK}:{self.server_port}"
        self.origin = "http://" + self.authority
        self.auth_lock = threading.Lock()
        self.cookie = "ae_studio_" + str(self.server_port)
        self.ticket, self.session = secrets.token_urlsafe(32), secrets.token_hex(32)
        self.opening = None

    window = None
    desktop = False
    desktop_status = None

    def close_if_idle(self):
        try:
            self.app.submit({"action": "shutdown"})
        except Error:
            return False
        self.shutdown()
        return True

    def entry(self):
        with self.auth_lock:
            if not self.ticket:
                self.ticket = secrets.token_urlsafe(32)
            return self.origin + "/open/" + self.ticket

    def service_actions(self):
        if self.app:
            self.app.maintenance()
        if self.desktop:
            app = self.app
            with app.lock:
                working = app.task and app.task["status"] == "running"
                status = "WORK" if working else "SERVING" if app.service else "IDLE"
                if app.download_running(app.download) or app.download_running(app.custom_download):
                    status = "DOWNLOAD"
            if status != self.desktop_status:
                print("STATUS " + status, flush=True)
                self.desktop_status = status
        if self.window and self.window.requested():
            if self.desktop:
                print("FOCUS", flush=True)
            else:
                self.open_browser()

    def open_browser(self):
        url = self.entry()
        # A slow browser may still be redeeming this one-time link.
        if self.opening == url and time.monotonic() < self.retry_at:
            return
        try:
            if webbrowser.open(url):
                self.opening, self.retry_at = url, time.monotonic() + 3
                return
        except (OSError, webbrowser.Error):
            pass
        print("NO_BROWSER" if self.desktop else f"无法自动打开浏览器，请在本机访问 {url}", flush=True)


def main():
    state = Path(os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_STATE_HOME") or Path.home() / ".local/state")
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ae", type=Path, default=native.executable())
    parser.add_argument("--state", type=Path, default=state / "AntiEntropy/Studio")
    parser.add_argument("--weights", type=Path, help="prefill a local GGUF or shard directory")
    parser.add_argument("--quick-tune", action="store_true", help="measure a first-run candidate, leaving activation to you")
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--preset", help="prefill a saved deployment by name")
    preset.add_argument("--preset-file", type=Path, help="import portable budget preferences")
    preset.add_argument("--recommend", choices=studio_recommend.TITLES, help="prefill one verified model recommendation")
    for name in RECOMMEND_LIMITS:
        parser.add_argument("--" + name.replace("_", "-"), type=int, metavar="N",
                            help="GPU index for --recommend" if name == "recommend_gpu" else "limit for --recommend")
    parser.add_argument("--port", type=int, default=0, help="Studio port, 0 chooses a free port")
    parser.add_argument("--open", action="store_true", help="open the one-time Studio entry in the default browser")
    parser.add_argument("--desktop", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--use-api-key", action="store_true", help="use AE_API_KEY for external inference clients")
    parser.add_argument("--bunny-case", action="append", type=Path, help="three local two-turn JSON cases")
    args = parser.parse_args()
    if args.quick_tune:
        if args.preset or args.preset_file or not args.weights:
            parser.error("--quick-tune 需要本地 --weights，不能与已保存的预设同时使用。")
        args.recommend = args.recommend or "fast"
    if args.recommend and not args.weights:
        parser.error("--recommend 需要用 --weights 指定本机 GGUF 文件或分片目录。")
    for name, minimum in RECOMMEND_LIMITS.items():
        if (value := getattr(args, name)) is not None:
            option = "--" + name.replace("_", "-")
            if not args.recommend:
                parser.error(f"{option} 需配合 --recommend 使用。")
            if not minimum <= value <= 2**31 - 1:
                parser.error(f"{option} 需要 {minimum} 至 2147483647 之间的整数。")
    if not 0 <= args.port <= 65535:
        parser.error("工作台端口应为 0 至 65535。使用 0 可自动选择空闲端口。")
    if args.bunny_case and len(args.bunny_case) != 3:
        parser.error("supply --bunny-case three times")
    key = os.getenv("AE_API_KEY") if args.use_api_key else None
    if args.use_api_key and not key:
        parser.error("set AE_API_KEY before using --use-api-key")
    # A second shortcut click should reopen this service, including its model
    # and credentials. Custom invocations still get an independent instance.
    if os.name == "nt" and (args.open or args.desktop) and not any((args.port, args.weights, args.preset,
                                                 args.preset_file, args.bunny_case, key)):
        if __package__:
            from .studio_window import StudioWindow
        else:
            from studio_window import StudioWindow
        with StudioWindow(args.ae, args.state) as window:
            if window.owner:
                serve(args, parser, key, window)
            else:
                print("REUSED" if args.desktop else "已通知正在运行的 Studio 打开工作台。")
    else:
        serve(args, parser, key)


def serve(args, parser, key, window=None):
    # Reserve the port before Studio probes the engine or imports a preset.
    # Keep the WebView origin stable so themes and onboarding survive restarts.
    port_file = args.state / "desktop-port"
    server = None
    if args.desktop and not args.port:
        try:
            port = int(port_file.read_text(encoding="ascii"))
            if 1024 <= port <= 65535:
                server = Server(None, port)
        except (OSError, ValueError):
            pass
    try:
        server = server or Server(None, args.port)
    except OSError as exc:
        parser.error(f"无法监听工作台端口 {args.port}。请换用空闲端口或用 0 自动选择。{exc}")
    with server:
        server.window = window
        app = server.app = Studio(args.ae.resolve(), args.state.resolve(), str(args.weights) if args.weights else "",
                                  key, args.bunny_case or (), desktop=args.desktop)
        try:
            try:
                if args.preset:
                    app.preset("load_config", dict(name=args.preset), args.weights)
                elif args.preset_file:
                    intent = json.loads(args.preset_file.read_text(encoding="utf-8-sig"))
                    app.preset("import_config", dict(preset=intent), args.weights)
                elif args.recommend:
                    app.prefill_recommendation(args)
            except (Error, OSError, ValueError) as exc:
                parser.error(str(exc))
            app.models.open(app.config["weights"])
            if window:
                window.requested()
            if args.desktop:
                if __package__:
                    from .studio_window import listen
                else:
                    from studio_window import listen
                if not args.port:
                    args.state.mkdir(parents=True, exist_ok=True)
                    port_file.write_text(str(server.server_port), encoding="ascii")
                server.desktop = True
                print("READY " + server.entry(), flush=True)
                listen(server)
            else:
                print(f"Studio · {server.entry()}", flush=True)
                if args.open:
                    server.open_browser()
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            app.close()


if __name__ == "__main__":
    main()
