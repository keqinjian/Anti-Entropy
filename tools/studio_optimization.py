"""Studio's optional, one-shot maintenance. Model trials never activate a policy."""
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

if __package__:
    from . import bunny_kernels, studio_runtime as native
else:
    import bunny_kernels
    import studio_runtime as native


@dataclass
class Request:
    mode: str
    scope: tuple
    service: object = None
    incarnation: str = ""
    after: float = 0.

    def ready(self, service, now):
        if self.service is None:
            if service and service.incarnation:
                self.service = service
                self.incarnation = service.incarnation
                self.after = now + 90
            return False
        if self.mode == "idle":
            return not service or not service.incarnation
        return now >= self.after

    def stale(self, service):
        if self.service is None or self.mode != "reload":
            return False
        return service is not self.service or service.incarnation != self.incarnation


class Optimization:
    def __init__(self, engine):
        self.engine = Path(engine)
        self.available = self.engine.with_name("ae_opbench" + self.engine.suffix).is_file()
        self.issue = bunny_kernels.compile_issue(engine) if self.available else ""
        self.request = None
        self.key = None
        self.operators = {}

    @staticmethod
    def identity(app):
        return app.bunny.get("scope"), app.bunny.get("revision")

    def state(self, app):
        cfg, plan, caps = app.config, app.plan or {}, app.caps
        ready = bool(plan and plan.get("variant") != "iq3_xxs" and caps.get("bunny_v2") and caps.get("quick")
                     and cfg["cores"] >= 2 and cfg["max_tokens"] >= 2
                     and (app.bunny.get("trial") or (cfg["goal"] == "balanced" and cfg["kv_format"] == "f32"))
                     and cfg["context"] >= (caps.get("quick_min_context") or 0))
        kernels = (self.available and caps.get("model_id") == native.QWEN and bool(plan)
                   and len(cfg["gpus"]) == 1 and cfg["cores"] >= 2)
        result = dict(mode=self.request.mode if self.request else "runtime", armed=bool(self.request),
                      auto=ready, adaptive=bool(plan.get("adaptive_mtp")),
                      reload=ready and "try-unload" in app.engine_help,
                      kernels=kernels, compiled=kernels and not self.issue,
                      compile_issue=self.issue if kernels else "", selected=False,
                      choices=0, elapsed_ms=0, message="")
        if self.key == app.bunny.get("scope"):
            result.update(self.operators)
        return result

    def arm(self, app, mode):
        if mode == "runtime":
            self.request = None
        else:
            state = self.state(app)
            if mode not in ("idle", "reload") or not state["auto"] or (mode == "reload" and not state["reload"]):
                raise native.Error("unsupported_schedule", "请先预览支持快速实测的部署方案。")
            self.request = Request(mode, self.identity(app))
            self.request.ready(app.service, monotonic())
        return self.state(app)

    def take(self, app):
        request = self.request
        if not request:
            return None
        if (not app.plan or request.scope != self.identity(app) or request.stale(app.service)
                or (app.service and app.requires_restart(app.service))):
            self.request = None
            return None
        if request.ready(app.service, monotonic()):
            self.request = None
            return request
        return None

    def run(self, app, request, data):
        if request.mode == "idle":
            return app.perform("trial", data)
        service = request.service
        app.emit("正在核对所有请求的空闲时间")
        if app.observer.cancelled:
            return dict(aborted="cancelled")
        result = service.control("try-unload")
        if not result.get("acquired"):
            if result["status"] == "ok" and not app.observer.cancelled:
                request.after = monotonic() + 15
                with app.lock:
                    self.request = request
            return dict(deferred=True)
        try:
            app.save_observations(service)
            return app.perform("trial", data)
        finally:
            if not app.closing:
                app.emit("正在恢复原服务和原策略")
                app.load(service)

    def table(self, workspace):
        return bunny_kernels.verified_table(self.engine, workspace.folder / "operators" / "receipt.json")

    def bind(self, workspace):
        if self.key != workspace.scope:
            self.key = workspace.scope
            self.operators = dict(selected=bool(self.table(workspace))) if self.available else {}

    def tune(self, workspace, mode, observer, emit):
        cfg, folder = workspace.config, workspace.folder / "operators"
        if mode == "clear":
            (folder / "receipt.json").unlink(missing_ok=True)
            self.operators = {}
            return dict(status="cleared")
        if mode not in ("quick", "deep"):
            raise native.Error("invalid_mode", "请选择快速标定或本机编译。")
        if mode == "deep" and self.issue:
            raise native.Error("compile_unavailable", self.issue)
        grant = cfg["gpus"][0]
        steps = dict(quick="正在测量本机矩阵与混合算子", build="正在为本机编译候选",
                     deep="正在验证本机编译的算子")
        trial = native.deep_trial(cfg, workspace.active()) if mode == "deep" else None
        try:
            result = bunny_kernels.calibrate(
                self.engine, cfg["weights"], grant["gpu"], folder, mode=mode, cores=cfg["cores"],
                matmul=native.matmul(cfg), vram_mib=grant["vram_mib"], ram_mib=cfg["ram_mib"],
                cancel=lambda: observer.cancelled, observer=lambda stage: emit(steps[stage]),
                env=native.environment(), trial=trial)
        except InterruptedError:
            raise native.Error("cancelled", "已取消算子标定。") from None
        finally:
            self.operators = dict(selected=bool(self.table(workspace)))
        if result["status"] == "unavailable":
            raise native.Error("kernels_unavailable", result["reason"])
        deep = result.get("deep", {})
        if deep.get("local_selected"):
            deep["powershell"] = native.deep_command(deep)
            if deep["command"][1] == "serve":
                port = f"请先释放端口 {cfg['port']}。" if cfg["port"] else "端口将自动分配。"
                deep["reason"] = "复测将独立启动本机服务。" + port + "请在终端设置测试用 AE_API_KEY，测完按 Ctrl+C 退出。"
        names = {"hc": "超连接", "q8": "输入投影", "verify": "投机验证", "iq-gate": "专家门控与上投影",
                 "iq-down": "专家下投影", "iq-q5": "Q5 输入投影",
                 "iq-prefill-gate": "长窗专家门控与上投影",
                 "iq-win5": "前段 Q5 预填", "iq-win6": "前段 Q6 预填",
                 "iq-half5": "后段 Q5 预填", "iq-half6": "后段 Q6 预填",
                 "iq-q4": "Q4 分组", "iq-iq4": "IQ4 分组", "iq-q6": "Q6 输出投影"}
        measured = "、".join(names[op] for op in result["measured"])
        decision = "已保存本机算子选择" if self.operators["selected"] else "保留内置算子"
        faster = sorted({names[c["op"]] for c in result["choices"] if c.get("saving_ns")})
        if faster:
            decision = f"{'、'.join(faster)}有更快路径，启动时按显存预算分配"
        self.operators.update(choices=result["overrides"], elapsed_ms=result["elapsed_ms"],
                              message=f"已测量{measured}。{decision}。")
        return result
