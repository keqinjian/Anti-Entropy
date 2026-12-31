"""Named local deployments. Portable preferences carry no file or device identity."""
import json
from pathlib import Path
import re

if __package__:
    from . import bunny, studio_runtime as native
    from .gguf_files import gguf_files
    from .studio_bunny import stamp
else:
    import bunny
    import studio_runtime as native
    from gguf_files import gguf_files
    from studio_bunny import stamp


FORMAT = "ae.studio.intent.v1"
FIELDS = ("goal", "codec_policy", "kv_format", "inference", *native.LIMITS)
RT_OPTIONS = {"draft_dir", "duet", "rt_chain", "ahead"}
Error = native.Error


def encode_options(config):
    """U1 understands default deployments and its own 27B settings."""
    opts = config.get("inference")
    if not opts:
        config.pop("inference", None)
    elif opts["model_id"] == native.BONSAI27:
        config.pop("inference")
        config.update(bonsai_mtp=opts["mtp"], bonsai_lookup=opts["lookup"])
    return config


def portable(entry):
    config = native.normalize(entry["config"])
    if config["inference"].get("replica_lanes"):
        config["inference"] = {}
    local = RT_OPTIONS | {"cpu_experts", "stage_cuts"}
    config["inference"] = {k: v for k, v in config["inference"].items() if k not in local}
    intent = {k: config[k] for k in FIELDS}
    return dict(format=FORMAT, model_id=entry["model_id"], vram_mib=[g["vram_mib"] for g in config["gpus"]],
                **encode_options(intent))


def migrate(intent):
    intent = native.normalize(intent, portable=True)
    if (set(intent) != {"format", "model_id", "vram_mib", *FIELDS}
            or intent["format"] != FORMAT or not isinstance(intent["model_id"], str)
            or (intent["inference"] and intent["inference"]["model_id"] != intent["model_id"])
            or not re.fullmatch(r"[a-zA-Z0-9._-]{0,96}", intent["model_id"])):
        raise Error("invalid_preset", "请选择 Studio 导出的资源偏好文件。")
    native.check_limits(intent)
    caps = intent["vram_mib"]
    if not isinstance(caps, list) or not 1 <= len(caps) <= 4:
        raise Error("invalid_preset", "原显存上限应对应 1–4 张卡。")
    native.check_kv(intent, intent["model_id"])
    budgets = " / ".join(str(native.integer(n, "vram_mib")) for n in caps)
    config = dict(weights="", port=0, gpus=[], **{k: intent[k] for k in FIELDS})
    model = intent["model_id"] or "原模型"
    notes = [f"{model} 的原显存上限为 {budgets} MiB。请重新选择本机模型和显卡。",
             "仅导入资源偏好，原设备的测量和激活记录不会迁移。"]
    native.reset_matmul(config, notes)
    native.reset_kv(config, notes)
    if config["codec_policy"] == "phase-fused":
        config["codec_policy"] = "phase"
        notes.append("已保留分阶段驻留。实验性融合计算可能改变回答，请在本机重新选择。")
    if model == native.QWEN and config["codec_policy"] == "elastic" and config["parallel"] == 2:
        config.update(codec_policy="baseline", inference={})
        notes.append("双路 CPU 协助需在本机重新选择。预览后可在「切换策略」中选「动态专家缓存」。")
    if model == native.QWEN and config["codec_policy"] == "mapped":
        notes.append("CPU 协助需在本机手动开启。预览后可在「切换策略」中选择。")
    if model == native.FLASH:
        notes.append("RT 草稿、三行验证和提前验证已关闭。如需使用，请在本机重新选择目录并预览。")
    if config["inference"].get("prefill_helper"):
        notes.append("辅助预填需要首卡常驻全部模型层。请先选主卡，再按预填顺序添加相同架构的辅助卡。")
    if config["inference"].get("cuts"):
        notes.append("偏好中包含手动分界。更换显卡或预算后请重新核对，或恢复自动分层。")
    return config, notes


def weights_key(value):
    """Match Studio's GGUF file stamps without reading model data."""
    try:
        path = native.local_path(value)
        if not path.is_dir() and not (path.suffix.lower() == ".gguf" and path.is_file()):
            return None
        return bunny.digest(list(map(stamp, gguf_files(path))))
    except (OSError, ValueError, Error):
        return None


def saved_config(entry):
    """Check saved limits before restoring GPU ordinals or offering a preset."""
    try:
        config = native.normalize(entry["config"])
        devices, grants = entry["devices"], config["gpus"]
        if (set(config) != {"weights", "gpus", "port", *FIELDS} or not isinstance(entry["model_id"], str)
                or not isinstance(devices, list) or not isinstance(grants, list)
                or not 1 <= len(grants) == len(devices) <= 4):
            raise Error("invalid_preset", "本机配置不完整。")
        native.check_limits(config)
        native.check_kv(config, entry["model_id"])
        native.integer(config["port"], "port", 0, 65535)
        for card, grant in zip(devices, grants):
            if (not all(isinstance(card[k], str) and card[k] for k in ("pci", "name"))
                    or native.integer(grant["vram_mib"], "vram_mib") != card["vram_mib"]):
                raise Error("invalid_preset", "原显卡信息或显存上限不一致。")
        return config
    except (KeyError, TypeError) as exc:
        raise Error("invalid_preset", "本机配置不完整。") from exc


class Presets:
    def __init__(self, folder):
        self.file = folder / "deployments.json"

    def read(self):
        entries = json.loads(self.file.read_bytes()) if self.file.is_file() else {}
        if not isinstance(entries, dict):
            raise ValueError("本机配置库格式错误，请核对 deployments.json。")
        return entries

    def catalog(self, warnings=None):
        result = []
        for name, entry in self.read().items():
            try:
                opts = saved_config(entry)["inference"]
            except Error as exc:
                if warnings is not None:
                    warnings.append(dict(code="invalid_preset", level="warning", message=f"已跳过配置「{name}」。{exc}"))
                continue
            intent = portable(entry)
            result.append(dict(name=name, model_id=entry["model_id"], devices=entry["devices"],
                               goal=intent["goal"], codec_policy=intent["codec_policy"], kv_format=intent["kv_format"],
                               context=intent["context"], parallel=intent["parallel"],
                               cpu_experts=opts.get("cpu_experts", 0), rt_chain=opts.get("rt_chain", False),
                               ahead=opts.get("ahead", False),
                               replica_lanes=opts.get("replica_lanes", 0), replica_count=opts.get("replica_count"),
                               portable=intent))
        return result

    def save(self, name, config, model_id, devices, *, boost_key=None):
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 48 or not name.isprintable():
            raise Error("invalid_name", "请使用 1–48 个可见字符命名配置。")
        name = name.strip()
        key = weights_key(config["weights"])
        if key is None:
            raise Error("invalid_weights", "权重路径已失效，请重新选择并预览。")
        cards = {d["gpu"]: d for d in devices}
        identity = [dict(name=cards[g["gpu"]]["name"], pci=cards[g["gpu"]]["pci"], vram_mib=g["vram_mib"])
                    for g in config["gpus"]]
        with bunny.exclusive(self.file.parent):
            entries = self.read()
            if name in entries:
                raise Error("duplicate_name", "已有同名配置，请换一个名称。")
            stored = encode_options(native.compact_config(config))
            entries[name] = dict(config=stored, model_id=model_id or "", devices=identity, weights_key=key)
            saved_config(entries[name])
            if boost_key:
                entries[name]["boost_key"] = boost_key
            bunny.write(self.file, entries)
        return name

    def delete(self, name):
        with bunny.exclusive(self.file.parent):
            entries = self.read()
            if not isinstance(name, str) or name not in entries:
                raise Error("unknown_preset", "未找到这份本机配置。")
            del entries[name]
            bunny.write(self.file, entries)

    def load(self, name, devices):
        config, notes, _ = self.prepare(name, devices)
        return config, notes

    def prepare(self, name, devices, local_key=None):
        """Load strict. A matching local save may offer a separate, explicit Boost preview."""
        entry = self.read().get(name) if isinstance(name, str) else None
        if not entry:
            raise Error("unknown_preset", "未找到这份本机配置。")
        config = saved_config(entry)
        notes = []
        key = weights_key(config["weights"])
        if key is None or key != entry.get("weights_key", key):
            if key is None:
                config["weights"] = ""
            config.update(inference={}, codec_policy="baseline")
            native.reset_kv(config, notes)
            notes.append("原模型路径不可用，请重新选择本机权重。" if key is None else
                         "原路径下的权重已变化，已清除原模型的推理设置，请重新预览。")
        if cpu := config["inference"].get("cpu_experts"):
            depth = config["inference"]["mtp"]
            if depth != "0":
                strategy = "自动调节，最多 2 步" if depth == "auto" else f"固定 {depth} 步"
                notes.append(f"MTP {strategy}。CPU 仅协助预填，使用 {config['cores'] - 1} 个工作线程，分流预算 {cpu}，不占动态专家槽。")
            else:
                notes.append(f"已选 CPU 协助，占用上限 {config['cores']} 核，解码每层最多 {cpu} 个专家。实际采用量见请求详情。")
        # An ordinal can change with CUDA_VISIBLE_DEVICES. Never silently assign
        # the same number to a different GPU or drop one half of a paired grant.
        grants = []
        for device in entry["devices"]:
            matches = [d["gpu"] for d in devices if d["pci"] == device["pci"] and d["name"] == device["name"]]
            if len(matches) != 1:
                config["gpus"] = []
                notes.append(f"无法确定原显卡 {device['name']}（{device['pci']}），请重新分配全部显卡。")
                break
            grants.append(dict(gpu=matches[0], vram_mib=device["vram_mib"]))
        else:
            if grants != config["gpus"]:
                notes.append("显卡编号已变化，已按 PCI 地址和型号恢复原顺序。")
            config["gpus"] = grants
        if not config["gpus"]:
            native.reset_stage_cuts(config, notes)
            native.reset_kv(config, notes)
        draft = config["inference"].get("draft_dir")
        if draft and (not config["gpus"] or not Path(draft).is_dir()):
            opts = config["inference"]
            config["inference"] = dict({k: v for k, v in opts.items() if k not in RT_OPTIONS}, draft_dir="")
            local_key = None
            notes.append("原显卡或 RT 草稿目录不可用，已关闭草稿、双流与提前验证。请在「图与断点」中重新选择。")
        if config["inference"].get("replica_lanes") and not config["gpus"]:
            config["inference"] = {}
            notes.append("无法还原原部署，已关闭多副本。")
        offer = None
        if (local_key and entry.get("boost_key") and native.matmul(config) in native.BOOST_MODES
                and config["gpus"] and config["weights"] and local_key(config) == entry["boost_key"]):
            offer = dict(name=name, matmul=native.matmul(config), inference=config["inference"])
            notes.append("已按日用档载入。在部署页可确认恢复保存时的 Boost 并预览。")
        native.reset_matmul(config, [] if offer else notes)
        return config, notes, offer
