"""Named local deployments. Portable preferences carry no file or device identity."""
import json
from pathlib import Path
import re

if __package__:
    from . import device_inventory
    from . import bunny, studio_config as rules
    from .studio_runtime import granted_cards, local_path
    from .gguf_files import model_files
    from .studio_bunny import stamp
else:
    import device_inventory
    import bunny
    import studio_config as rules
    from studio_runtime import granted_cards, local_path
    from gguf_files import model_files
    from studio_bunny import stamp


FORMAT = "ae.studio.intent.v1"
FIELDS = rules.FIELDS
RT_OPTIONS = rules.RT_OPTIONS
Error = rules.Error


def encode_options(config):
    """U1 understands default deployments and its own 27B settings."""
    opts = config.get("inference")
    if not opts:
        config.pop("inference", None)
    elif opts["model_id"] == rules.BONSAI27:
        config.pop("inference")
        config.update(bonsai_mtp=opts["mtp"], bonsai_lookup=opts["lookup"])
    return config


def portable(entry):
    return _intent(entry["model_id"], rules.deployment(entry["config"], model_id=entry["model_id"]))


def _intent(model, config):
    intent = {k: config[k] for k in FIELDS}
    local = RT_OPTIONS | {"cpu_experts", "stage_cuts"}
    opts = {} if config["inference"].get("replica_lanes") else config["inference"]
    intent["inference"] = {k: v for k, v in opts.items() if k not in local}
    return dict(format=FORMAT, model_id=model, vram_mib=[g["vram_mib"] for g in config["gpus"]],
                **encode_options(intent))


def migrate(intent):
    intent = rules.normalize(intent, portable=True)
    if (set(intent) != {"format", "model_id", "vram_mib", *FIELDS}
            or intent["format"] != FORMAT or not isinstance(intent["model_id"], str)
            or not re.fullmatch(r"[a-zA-Z0-9._-]{0,96}", intent["model_id"])):
        raise Error("invalid_preset", "请选择 Studio 导出的资源偏好文件。")
    caps = intent["vram_mib"]
    if not isinstance(caps, list) or not 1 <= len(caps) <= 4:
        raise Error("invalid_preset", "原显存上限应对应 1–4 张卡。")
    rules.check_limits(intent, model_id=intent["model_id"])
    rules.check_kv(intent, intent["model_id"])
    budgets = " / ".join(str(rules.integer(n, "vram_mib")) for n in caps)
    config = dict(weights="", port=0, gpus=[], **{k: intent[k] for k in FIELDS})
    model = intent["model_id"] or "原模型"
    notes = [f"{model} 的原显存上限为 {budgets} MiB。请重新选择本机模型和显卡。",
             "仅导入资源偏好，原设备的测量和激活记录不会迁移。"]
    rules.reset_matmul(config, notes)
    rules.reset_kv(config, notes)
    rules.reset_fusion(config, notes)
    if model == rules.QWEN and config["codec_policy"] == "elastic" and config["parallel"] == 2:
        config.update(codec_policy="baseline", inference={})
        notes.append("双路 CPU 协助需在本机重新选择。预览后可在「切换策略」中选「动态专家缓存」。")
    if model == rules.QWEN and config["codec_policy"] == "mapped":
        notes.append("CPU 协助需在本机手动开启。预览后可在「切换策略」中选择。")
    if model == rules.FLASH:
        notes.append("RT 草稿、三行验证和提前验证已关闭。如需使用，请在本机重新选择目录并预览。")
    if config["inference"].get("prefill_helper"):
        notes.append("辅助预填需要首卡常驻全部模型层。请先选主卡，再按预填顺序添加相同架构的辅助卡。")
    if config["inference"].get("cuts"):
        notes.append("偏好中包含手动分界。更换显卡或预算后请重新核对，或恢复自动分层。")
    return config, notes


def weights_key(value):
    """Match Studio's GGUF file stamps without reading model data."""
    try:
        return bunny.digest(list(map(stamp, model_files(local_path(value)))))
    except (OSError, ValueError, Error):
        return None


def saved_config(entry):
    """Check saved limits before restoring GPU ordinals or offering a preset."""
    try:
        config = rules.deployment(entry["config"], model_id=entry["model_id"])
        devices, grants = entry["devices"], config["gpus"]
        if not isinstance(entry["model_id"], str) or not isinstance(devices, list) or len(devices) != len(grants):
            raise Error("invalid_preset", "本机配置不完整。")
        for card, grant in zip(devices, grants):
            if (not all(isinstance(card[k], str) and card[k] for k in ("pci", "name"))
                    or rules.integer(card["vram_mib"], "vram_mib") != grant["vram_mib"]):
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
                config = saved_config(entry)
                opts = config["inference"]
            except Error as exc:
                if warnings is not None:
                    warnings.append(dict(code="invalid_preset", level="warning", message=f"已跳过配置「{name}」。{exc}"))
                continue
            intent = _intent(entry["model_id"], config)
            visible = [{k: d[k] for k in ("pci", "name", "vram_mib")} for d in entry["devices"]]
            result.append(dict(name=name, model_id=entry["model_id"], devices=visible,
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
        if model_id is not None and not isinstance(model_id, str):
            raise Error("invalid_preset", "请选择已预览的模型。")
        config = rules.deployment(config, model_id=model_id)
        model_id = model_id or config["inference"].get("model_id", "")
        key = weights_key(config["weights"])
        if key is None:
            raise Error("invalid_weights", "权重路径已失效，请重新选择并预览。")
        cards = granted_cards(config, devices)
        if any(not c.get("pci") or not c.get("name") for c in cards):
            raise Error("invalid_gpu", "无法确认显卡信息，请重新探测设备后再保存。")
        identity = [dict(device_inventory.card_identity(card), vram_mib=g["vram_mib"])
                    for card, g in zip(cards, config["gpus"])]
        with bunny.exclusive(self.file.parent):
            entries = self.read()
            if name in entries:
                raise Error("duplicate_name", "已有同名配置，请换一个名称。")
            stored = encode_options(rules.compact_config(config))
            entries[name] = dict(config=stored, model_id=model_id, devices=identity, weights_key=key)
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
            rules.reset_kv(config, notes)
            notes.append("原模型路径不可用，请重新选择本机权重。" if key is None else
                         "原路径下的权重已变化，已清除原模型的推理设置，请重新预览。")
        if cpu := config["inference"].get("cpu_experts"):
            depth = config["inference"]["mtp"]
            if depth != "0":
                strategy = "自动调节，最多 2 步" if depth == "auto" else f"固定 {depth} 步"
                notes.append(f"MTP {strategy}。CPU 仅协助预填，使用 {config['cores'] - 1} 个工作线程，分流预算 {cpu}，不占动态专家槽。")
            else:
                notes.append(f"已选 CPU 协助，占用上限 {config['cores']} 核，解码每层最多 {cpu} 个专家。实际采用量见请求详情。")
        grants = device_inventory.bind_grants(entry["devices"], devices)
        if grants is None:
            config = rules.unbind_devices(config, notes)
        elif grants != config["gpus"]:
            config["gpus"] = grants
            notes.append("显卡编号已变化，已按物理设备恢复原顺序。")
        draft = config["inference"].get("draft_dir")
        if draft and not Path(draft).is_dir():
            rules.reset_rt(config, notes)
            local_key = None
        offer = None
        if (local_key and entry.get("boost_key") and rules.matmul(config) in rules.BOOST_MODES
                and config["gpus"] and config["weights"] and local_key(config) == entry["boost_key"]):
            offer = dict(name=name, matmul=rules.matmul(config), inference=config["inference"])
            notes.append("已按日用档载入。在部署页可确认恢复保存时的 Boost 并预览。")
        rules.reset_matmul(config, [] if offer else notes)
        return config, notes, offer
