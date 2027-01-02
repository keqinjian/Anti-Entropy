"""Hardware-only Studio calibration. Reading a result never launches a process."""
from copy import deepcopy
import json
import math
from pathlib import Path
import subprocess
import time

if __package__:
    from . import device_inventory
    from . import bunny, local_service, studio_report_origin, studio_runtime as native
    from .studio_bunny import stamp
else:
    import device_inventory
    import bunny
    import local_service
    import studio_report_origin
    import studio_runtime as native
    from studio_bunny import stamp


Error = native.Error
CHANGED = "显卡身份或可见顺序已变化，请重新探测后再标定。"
INVALID = "标定结果与所选显卡或测量参数不符，请检查引擎与标定程序版本。"


def selection(host, devices, config):
    cores = native.integer(config["cores"], "标定物理核", 2, host["physical_cores"])
    ram = native.integer(config["ram_mib"], "RAM")
    pin = native.integer(config["pinned_mib"], "锁页内存", 0, ram)
    reserve = native.integer(config["reserve_mib"], "显存预留", 0)
    grants = config["gpus"]
    if not 1 <= len(grants) <= 4:
        raise Error("invalid_gpu", "请选择 1 到 4 张显卡。")
    inventory = {card["gpu"]: card for card in devices}
    if len(inventory) != len(devices):
        raise Error("device_changed", CHANGED)
    cards = []
    for grant in grants:
        gpu = native.integer(grant["gpu"], "GPU", 0)
        card = inventory.pop(gpu, None)
        if not card or not card.get("pci"):
            raise Error("device_changed", CHANGED)
        cards.append(card)
    try:
        ids = local_service.visible_ids([card["gpu"] for card in cards])
    except ValueError as exc:
        raise Error("device_changed", CHANGED) from exc
    if len(set(ids)) != len(cards) or len({d["pci"] for d in cards}) != len(cards):
        raise Error("device_changed", CHANGED)
    return cards, ",".join(ids), cores, ram, pin, reserve


def device_size(cards, grants, reserve):
    # The probe also allocates a small device sink. Use Bunny's 8 MiB allowance.
    room = min(min(native.integer(g["vram_mib"], "显存上限"), native.gpu_budget_mib(d, reserve))
               for d, g in zip(cards, grants))
    if room < 12:
        raise Error("invalid_budget", "扣除显存预留后，每张卡至少需要 12 MiB 标定空间。")
    return min(128, room - 8)


def invoke(command, env, observer):
    observer.check()
    try:
        if any(local_service.block_reason(p) for p in command[0].parents[:3]):
            raise RuntimeError
        local_service.check_benchmark_host()
    except (OSError, RuntimeError) as exc:
        raise Error("cuda_host", "已暂停 CUDA 标定。请检查 PAUSE-CUDA、UPDATE-SOURCE 关联及进程 CPU 亲和性。"
                                  "若升级来源无法核实，仅在手工确认主机正常及旧安装确实已不存在或已核实来源后，"
                                  "才可手动移走 UPDATE-SOURCE；不要自动清除 PAUSE-CUDA。") from exc
    try:
        with observer.spawn(command, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as child:
            try:
                deadline = time.monotonic() + 30
                while True:
                    observer.check()
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(command, 30)
                    try:
                        output, _ = child.communicate(timeout=min(remaining, 0.25))
                        break
                    except subprocess.TimeoutExpired:
                        continue
                observer.check()
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, command)
                return json.loads(output)
            finally:
                # Kill once if still running; the context manager then reaps the child.
                # This cannot guarantee recovery from a wedged GPU driver.
                if child.poll() is None:
                    child.kill()
    except subprocess.TimeoutExpired as exc:
        observer.check()
        raise Error("timeout", "硬件标定超时，已停止本次探测。") from exc
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        observer.check()
        raise Error("calibration_failed", "无法完成硬件标定，请检查设备可用性和配套的 ae_calibrate。") from exc


def positive(value):
    return type(value) in (int, float) and 0 < value < 1e12 and math.isfinite(value)


def check_rows(rows, cards, size, pin, cpu, *, cached=False):
    if not isinstance(rows, list) or len(rows) != len(cards):
        raise Error("invalid_calibration", INVALID)
    result = []
    for index, (row, card) in enumerate(zip(rows, cards)):
        gpu = card["gpu"]
        if (not isinstance(row, dict) or row.get("sm") != card["sm"] or row.get("device_mib") != size
                or (row.get("gpu") != gpu if cached else row.get("gpu", index) != index)
                or not all(positive(row.get(k)) for k in ("device_gbps", "fp32_tflops"))):
            raise Error("invalid_calibration", INVALID)
        data = dict(gpu=gpu, sm=card["sm"], device_mib=size, device_gbps=row["device_gbps"],
                    fp32_tflops=row["fp32_tflops"])
        if row.keys() & {"copy_gbps", "mapped_gbps", "pinned_mib"}:
            if (not pin or row.get("pinned_mib") != pin or not positive(row.get("copy_gbps"))
                    or not positive(row.get("mapped_gbps"))):
                raise Error("invalid_calibration", INVALID)
            data.update(pinned_mib=pin, copy_gbps=row["copy_gbps"], mapped_gbps=row["mapped_gbps"])
        if "expert_gbps" in row:
            rates = row["expert_gbps"]
            if not cpu or not isinstance(rates, list) or len(rates) != 4 or not all(map(positive, rates)):
                raise Error("invalid_calibration", INVALID)
            data["expert_gbps"] = rates
        result.append(data)
    return result


class Calibration:
    def __init__(self, root: Path, ae: Path):
        self.folder = root / "calibration"
        self.ae = ae.resolve()
        self.probe = bunny.search.probe_path(self.ae)
        self.cache = {}

    @property
    def available(self):
        return self.ae.is_file() and self.probe.is_file()

    def scope(self, host, cards, mask):
        # Hash local identities. Never put PCI IDs, visibility tokens or paths into the report.
        return bunny.digest(dict(format="studio-hardware-v1", engine=stamp(self.ae), probe=stamp(self.probe),
                                 host=[host.get(k) for k in ("physical_cores", "ram_bytes", "cuda", "driver")],
                                 mask=mask, gpus=[d["gpu"] for d in cards],
                                 devices=[device_inventory.card_identity(d) for d in cards]))

    def read(self, host, devices, config):
        try:
            cards, mask, cores, ram, pin, reserve = selection(host, devices, config)
            key = self.scope(host, cards, mask)
            if key not in self.cache:
                self.cache[key] = None
                doc = json.loads((self.folder / f"{key}.json").read_bytes())
                if doc["scope"] != key or doc["gpus"] != [d["gpu"] for d in cards]:
                    return None
                used = native.integer(doc["cores"], "标定物理核", 2, host["physical_cores"])
                size = native.integer(doc["device_mib"], "标定显存", 4, 128)
                locked = native.integer(doc["pinned_mib"], "标定锁页内存", 0, size)
                rows = check_rows(doc["rows"], cards, size, locked, used >= 4, cached=True)
                if not positive(doc["elapsed_ms"]) or not positive(doc["measured_unix"]):
                    return None
                self.cache[key] = dict(source="local", gpus=doc["gpus"], rows=rows, cores=used, device_mib=size,
                                       pinned_mib=locked, elapsed_ms=doc["elapsed_ms"], measured_unix=doc["measured_unix"])
                if isinstance(doc.get("report_binaries"), str):
                    self.cache[key]["report_binaries"] = doc["report_binaries"]
            profile = self.cache[key]
            if not profile:
                return None
            # Deployment caps can shrink after accepting a recommendation. Ignore transient free memory.
            limit = device_size([dict(d, free_bytes=None) for d in cards], config["gpus"], reserve)
            if profile["device_mib"] > limit or profile["pinned_mib"] > pin:
                return None
            result = deepcopy(profile)
            model = config.get("inference", {}).get("model_id")
            if cores != profile["cores"] or ram < 128 or model not in (None, native.QWEN):
                for row in result["rows"]:
                    row.pop("expert_gbps", None)
            return result
        except (Error, OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def measure(self, host, devices, config, observer):
        observer.check()
        if not self.available:
            raise Error("missing_calibration", "未找到与 ae 配套的 ae_calibrate，请检查安装目录。")
        cards, mask, cores, ram, pin, reserve = selection(host, devices, config)
        key = self.scope(host, cards, mask)
        device_size(cards, config["gpus"], reserve)
        env = native.environment(CUDA_VISIBLE_DEVICES=mask, OMP_NUM_THREADS=str(cores))
        report_binaries = studio_report_origin.packaged_fingerprint(self.ae, self.probe)
        started = time.perf_counter()
        # ae_calibrate reports SM only. Bind each remapped ordinal to its PCI identity first.
        command = [self.ae, "devices"]
        for i in range(len(cards)):
            command.extend(["--gpu", str(i)])
        live = invoke(command, env, observer)
        observed = live.get("devices") if isinstance(live, dict) else None
        if (not isinstance(observed, list) or len(observed) != len(cards)
                or live.get("physical_cores") != host["physical_cores"]
                or any(not isinstance(new, dict) or new.get("gpu") != index
                       or type(new.get("free_bytes")) is not int
                       or any(new.get(k) != old.get(k) for k in ("pci", "name", "sm", "vram_bytes"))
                       or not device_inventory.same_live_card(old, new)
                       for index, (old, new) in enumerate(zip(cards, observed)))):
            raise Error("device_changed", CHANGED)
        size = device_size(observed, config["gpus"], reserve)
        if type(live.get("available_bytes")) is not int or live["available_bytes"] < 1 << 20:
            raise Error("invalid_budget", "可用 RAM 不足，请释放主存后再标定。")
        ram = min(ram, live["available_bytes"] >> 20)
        pin = min(size, pin, ram)
        command = [self.probe, str(size), str(pin)]
        cpu = cores >= 4 and ram >= 128
        if cpu:
            # CPU allocations are released before CUDA allocates the pinned transfer buffer.
            command.extend(["q6", str(cores)])
        rows = check_rows(invoke(command, env, observer), cards, size, pin, cpu)
        if key != self.scope(host, cards, mask):
            raise Error("device_changed", CHANGED)
        profile = dict(source="local", gpus=[d["gpu"] for d in cards], rows=rows, cores=cores,
                       device_mib=size, pinned_mib=pin, measured_unix=int(time.time()),
                       elapsed_ms=(time.perf_counter() - started) * 1000)
        if report_binaries is not None and report_binaries == studio_report_origin.packaged_fingerprint(self.ae, self.probe):
            profile["report_binaries"] = report_binaries
        observer.check()
        self.folder.mkdir(parents=True, exist_ok=True)
        bunny.write(self.folder / f"{key}.json", dict(scope=key, **profile))
        self.cache[key] = profile
        return self.read(host, devices, config)
