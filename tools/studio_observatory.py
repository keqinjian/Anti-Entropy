"""Public projections are built from scratch. Never export a local Studio snapshot."""
import sys

if __package__:
    from . import observation, community_advice, studio_community, bunny
else:
    import observation
    import community_advice
    import studio_community
    import bunny


def envelope(report):
    observation.validate(report)
    return dict(report=report, metrics=observation.metrics(report),
                id=observation.digest(report), raw=observation.canonical(report))


def project(devices, profile, benchmark=None):
    if not profile["rows"] or not profile.get("cores"):
        return None
    inventory = {d["gpu"]: d for d in devices}
    cards = []
    for gpu, row in zip(profile["gpus"], profile["rows"], strict=True):
        d = inventory[gpu]
        rates = {k: round(row[k], 2) if row.get(k) else None
                 for k in ("device_gbps", "fp32_tflops", "copy_gbps", "mapped_gbps")}
        cards.append(dict(name=observation.gpu_name(d["name"]), sm=d["sm"],
                          vram_mib=round(d["vram_bytes"] / (256 << 20)) * 256, **rates))
    report = dict(format=observation.FORMAT, kind="hardware", engine=observation.ENGINE,
                  platform="windows" if sys.platform == "win32" else "linux",
                  cores=profile["cores"], gpus=cards)
    if benchmark:
        report.update(kind="benchmark", benchmark=benchmark)
    return envelope(report)


class Observatory:
    def __init__(self, root):
        self.catalog = studio_community.Community(root)
        self.path = root / "last-benchmark.json"
        self.reports = dict(hardware=None, benchmark=None)
        try:
            report = observation.loads(self.path.read_text(encoding="utf-8"))
            if report["kind"] == "benchmark":
                self.reports["benchmark"] = envelope(report)
        except (OSError, ValueError):
            pass

    def advice(self, config, devices, rows):
        if self.catalog.records:
            return community_advice.advise(self.catalog.records, config, devices, rows)

    def refresh(self, config, devices, profile):
        try:
            hardware = project(devices, profile)
        except ValueError:
            hardware = None  # A local measurement may fall outside the public protocol.
        self.reports = dict(self.reports, hardware=hardware)
        matched = self.advice(config, devices, profile["rows"]) or {}
        default = "没有符合当前配置的标准记录。" if self.catalog.enabled else "社区经验已关闭"
        self.status = dict(enabled=self.catalog.enabled, count=len(self.catalog.records),
                           matched=matched.get("matched", 0), message=matched.get("message", default))

    def save(self, report):
        bunny.write(self.path, report["report"])
        self.reports = dict(self.reports, benchmark=report)
