"""Generate the synthetic fixture with an explicitly selected historical tools checkout."""
import json
from pathlib import Path
import tempfile

from tools import studio_presets as presets, studio_runtime as native


def generate():
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        model = root / "权重 data"
        model.mkdir()
        first = model / "synthetic-00001-of-00002.gguf"
        first.write_bytes(b"synthetic shard 1")
        (model / "synthetic-00002-of-00002.gguf").write_bytes(b"synthetic shard 2")
        draft = root / "draft local"
        draft.mkdir()
        cards = [dict(gpu=i, name=f"synthetic GPU {name}", pci=f"0{i+1}:00.0",
                      sm=89, vram_bytes=16 << 30) for i, name in enumerate("AB")]
        cfg = dict(native.defaults({}, cards, str(first)), ram_mib=4096, pinned_mib=64,
                   reserve_mib=192, cores=2, context=4096, max_tokens=128)
        store = presets.Presets(root / "state")
        store.save("Bonsai legacy", dict(cfg, gpus=[dict(gpu=0, vram_mib=6144)],
                                          inference=dict(model_id=native.BONSAI27, mtp="auto", lookup=31)),
                   native.BONSAI27, cards)
        store.save("Flash legacy", dict(cfg, gpus=[dict(gpu=1, vram_mib=6144), dict(gpu=0, vram_mib=9216)],
                                         codec_policy="phase", kv_format="adaptive",
                                         inference=dict(model_id=native.FLASH, graph=True, checkpoint_mib=640,
                                                        draft_dir=str(draft), rt_chain=True, ahead=True,
                                                        matmul=native.FLASH_IQ)),
                   native.FLASH, cards, boost_key="synthetic-local-measurement")
        entries = store.read()
        portable = {entry["name"]: entry["portable"] for entry in store.catalog()}
        for entry in entries.values():
            entry["weights_key"] = "${WEIGHTS_KEY}"
            entry["config"]["weights"] = "${WEIGHTS}"
            if "draft_dir" in entry["config"].get("inference", {}):
                entry["config"]["inference"]["draft_dir"] = "${DRAFT_DIR}"
        return dict(deployments=entries, portable=portable)


if __name__ == "__main__":
    print(json.dumps(generate(), ensure_ascii=False, sort_keys=True, indent=2))
