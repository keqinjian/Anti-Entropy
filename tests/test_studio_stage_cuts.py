"""Offline Studio checks for fixed Qwen4 layer placement."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import studio_presets, studio_runtime as native


HOST = dict(physical_cores=8)
CARDS = [dict(gpu=i, name="GPU", pci=f"0{i}:00.0", sm=89, vram_bytes=32 << 30) for i in range(4)]
GRANTS = [dict(gpu=i, vram_mib=24576) for i in (3, 1, 0, 2)]


def config(cuts):
    return dict(native.defaults(HOST, CARDS, str(Path(__file__).resolve().parent)), gpus=GRANTS[:len(cuts)+1],
                inference=dict(model_id=native.QWEN, stage_cuts=cuts))


def plan(cuts):
    bounds = [0, *cuts, 40]
    stages = [dict(gpu=g["gpu"], begin=a, end=b, bytes=12 << 30) for g, a, b in zip(GRANTS, bounds, bounds[1:])]
    return dict(model_id=native.QWEN, stages=stages, vram_bytes=sum(s["bytes"] for s in stages),
                resident_expert_layers=40, adaptive_mtp=False, mtp_max=0, lookup_max=0)


class StageCutsTest(unittest.TestCase):
    def test_preview_and_serve_keep_gpu_and_cut_order(self):
        for cuts in ([20], [14, 27], [2, 17, 39]):
            cfg = native.configuration(config(cuts), HOST, CARDS)
            cmd = native.serve_args("ae", cfg)
            self.assertEqual([cmd[i+1] for i, arg in enumerate(cmd) if arg == "--stage-cut"], list(map(str, cuts)))
            self.assertEqual([int(cmd[i+1]) for i, arg in enumerate(cmd) if arg == "--gpu"],
                             [g["gpu"] for g in cfg["gpus"]])
            self.assertFalse({"--prefill-helper", "--prefill-cut", "--split"} & set(cmd))
            with patch.object(native, "run", return_value=SimpleNamespace(stderr=json.dumps(plan(cuts)))) as run:
                native.check_inference(cfg, native.preview(cmd))
                run.assert_called_once_with([*cmd, "--plan"])
            self.assertIsNone(native.bunny_owner_options(cfg))
        self.assertNotIn("--stage-cut", native.serve_args("ae", dict(cfg, inference={})))

    def test_invalid_cuts_do_not_fall_back_to_automatic(self):
        raw = config([14, 27])
        for cuts in (None, [], "14,27", [1, 27], [14, 40], [14, 14], [27, 14], [14], [14, 20, 27],
                     [True, 27], [14.0, 27], ["14", 27], [14, None], [2, 3, 4, 5]):
            with self.subTest(cuts=cuts), self.assertRaises(native.Error):
                native.configuration(dict(raw, inference=dict(raw["inference"], stage_cuts=cuts)), HOST, CARDS)
        for extra in (dict(prefill_helper=True), dict(cuts=[10, 20]), dict(split=14), dict(replica_lanes=2),
                      dict(wide_cache=True), dict(matmul="staged"), dict(model_id=native.BONSAI27)):
            with self.subTest(extra=extra), self.assertRaises(native.Error):
                native.configuration(dict(raw, inference={**raw["inference"], **extra}), HOST, CARDS)

    def test_refuse_wrong_runtime_placement_and_cost(self):
        cfg = native.configuration(config([14, 27]), HOST, CARDS)
        expected = plan([14, 27])
        a, b, c = expected["stages"]
        for change in (dict(stages=[b, a, c]), dict(stages=[a, c]), dict(stages=[a, dict(b, begin=15), c]),
                       dict(stages=[a, b, dict(c, end=39)]), dict(prefill_helper=dict(gpu=0)),
                       dict(vram_bytes=0), dict(resident_expert_layers=39), plan([13, 27]),
                       dict(stages=[dict(a, bytes=25 << 30), b, c], vram_bytes=49 << 30)):
            with self.subTest(change=change), self.assertRaises(native.Error):
                native.check_inference(cfg, dict(expected, **change))

    def test_local_preset_tracks_physical_devices(self):
        with tempfile.TemporaryDirectory() as folder:
            store = studio_presets.Presets(Path(folder) / "presets")
            model = Path(folder) / "model.gguf"
            model.touch()
            cfg = dict(config([20]), weights=str(model))
            cfg["inference"]["mtp"] = "2"
            store.save("split", cfg, native.QWEN, CARDS)
            portable = store.catalog()[0]["portable"]
            self.assertNotIn("stage_cuts", portable["inference"])
            with self.assertRaises(native.Error):
                studio_presets.migrate(dict(portable, inference=cfg["inference"]))
            restored, _ = store.load("split", [dict(d, gpu=3-d["gpu"]) for d in CARDS])
            self.assertEqual([g["gpu"] for g in restored["gpus"]], [0, 2])
            self.assertEqual(restored["inference"]["stage_cuts"], [20])
            changed, notes = store.load("split", CARDS[:-1])
            self.assertNotIn("stage_cuts", changed["inference"])
            self.assertEqual(changed["inference"]["mtp"], "2")
            self.assertIn("已清除固定分层", "".join(notes))

    def test_hardware_only_validation_keeps_resource_checks(self):
        raw = config([20])
        del raw["weights"]
        for source in (raw, dict(raw, weights=""), dict(raw, weights="not-a-model")):
            self.assertEqual(native.configuration(source, HOST, CARDS, require_weights=False)["gpus"], GRANTS[:2])
            with self.assertRaises(native.Error):
                native.configuration(source, HOST, CARDS)
        for change in (dict(cores=9), dict(gpus=[GRANTS[0]] * 2), dict(gpus=GRANTS[:1])):
            with self.assertRaises(native.Error):
                native.configuration(dict(raw, **change), HOST, CARDS, require_weights=False)
