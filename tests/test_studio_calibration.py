"""Offline Studio calibration with a synthetic two-card CUDA view."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import studio_calibration as hardware


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.ae = self.root / "ae.exe"
        self.ae.touch()
        self.cal = hardware.Calibration(self.root, self.ae)
        self.cal.probe.touch()
        self.host = dict(physical_cores=12, ram_bytes=64 << 30, available_bytes=32 << 30)
        self.cards = [dict(gpu=i, name="GPU", pci=f"PRIVATE-{i}", sm=89,
                           vram_bytes=16 << 30, free_bytes=None) for i in range(3)]
        self.config = dict(gpus=[dict(gpu=i, vram_mib=14336) for i in (2, 0)],
                           cores=8, ram_mib=16384, pinned_mib=256, reserve_mib=1024)
        self.visible = [dict(self.cards[i], gpu=j, free_bytes=12 << 30) for j, i in enumerate((2, 0))]
        self.rows = [dict(sm=89, device_mib=128, device_gbps=gbps, fp32_tflops=20,
                          pinned_mib=128, copy_gbps=18, mapped_gbps=15, expert_gbps=[9, 7, 6, 4])
                     for gbps in (750, 600)]
        self.use(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-A,GPU-B,GPU-C", AE_API_KEY="PRIVATE"))
        self.guard = self.use(patch.object(hardware.local_service, "check_benchmark_host"))
        self.run = self.use(patch.object(hardware.subprocess, "run", side_effect=self.fake_run))

    def use(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def fake_run(self, command, **kwargs):
        data = dict(self.host, devices=self.visible) if command[0] == self.ae else self.rows
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(data).encode())

    def measure(self):
        return self.cal.measure(self.host, self.cards, self.config)

    def test_remaps_selected_cards_and_reuses_smaller_recommendation(self):
        result = self.measure()
        self.assertEqual(result["gpus"], [2, 0])
        self.assertEqual(result["rows"], [dict(row, gpu=i) for row, i in zip(self.rows, (2, 0))])
        self.assertEqual(result["cores"], 8)
        self.assertEqual(self.guard.call_count, 2)
        self.assertEqual([call.args[0] for call in self.run.call_args_list],
                         [[self.ae, "devices", "--gpu", "0", "--gpu", "1"],
                          [self.cal.probe, "128", "128", "q6", "8"]])
        for call in self.run.call_args_list:
            env = call.kwargs["env"]
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-C,GPU-A")
            self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
            self.assertNotIn("AE_API_KEY", env)
        record, = self.cal.folder.glob("*.json")
        self.assertNotIn("PRIVATE", record.read_text(encoding="utf-8"))
        self.cal = hardware.Calibration(self.root, self.ae)
        cfg = dict(self.config, ram_mib=4096, pinned_mib=128, gpus=[dict(g, vram_mib=512) for g in self.config["gpus"]])
        self.assertEqual(self.cal.read(self.host, self.cards, cfg), result)
        with patch.object(Path, "read_bytes", side_effect=AssertionError("snapshot reopened cache")):
            for change in (dict(cores=4), dict(inference={"model_id": hardware.native.FLASH})):
                copy = self.cal.read(self.host, self.cards, cfg | change)
                self.assertNotIn("expert_gbps", copy["rows"][0])
            self.assertEqual(self.cal.read(self.host, self.cards, self.config), result)
        self.assertEqual(self.run.call_count, 2)

    def test_live_budget_can_reduce_transfer_and_skip_experts(self):
        self.config.update(cores=2, ram_mib=64, pinned_mib=0)
        self.visible[1]["free_bytes"] = (1024 + 40) << 20
        self.rows = [dict(sm=89, device_mib=32, device_gbps=300, fp32_tflops=8)] * 2
        result = self.measure()
        self.assertEqual(result["device_mib"], 32)
        self.assertEqual(self.run.call_args.args[0], [self.cal.probe, "32", "0"])

    def test_card_or_budget_changes_never_relabel_previous_samples(self):
        self.measure()
        other = deepcopy(self.cards)
        other[2]["pci"] = "replacement"
        self.assertIsNone(self.cal.read(self.host, other, self.config))
        for change in (dict(gpus=self.config["gpus"][::-1]), dict(pinned_mib=32)):
            self.assertIsNone(self.cal.read(self.host, self.cards, self.config | change))
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="GPU-C,GPU-B,GPU-A"):
            self.assertIsNone(self.cal.read(self.host, self.cards, self.config))
        self.cal.probe.write_bytes(b"new")
        self.assertIsNone(self.cal.read(self.host, self.cards, self.config))
        self.assertEqual(self.run.call_count, 2)

    def test_rejects_invalid_grants_before_launch_and_checks_pci_even_on_equal_sm(self):
        for change in (dict(cores=1), dict(cores=13), dict(gpus=[self.config["gpus"][0]] * 2),
                       dict(gpus=[dict(gpu=0, vram_mib=11)])):
            with self.assertRaises(hardware.Error):
                self.cal.measure(self.host, self.cards, self.config | change)
        self.run.assert_not_called()
        self.visible[0]["pci"] = self.visible[1]["pci"]
        with self.assertRaisesRegex(hardware.Error, "身份"):
            self.measure()
        self.run.assert_called_once()

    def test_pause_between_processes_and_invalid_samples_do_not_publish(self):
        self.guard.side_effect = [None, RuntimeError("paused")]
        with self.assertRaisesRegex(hardware.Error, "暂停"):
            self.measure()
        self.run.assert_called_once()
        self.guard.side_effect = None
        self.rows[0]["expert_gbps"][2] = float("nan")
        with self.assertRaisesRegex(hardware.Error, "标定结果"):
            self.measure()
        self.assertIsNone(self.cal.read(self.host, self.cards, self.config))
        self.assertFalse(self.cal.folder.exists())
