"""Offline Studio calibration with a synthetic two-card CUDA view."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch

from tools import bunny, studio_bunny, studio_calibration as hardware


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
        self.observer = studio_bunny.Observer(Mock())
        self.popen = self.use(patch.object(hardware.subprocess, "Popen", side_effect=self.fake_popen))

    def use(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def fake_popen(self, command, **kwargs):
        data = dict(self.host, devices=self.visible) if command[0] == self.ae else self.rows
        child = MagicMock()
        child.__enter__.return_value = child
        child.returncode = None
        child.poll.side_effect = lambda: child.returncode

        def communicate(**_):
            child.returncode = 0
            return json.dumps(data).encode(), None

        child.communicate.side_effect = communicate
        return child

    def measure(self):
        return self.cal.measure(self.host, self.cards, self.config, self.observer)

    def test_remaps_selected_cards_and_reuses_smaller_recommendation(self):
        result = self.measure()
        self.assertEqual(result["gpus"], [2, 0])
        self.assertEqual(result["rows"], [dict(row, gpu=i) for row, i in zip(self.rows, (2, 0))])
        self.assertEqual(result["cores"], 8)
        self.assertEqual(self.guard.call_count, 2)
        self.assertEqual([call.args[0] for call in self.popen.call_args_list],
                         [[self.ae, "devices", "--gpu", "0", "--gpu", "1"],
                          [self.cal.probe, "128", "128", "q6", "8"]])
        for call in self.popen.call_args_list:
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
        self.assertEqual(self.popen.call_count, 2)

    def test_packaged_calibration_preserves_local_report_fingerprint(self):
        folder = self.root / "bin"
        folder.mkdir()
        suffix = ".exe" if os.name == "nt" else ""
        self.ae = folder / ("ae" + suffix)
        self.ae.write_bytes(b"engine")
        self.cal = hardware.Calibration(self.root, self.ae)
        self.cal.probe.write_bytes(b"probe")
        with patch.object(hardware.native, "ROOT", self.root):
            result = self.measure()
            fingerprint = hardware.studio_report_origin.packaged_fingerprint(self.ae, self.cal.probe)
            self.assertIsNotNone(fingerprint)
            self.assertEqual(result["report_binaries"], fingerprint)
            record, = self.cal.folder.glob("*.json")
            data = json.loads(record.read_bytes())
            self.assertEqual(data["report_binaries"], fingerprint)
            self.cal = hardware.Calibration(self.root, self.ae)
            self.assertEqual(self.cal.read(self.host, self.cards, self.config), result)
            # A pre-existing calibration remains usable locally, but has no
            # evidence tying its samples to the current package.
            del data["report_binaries"]
            bunny.write(record, data)
            self.cal = hardware.Calibration(self.root, self.ae)
            self.assertNotIn("report_binaries", self.cal.read(self.host, self.cards, self.config))

    def test_live_budget_can_reduce_transfer_and_skip_experts(self):
        self.config.update(cores=2, ram_mib=64, pinned_mib=0)
        self.visible[1]["free_bytes"] = (1024 + 40) << 20
        self.rows = [dict(sm=89, device_mib=32, device_gbps=300, fp32_tflops=8)] * 2
        result = self.measure()
        self.assertEqual(result["device_mib"], 32)
        self.assertEqual(self.popen.call_args.args[0], [self.cal.probe, "32", "0"])

    def test_ambiguous_unmasked_ordinals_never_bind_calibration(self):
        replacement = dict(self.cards[2], pci="replacement")
        for cards in ([replacement, *self.cards], [*self.cards, replacement]):
            with self.assertRaises(hardware.Error) as caught:
                self.cal.measure(self.host, cards, self.config, self.observer)
            self.assertEqual(caught.exception.code, "device_changed")
        self.popen.assert_not_called()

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
        self.assertEqual(self.popen.call_count, 2)

    def test_rejects_invalid_grants_before_launch_and_checks_pci_even_on_equal_sm(self):
        for change in (dict(cores=1), dict(cores=13), dict(gpus=[self.config["gpus"][0]] * 2),
                       dict(gpus=[dict(gpu=0, vram_mib=11)])):
            with self.assertRaises(hardware.Error):
                self.cal.measure(self.host, self.cards, self.config | change, self.observer)
        self.popen.assert_not_called()
        self.visible[0]["pci"] = self.visible[1]["pci"]
        with self.assertRaisesRegex(hardware.Error, "身份"):
            self.measure()
        self.popen.assert_called_once()

    def test_fresh_inventory_cannot_lose_a_known_uuid(self):
        self.cards[2]["uuid"] = "known"
        # Same PCI address, model, architecture and capacity cannot confirm
        # the previously identified device without its known UUID.
        for fresh in ("", "replacement", None):
            with self.subTest(fresh=fresh):
                self.popen.reset_mock()
                if fresh is None:
                    self.visible[0].pop("uuid", None)
                else:
                    self.visible[0]["uuid"] = fresh
                with self.assertRaisesRegex(hardware.Error, "身份"):
                    self.measure()
                self.popen.assert_called_once()
                self.assertFalse(self.cal.folder.exists())
                self.assertIsNone(self.cal.read(self.host, self.cards, self.config))
        self.visible[0]["uuid"] = "known"
        self.assertEqual(self.measure()["gpus"], [2, 0])

    def test_pause_between_processes_and_invalid_samples_do_not_publish(self):
        self.guard.side_effect = [None, RuntimeError("paused")]
        with self.assertRaisesRegex(hardware.Error, "暂停"):
            self.measure()
        self.popen.assert_called_once()
        self.guard.side_effect = None
        self.rows[0]["expert_gbps"][2] = float("nan")
        with self.assertRaisesRegex(hardware.Error, "标定结果"):
            self.measure()
        self.assertIsNone(self.cal.read(self.host, self.cards, self.config))
        self.assertFalse(self.cal.folder.exists())

    def test_cancel_before_launch_and_between_probes(self):
        self.observer.cancel()
        with self.assertRaisesRegex(bunny.BudgetEnd, "cancelled"):
            self.measure()
        self.popen.assert_not_called()

        self.observer = studio_bunny.Observer(Mock())
        # Cancel during the second host guard, after device discovery was successful.
        def guard():
            if self.guard.call_count == 2:
                self.observer.cancel()

        self.guard.side_effect = guard
        with self.assertRaisesRegex(bunny.BudgetEnd, "cancelled"):
            self.measure()
        self.popen.assert_called_once()
        self.assertFalse(self.cal.folder.exists())

    def test_cancel_while_probe_running_kills_and_reaps(self):
        child = self.fake_popen([self.ae])

        def interrupted(**_):
            self.observer.cancel()
            raise subprocess.TimeoutExpired([self.ae], 0.25)

        child.communicate.side_effect = interrupted
        self.popen.side_effect = None
        self.popen.return_value = child
        with self.assertRaisesRegex(bunny.BudgetEnd, "cancelled"):
            self.measure()
        self.popen.assert_called_once()
        child.terminate.assert_called_once()
        child.kill.assert_called_once()
        child.__exit__.assert_called_once()
        self.assertFalse(self.cal.folder.exists())

    def test_timeout_reaps_probe_and_refuses_next_launch(self):
        child = self.fake_popen([self.ae])
        child.communicate.side_effect = subprocess.TimeoutExpired([self.ae], 0.25)
        self.popen.side_effect = None
        self.popen.return_value = child
        with patch.object(hardware.time, "monotonic", side_effect=[0, 0, 31]):
            with self.assertRaisesRegex(hardware.Error, "超时"):
                self.measure()
        self.popen.assert_called_once()
        child.kill.assert_called_once()
        child.__exit__.assert_called_once()
        self.assertFalse(self.cal.folder.exists())


class CalibrationProcessTest(unittest.TestCase):
    def test_cancel_real_child_without_gpu(self):
        observer = studio_bunny.Observer(Mock())
        spawn = observer.spawn
        started = threading.Event()
        outcome = []

        def launch(*args, **kwargs):
            child = spawn(*args, **kwargs)
            started.set()
            return child

        def invoke():
            try:
                hardware.invoke([Path(sys.executable), "-c", "import time; time.sleep(60)"], os.environ.copy(), observer)
            except Exception as exc:
                outcome.append(exc)

        with patch.object(observer, "spawn", side_effect=launch), patch.object(hardware.local_service, "check_benchmark_host"):
            worker = threading.Thread(target=invoke)
            worker.start()
            try:
                self.assertTrue(started.wait(5))
                observer.cancel()
                worker.join(5)
                self.assertFalse(worker.is_alive())
                self.assertEqual(len(outcome), 1)
                self.assertIsInstance(outcome[0], bunny.BudgetEnd)
                self.assertIsNotNone(observer.child.poll())
            finally:
                if worker.is_alive() and observer.child is not None:
                    observer.child.kill()
                worker.join(5)
