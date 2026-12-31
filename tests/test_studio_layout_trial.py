"""The multi-card placement comparison is transient and requires a live preview."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import studio_layout_trial as trial, studio_partition as partition, studio_runtime as native


class LayoutTrialTest(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(gpus=[dict(gpu=i, vram_mib=16384) for i in range(3)], context=8192, max_tokens=512,
                        inference={}, goal="balanced", codec_policy="baseline", parallel=1)
        self.plan = dict(model_id=native.QWEN, prefill_window=512, mtp_max=2, resident_expert_layers=40,
                         stages=[dict(gpu=0, cold_bytes=0)])

    def test_admission_and_cost_assumptions(self):
        self.assertTrue(partition.eligible(self.cfg, self.plan))
        self.assertTrue(partition.eligible(partition.fixed(self.cfg, [12, 25]), self.plan))
        for bad in (dict(parallel=2), dict(kv_format="adaptive"), dict(goal="decode"), dict(context=2048)):
            self.assertFalse(partition.eligible(self.cfg | bad, self.plan))
        for bad in (dict(prefill_window=256), dict(mtp_max=1), dict(resident_expert_layers=39),
                    dict(stages=[dict(cold_bytes=1024)])):
            self.assertFalse(partition.preserves(self.plan, self.plan | bad))

    def test_compare_marks_changed_outputs_and_never_persists_answers(self):
        app = SimpleNamespace(emit=Mock(), observer=SimpleNamespace(cancelled=False))
        choices = [("base", None), ("fixed", None), ("single", None)]
        runs = [({"title": title}, [("private reply " + answer,)]) for (title, _), answer in zip(choices, "aab")]
        with patch.object(trial, "layouts", return_value=choices), patch.object(trial, "measure", side_effect=runs):
            result = trial.compare(app, self.cfg, [], None)
        self.assertEqual([r["matched"] for r in result["runs"]], [True, True, False])
        self.assertNotIn("private reply", str(result))

    def test_start_failure_closes_only_the_temporary_service(self):
        app = Mock()
        candidate = SimpleNamespace(config=self.cfg)
        with patch.object(native, "Service") as service, patch.object(native, "serve_args") as command:
            service.return_value.start.side_effect = native.Error("startup_failed", "test")
            with self.assertRaises(native.Error):
                trial.measure(app, "base", candidate, [], None)
            self.assertEqual(command.call_args.args[1]["port"], 0)
            service.return_value.close.assert_called_once()
            app.service.close.assert_not_called()
