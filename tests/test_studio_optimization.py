"""One-shot tuning may use an idle service, never replace its policy."""
from threading import RLock
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from tools.studio_optimization import Optimization
from tools.studio_runtime import Error, QWEN


class MaintenanceTest(TestCase):
    def setUp(self):
        clock = patch("tools.studio_optimization.monotonic", return_value=100)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.tune = Optimization("missing/ae")
        self.app = SimpleNamespace(
            plan={"adaptive_mtp": True}, engine_help="try-unload", lock=RLock(),
            caps=dict(bunny_v2=True, quick=True, quick_min_context=8192),
            config=dict(cores=4, max_tokens=1024, goal="balanced", kv_format="f32", context=8192),
            bunny=dict(scope="weights", revision="v2"), observer=SimpleNamespace(cancelled=False),
            requires_restart=lambda service: False, closing=False, service=None, emit=Mock(),
            perform=Mock(return_value={}), load=Mock(), save_observations=Mock())

    def serve(self):
        self.app.service = SimpleNamespace(incarnation="first", control=Mock(return_value=dict(acquired=True)))
        return self.app.service

    def test_iq3_operator_sweep_is_independent_of_whole_model_trials(self):
        self.tune.available = True
        self.app.config["gpus"] = [dict(gpu=0)]
        self.app.caps.update(model_id=QWEN, bunny_v2=True, quick=True)
        self.app.plan.update(variant="iq3_xxs")
        state = self.tune.state(self.app)
        self.assertTrue(state["kernels"])
        self.assertFalse(state["auto"])

    def test_opt_in_on_next_unload_runs_once(self):
        self.assertIsNone(self.tune.take(self.app))
        self.tune.arm(self.app, "idle")
        self.assertIsNone(self.tune.take(self.app))
        service = self.serve()
        self.assertIsNone(self.tune.take(self.app))
        service.incarnation = None
        self.tune.run(self.app, self.tune.take(self.app), {"quick": True})
        self.app.perform.assert_called_once_with("trial", {"quick": True})
        self.app.load.assert_not_called()
        service.control.assert_not_called()
        self.assertIsNone(self.tune.take(self.app))

    def test_defer_active_service_and_restore_after_failed_trial(self):
        service = self.serve()
        self.tune.arm(self.app, "reload")
        self.assertIsNone(self.tune.take(self.app))
        self.clock.return_value += 90
        service.control.return_value = dict(acquired=False, status="ok")
        self.assertTrue(self.tune.run(self.app, self.tune.take(self.app), {})["deferred"])
        self.app.perform.assert_not_called()
        self.assertIsNone(self.tune.take(self.app))
        self.clock.return_value += 15
        service.control.return_value = dict(acquired=True)
        self.app.perform.side_effect = Error("cancelled", "cancelled")
        with self.assertRaises(Error):
            self.tune.run(self.app, self.tune.take(self.app), {})
        service.control.assert_called_with("try-unload")
        self.app.load.assert_called_once_with(service)
        self.assertIsNone(self.tune.take(self.app))

    def test_consent_does_not_follow_restarts_or_revisions(self):
        service = self.serve()
        self.app.engine_help = ""
        with self.assertRaises(Error):
            self.tune.arm(self.app, "reload")
        self.app.engine_help = "try-unload"
        self.tune.arm(self.app, "reload")
        service.incarnation = "second"
        self.clock.return_value += 200
        self.assertIsNone(self.tune.take(self.app))
        self.assertIsNone(self.tune.request)
        self.tune.arm(self.app, "idle")
        service.incarnation = None
        self.app.bunny["revision"] = "v3"
        self.assertIsNone(self.tune.take(self.app))
        self.assertIsNone(self.tune.request)
        service.control.assert_not_called()
