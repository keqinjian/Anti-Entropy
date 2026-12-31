"""Cost boundaries and assumptions. Forecasts never authorize a strategy."""
from types import SimpleNamespace
import unittest

from tools import bunny, bunny_economy as econ
from tools.studio_bunny import Capture


def trial(horizon, **settings):
    return dict(search="active", max_runs=12, horizon=horizon, reuse=True, **settings)


class EconomicTest(unittest.TestCase):
    def test_daily_then_anchor(self):
        small = trial(2)
        econ.begin(small, dict(loads=2, requests_per_load=3, mean_request_ms=1500, mean_load_ms=7000))
        self.assertEqual(small["economy"]["span"], 1.5)
        self.assertEqual(small["economy"]["deferred"], "daily")
        cli = trial(1)
        econ.begin(cli, {})
        self.assertNotIn("deferred", cli["economy"])
        econ.price(cli, "anchor", 3000, 7000)
        self.assertEqual(cli["economy"]["deferred"], "anchor")
        self.assertEqual(econ.quote(3000, 7000)["tasks_at_ten_percent"], 151)
        self.assertEqual(econ.cadence({}, dict(loads=1, requests_per_load=2))["source"], "resident")

    def test_sunk_cost_and_rounded_reload_count(self):
        a = dict(profile="a", stats=dict(total_ms=10000), startup_s=9)
        b = dict(profile="b", stats=dict(total_ms=9000), startup_s=12)
        r = trial(101, runs=[a,b], load_span=100, elapsed=123)
        econ.begin(r, dict(loads=3, requests_per_load=2))
        self.assertTrue(econ.screen(r, a, b))
        self.assertEqual(r["economy"]["stages"][-1]["cost_ms"], 59000)
        econ.settle(r, dict(failed_pairs=0, tasks=2, mean_saved_ms=1000,
                            baseline=dict(startup_ms=18000), candidate=dict(startup_ms=24000)))
        net = r["economy"]["realized"]
        self.assertEqual((net["loads"],net["net_ms"]), (2,-28000))
        self.assertNotIn("deferred",r["economy"])
        # Once the experiment is done, applying it still saves the owner 95 s.
        self.assertEqual(net["net_ms"] + net["cost_ms"], 95000)
        short = trial(101, runs=[a,b], load_span=1)
        econ.begin(short, {})
        self.assertFalse(econ.screen(short, a, b))
        self.assertEqual(short["stop_reason"], "unprofitable_validation")

    def test_unbounded_search_and_manual_results(self):
        r = trial(None, runs=[dict(profile="base")])
        econ.begin(r, {})
        econ.price(r, "anchor", 10, 50000)
        self.assertNotIn("deferred", r["economy"])
        self.assertEqual(econ.projection(None, None, 4, 7, 4)["payback_tasks"], 3)
        fixed = dict(r, search="fixed")
        del fixed["economy"]
        econ.begin(fixed, {})
        self.assertNotIn("economy", fixed)

    def test_live_quote_is_process_only_and_read_only(self):
        capture = Capture(SimpleNamespace(scope="d"), "v2")
        policy = dict(profile="v2",scope="d")
        row = dict(dict.fromkeys(bunny.usage.COUNTERS,0), requests=2, decode_steps=30, prompt_ms=70,
                   model_first_ms=80, decode_ms=120, loads=1, load_ms=500, initial_first_ms=40, initial_decode_ms=60)
        stats = capture.live(policy, dict(cold_short=row))["live"]
        self.assertEqual(stats["quote"]["trial_ms"], 3200)
        self.assertNotIn("live",policy)
        self.assertFalse(capture.previous)
        self.assertNotIn("live", capture.live(dict(policy, scope="other"), dict(cold_short=row)))
