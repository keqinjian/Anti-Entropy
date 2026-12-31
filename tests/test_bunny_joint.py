"""Native allocation snapshots and synthetic screening rows. No inference."""
import unittest
from types import SimpleNamespace

from tools import bunny, bunny_model, bunny_policy, bunny_recipe, bunny_search, bunny_service


MIB = 1 << 20


def streamed():
    return dict(model_id="qwen4-35b-a3b", parallel=1, graph=False, matmul="strict", sgemm=True,
                bunny_recipe={}, bunny_profile="v2", codec_policy="baseline", prefill_window=1024, lookup_max=0,
                kv_format="f32", kv_layers=10, kv_fp16_layers=0, kv_i8_layers=0, kv_risk=0,
                kv_bytes=1280*MIB, kv_f32_bytes=1280*MIB, projection_cache_bytes=0,
                expert_cache_slots=9948, decode_extra_slots=52, resident_expert_layers=0,
                max_expert_h2d_per_step=825753600, expert_cache_bytes=9948*2580480,
                expert_full_bytes=10240*2580480, vram_bytes=30199*MIB,
                stages=[dict(gpu=0, begin=0, end=40, bytes=30199*MIB, kv_loan_slots=520)])


def screen(base, **plans):
    row = dict(profile="v2", case=0, plan=base, seconds=20, startup_s=8, stats=dict(total_ms=12000),
               turns=[dict(new_tokens=26778, prompt_ms=9500, decode_ms=1000),
                      dict(new_tokens=120, prompt_ms=500, decode_ms=1000)],
               activity=dict(expert_h2d_bytes=25 << 30, expert_prefill_bytes=24 << 30))
    return dict(scope=dict(limits=dict(vram_mib=30200)), max_runs=6, reuse=True, search="active",
                plans=dict(v2=base, **plans), baseline=dict(profile="v2"), goal="complete", runs=[row])


class JointTest(unittest.TestCase):
    def test_capacity_control_requires_explicit_grant_and_graph_shortage(self):
        def fail(_):
            raise RuntimeError("no feasible strategy: Flash graph needs permanent slots for all 512 experts per layer")
        session = SimpleNamespace(scope={}, plan=fail)
        self.assertEqual(bunny.initial_control(session, bunny.V2_START), bunny.V2_START)
        session.scope["requested_kv_format"] = "adaptive"
        control = bunny.initial_control(session, bunny.V2_START)
        self.assertEqual(control["profile"], "v2:kv=adaptive")
        self.assertTrue(control["fp32_control_unavailable"])
        def invalid(_):
            raise RuntimeError("bad model")
        session.plan = invalid
        with self.assertRaisesRegex(RuntimeError, "bad model"):
            bunny.initial_control(session, bunny.V2_START)

    def test_owner_grant_keeps_the_f32_control(self):
        base = streamed()
        base["bunny"] = dict(format="bunny-service-v2", model_id=base["model_id"],
                             matmul="strict", requested_matmul="strict")
        actions = base["bunny_capabilities"] = dict(window=[512, 1024, 2048], cache=["auto"],
                                                   mtp=["2"], lookup=[0], sgemm=["on"])
        args = SimpleNamespace(matmul="strict", session=False, workflow=False, kv_format="f32")
        self.assertEqual(bunny_service.check_recipe(base, args), "strict")
        self.assertFalse(any("kv=" in n for n in bunny_recipe.propose(base, "complete", None, "")))
        actions["kv"] = ["f32", "fit-i8"]
        with self.assertRaisesRegex(RuntimeError, "operator grant"):
            bunny_service.check_recipe(base, args)
        args.kv_format = base["bunny"]["requested_kv_format"] = "fit-i8"
        self.assertEqual(bunny_service.check_recipe(base, args), "strict")
        names = bunny_recipe.propose(base, "complete", None, "")
        self.assertIn("v2:kv=fit-i8", names)
        self.assertIn("v2:kv=fit-i8,lookup=0,mtp=2,window=1024", names)
        self.assertIn("v2:cache=auto,kv=fit-i8,sgemm=on,window=2048", names)
        self.assertLessEqual(len(names), bunny_recipe.MAX_CANDIDATES)
        with self.assertRaises(ValueError):
            bunny_recipe.validate(dict(kv="prefix8"), actions)
        with self.assertRaisesRegex(RuntimeError, "KV storage"):
            bunny_service.check_recipe(dict(base, kv_format="mixed", kv_i8_layers=3), args)
        self.assertEqual(bunny_recipe.describe(base)["runtime"]["expert_full_bytes"], 10240*2580480)

    def test_fixed_rt_depths_have_a_packed_control(self):
        base = dict(streamed(), mtp_max=1, max_expert_h2d_per_step=0,
                    bunny_capabilities=dict(window=[1024], mtp=["1","2"], codec=["phase"],
                                            kv=["f32","adaptive"]))
        names = bunny_recipe.propose(base, "complete", None, "context")
        self.assertIn("v2:codec=phase,mtp=1", names)
        self.assertIn("v2:codec=phase,mtp=2", names)
        self.assertIn("v2:codec=phase,kv=adaptive,mtp=2", names)

    def test_capacity_control_proposes_neighbours_with_the_granted_kv(self):
        base = dict(streamed(), mtp_max=1, flash_turn_cache=True, prefill_window=4096,
                    stages=[dict(gpu=0, end=26), dict(gpu=1, end=48)],
                    bunny_capabilities=dict(window=[512, 1024, 2048, 4096, 8192], split=range(2, 48),
                                            mtp=["1", "2"], codec=["phase"], kv=["f32", "adaptive"]))
        args = SimpleNamespace(v2=True, service=True, goal="complete", proposal=None)
        session = SimpleNamespace(a=args, scope=dict(requested_kv_format="adaptive"),
                                  plan=lambda name: dict(base, resolved=name))
        plans, _ = bunny.candidates(session, "v2:kv=adaptive", fp32_unavailable=True)
        self.assertTrue(all("kv=adaptive" in name for name in plans))
        self.assertIn("v2:codec=phase,kv=adaptive,mtp=2", plans)
        self.assertIn("v2:codec=phase,kv=adaptive,mtp=1,window=2048", plans)
        self.assertIn("v2:codec=phase,kv=adaptive,mtp=2,split=27,window=2048", plans)
        self.assertLessEqual(len(plans) - 1, bunny_recipe.MAX_CANDIDATES)
        control, _ = bunny.candidates(session, "v2")
        self.assertIn("v2:codec=phase,mtp=2", control)

    def test_flash_pipeline_keeps_the_turn_cut(self):
        plan = dict(prefill_window=4096, stages=[dict(sm=89, iq_prefill=True, end=26), dict(sm=70)])
        turn = dict(new_tokens=8689, cached_tokens=0)
        self.assertEqual(bunny_model._flash_grid(plan, turn)[2], [1536, 2560, 4096, 256, 241])
        self.assertEqual(bunny_model._flash_grid(plan, dict(turn, cached_tokens=1))[2], [4096, 4096, 256, 241])

    def test_flash_waves_price_the_slow_stage_and_serial_continuation_separately(self):
        base = dict(streamed(), graph=True, flash_turn_cache=True, prefill_buffer_bytes=1 << 20,
                    bunny=dict(sm=89, helper=dict(sm=70)), prefill_window=2048, flash_prefill_split=0,
                    resident_expert_layers=48, expert_cache_bytes=10240*2580480, max_expert_h2d_per_step=0,
                    stages=[dict(gpu=0, begin=0, end=24), dict(gpu=1, begin=24, end=48)])
        moved = dict(base, stages=[dict(gpu=0, begin=0, end=25), dict(gpu=1, begin=25, end=48)])
        r = screen(base, small=dict(base, prefill_window=1024), moved=moved,
                   mirror=dict(moved, flash_prefill_split=23))
        first = dict(new_tokens=4096, cached_tokens=0, prompt_ms=500, prefill_step=2048,
                     prefill_chunks=[[2048, 2]], prefill_stage_ms=[200, 400])
        follow = dict(new_tokens=512, cached_tokens=4200, prompt_ms=90, prefill_step=2048,
                      prefill_chunks=[[512, 1]], prefill_stage_ms=[40, 50])
        row = r["runs"][0]
        row.update(turns=[first, follow], stats=dict(total_ms=1000))
        scores = bunny_model.rank(r)
        # Two 100/200 ms tiles take 500 ms. Four 60/100 ms tiles take 460 ms.
        self.assertEqual(scores["small"]["flash_tiles"]["cold_saved_ms"], 40)
        self.assertEqual(scores["small"]["predicted_ms"], 960)
        self.assertAlmostEqual(scores["moved"]["flash_tiles"]["cold_saved_ms"], 12.5)
        self.assertGreater(bunny_model.rank(dict(r, goal="prefill"))["mirror"]["estimated_gain"], 0)
        self.assertLess(bunny_model.rank(dict(r, goal="ttft"))["mirror"]["estimated_gain"], 0)
        del first["prefill_stage_ms"]
        self.assertNotIn("flash_tiles", bunny_model.rank(r)["small"])

    def test_residency_and_budget_drive_preview_and_active_search(self):
        base = streamed()
        full = dict(base, kv_format="mixed", kv_bytes=556*MIB, kv_fp16_layers=7, kv_i8_layers=3, kv_risk=1.1,
                    graph=True, expert_cache_slots=0, decode_extra_slots=0, resident_expert_layers=40,
                    expert_cache_bytes=base["expert_full_bytes"], max_expert_h2d_per_step=0,
                    stages=[dict(base["stages"][0], kv_loan_slots=0)])
        r = screen(base, wide=dict(base, prefill_window=2048), full=full)
        order = bunny_policy.schedule(r, 26778, explicit=False, available=180)
        self.assertEqual(order, ["v2", "full"])
        budget = r["selection"]["profiles"]["full"]["allocation"]
        self.assertEqual(budget["residency_change"], 1)
        self.assertEqual(budget["expert_gap_bytes"], 0)
        self.assertEqual(budget["kv_saved_vs_f32_bytes"], 724*MIB)
        self.assertEqual(budget["grant_remaining_bytes"], [MIB])
        self.assertEqual(bunny_search.select(r, {}, 180), "full")
        e = r["experiments"][-1]["estimates"]["full"]
        self.assertGreater(e["allocation"]["prior_saved_ms"]["residency"], 0)
        self.assertGreater(e["estimated_gain"], .1)
        self.assertIsNone(bunny_search.select(r, {}, 50))
        self.assertEqual(r["stop_reason"], "reserve_holdouts")

    def test_permanent_slots_cannot_also_be_counted_as_kv_loans(self):
        base = streamed()
        half = dict(base, kv_format="f16", kv_fp16_layers=10, kv_bytes=640*MIB,
                    expert_cache_slots=10208, expert_cache_bytes=10208*2580480,
                    stages=[dict(base["stages"][0], kv_loan_slots=260)])
        e = bunny_model.rank(screen(base, half=half))["half"]
        self.assertEqual(e["allocation"]["permanent_slot_delta"], 260)
        self.assertEqual(e["allocation"]["empty_decode_slot_delta"], 0)
        self.assertEqual(e["estimated_gain"], 0)

    def test_second_probe_compares_projection_with_restored_mtp(self):
        base = dict(streamed(), graph=True, mtp_max=0, expert_cache_slots=0, decode_extra_slots=0,
                    expert_cache_bytes=10240*2580480, resident_expert_layers=40, max_expert_h2d_per_step=0,
                    kv_prefix_tokens=0, stages=[dict(gpu=0, begin=0, end=40, bytes=29863*MIB)])
        cached = dict(base, projection_cache_bytes=349175808)
        wide = dict(base, prefill_window=2048, projection_cache_bytes=205520896)
        mixed = dict(base, kv_format="mixed", kv_fp16_layers=6, kv_i8_layers=4, kv_prefix_tokens=2048,
                     kv_bytes=528*MIB, kv_risk=1.18, mtp_max=2, adaptive_mtp=True, lookup_max=7)
        r = screen(base, cached=cached, wide=wide, mixed=mixed)
        r["max_runs"] = 7
        self.assertEqual(bunny_policy.schedule(r, None, explicit=False, available=240), ["v2", "cached", "mixed"])
        self.assertEqual(bunny_recipe.describe(dict(mixed, bunny_capabilities={}))["runtime"]["kv_prefix_tokens"], 2048)
        self.assertEqual(bunny_policy.order(r, explicit=True), ["cached", "wide", "mixed"])
        self.assertEqual(bunny_policy.order(dict(r, goal="prefill"))[:2], ["cached", "wide"])

        anchor = r["runs"][0]
        anchor["turns"] = [dict(new_tokens=2158, prompt_ms=10000, decode_ms=2000)]
        r["runs"].append(dict(anchor, profile="wide", plan=wide))
        r["decision"] = dict(screening=dict(wide=dict(matched=True, score=1., regression=False)))
        estimates = bunny_model.rank(r)
        self.assertEqual(bunny_model.order(estimates)[0], "mixed")
        self.assertLess(estimates["mixed"]["priority"], estimates["cached"]["priority"])
        allocation = estimates["mixed"]["allocation"]
        self.assertEqual((allocation["kv_prefix_tokens"], allocation["mtp_delta"]), (2048, 2))
        self.assertNotIn("complementary", bunny_model.rank(dict(r, goal="prefill"))["mixed"])

    def test_flash_projection_panels_can_outweigh_the_larger_window(self):
        base = dict(streamed(), model_id="qwen3.8-flash-next-q8g", kv_layers=12, kv_format="i8", kv_i8_layers=12,
                    prefill_window=8192, projection_cache_bytes=1245184000, vram_bytes=62272001280,
                    graph=True, resident_expert_layers=48, max_expert_h2d_per_step=0, ssd_backing_bytes=79 << 30,
                    expert_cache_bytes=79 << 30, expert_full_bytes=79 << 30,
                    stages=[dict(gpu=0, begin=0, end=26), dict(gpu=1, begin=26, end=48)])
        small = dict(base, prefill_window=4096, projection_cache_bytes=3119513600)
        self.assertTrue(bunny_policy.resident(small))
        self.assertFalse(bunny_policy.resident(dict(small, expert_cache_bytes=78 << 30)))
        e = bunny_model.rank(screen(base, small=small))["small"]
        prior = e["allocation"]["prior_saved_ms"]
        self.assertLess(prior["window"], 0)
        self.assertGreater(prior["projection"], -prior["window"])
        self.assertGreater(e["estimated_gain"], 0)
