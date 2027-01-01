"""No CUDA calls, models, network or actual process launches."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import field_bench as field


def sample(cap, kind, ms):
    rows = {}
    for name in (*field.view.TURNS, "select"):
        engine = dict(input_tokens=60, cached_tokens=0, max_tokens=1024, output_tokens=5, reason="stop",
                      reasoning_tokens=0, reasoning_effort="off", prompt_ms=10, decode_ms=20)
        rows[name] = dict(input_sha256=name, output_sha256="answer", engine=engine, total_ms=ms,
                          new_tokens=60, finish="stop", first_ms=15)
    rows["select"].update(grade="pass", fields_correct=3)
    plan = dict(model_id=field.native.QWEN, context_per_lane=16384, parallel=1, matmul="strict", kv_format="f32",
                stages=[dict(gpu=0, bytes=6 << 30)], codec_policy="baseline", vram_bytes=6 << 30,
                mtp_max=0, lookup_max=0, adaptive_mtp=False)
    return dict(format=field.FORMAT, batch="one", limits=dict(cores=4), devices=[dict(gpu=0)], records=rows,
                model=field.native.QWEN, scenario="six", weights=[dict(bytes=64, sampled_sha256="part")],
                exe_sha256="ae", plan=plan, startup_s=1, recipe=kind, load_id=f"{cap}-{kind}", vram_mib=cap)


class FieldBench(unittest.TestCase):
    def test_only_equivalent_loads_under_same_ceilings_compete(self):
        runs = [sample(8192, "fast", 50), sample(10240, "fast", 60), sample(10240, "mtp2", 40)]
        first, second = field.comparisons(runs)
        self.assertIsNone(first["gap_pct"])
        self.assertEqual(second["best"], 3)
        self.assertAlmostEqual(second["gap_pct"], 50)
        self.assertAlmostEqual(second["deltas"][second["previous"]]["wall_pct"], 20)
        runs[2]["plan"]["matmul"] = "guarded"
        runs[0]["limits"]["cores"] = 8
        self.assertTrue(all(r["best"] is None for r in field.comparisons(runs)))

    def test_different_outputs_still_show_rates(self):
        one, two = sample(8192, "fast", 50), sample(8192, "baseline", 40)
        two["records"]["review1"].update(output_sha256="different", total_ms=57)
        two["records"]["review1"]["engine"].update(output_tokens=8, decode_ms=45, prompt_ms=5)
        two["records"]["follow1"]["input_sha256"] = "new-history"
        diff = field.compare(one, two)
        self.assertIsNone(diff["wall_pct"])
        self.assertAlmostEqual(diff["length_s"] + diff["rate_s"], -.025)
        self.assertEqual(next(field.comparisons([one, two]))["fastest"], 2)
        with redirect_stdout(StringIO()) as out:
            field.report([one, two], pair=True)
        self.assertIn("generated +3", out.getvalue())
        with self.assertRaises(ValueError):
            field.report([one, dict(two, scenario="other")], pair=True)
        with self.assertRaisesRegex(ValueError, "quantization"):
            field.report([dict(one, variant="iq3_xxs"), dict(two, variant="q6_k_xl")], pair=True)
        with self.assertRaisesRegex(ValueError, "weight samples"):
            field.report([one, dict(two, weights=[])], pair=True)
        del two["records"]["review2"]["input_sha256"]
        self.assertIsNone(field.compare(one, two)["fresh_pct"])
        one["records"]["review1"]["new_tokens"] -= 1
        with self.assertRaises(ValueError):
            field.compare(one, two)

    def test_legacy_ceiling_requires_bound_flags(self):
        data = dict(recipe="q4-mapped-12", devices=[dict(gpu=0)])
        self.assertIsNone(field.label(data)[1])
        context, flags = field.bench.RECIPES[data["recipe"]]
        data["settings_sha256"] = field.bench.wf.digest([0, context, flags.split() + ["--max-tokens", "1024"]])
        self.assertEqual(field.label(data)[1], 12288)
        data["recipe"] = "q4-mapped-24"
        self.assertIsNone(field.label(data)[1])

    def test_cross_quant_splits_elapsed_time_and_depth_without_ranking(self):
        a = dict(sample(8192, "fast", 50), variant="q6_k_xl")
        b = dict(sample(8192, "fast", 50), variant="iq3_xxs", weights=[dict(bytes=48, sampled_sha256="second")])
        for run in (a, b):
            for name in field.view.TURNS:
                run["records"][name]["engine"].update(verified_batches=2, proposed=3, accepted=2,
                                                       prefill_dense_rows=dict(fp32=6, f16=18))
        b["records"]["review1"].update(output_sha256="changed", total_ms=83)
        b["records"]["review1"]["engine"].update(output_tokens=7, prompt_ms=18, decode_ms=42,
                                                verified_batches=3, proposed=6, accepted=3)
        b["records"]["follow1"]["input_sha256"] = "new-history"
        delta = field.quant_deltas(a, b, field.view.differences(a, b))
        d = delta["six"]
        self.assertEqual(delta["follow"]["wall"], 0)
        self.assertEqual((d["wall"], d["prompt"], d["length"], d["rate"], d["other"]), (33, 8, 12, 10, 3))
        self.assertAlmostEqual(sum(d[k] for k in ("batch", "acceptance", "depth", "remainder")), d["rate"])
        self.assertGreater(d["acceptance"], 0)
        self.assertLess(d["depth"], 0)
        with redirect_stdout(StringIO()) as out:
            field.report([a, b], cross_quant=True)
        self.assertIn("1/3 follow-up histories", out.getvalue())
        self.assertIn("f16 75.0%", out.getvalue())
        self.assertNotIn("best measured", out.getvalue())
        with self.assertRaisesRegex(ValueError, "quantization"):
            field.report([a, b], pair=True)
        with self.assertRaisesRegex(ValueError, "weight samples"):
            field.report([a, dict(b, weights=a["weights"])], cross_quant=True)
        with self.assertRaisesRegex(ValueError, "same GPUs"):
            field.report([a, dict(b, devices=[dict(gpu=1)])], cross_quant=True)
        del a["records"]["follow2"]["engine"]["accepted"]
        self.assertNotIn("acceptance", field.quant_deltas(a, b, field.view.differences(a, b))["six"])
        b["records"]["review2"]["input_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "initial prompts"):
            field.report([a, b], cross_quant=True)

    def test_engine_comparison_separates_output_contracts_and_rejects_cache(self):
        base = dict(prompt_tokens=100, sampled_tokens=20, finish="limit", first_ms=10, prefill_tps=1000,
                    decode_tps=50, cached_tokens=0, output_sha256="private", output_ids_sha256="private")
        data = dict(format="ae.compare.qwen.v1", prompt_tokens=100, max_tokens=30,
                    runs=dict(llama=dict(first=base, warm=dict(base, cached_tokens=1)),
                              strata=dict(first=base, warm=dict(base, sampled_tokens=1, decode_tps=None), command="private")))
        with redirect_stdout(StringIO()) as out:
            field.report([data, dict(recommendations=[])])
        for phrase in ("20/30", "text1", "ids2", "mismatch", "no timings", "1000/?"):
            self.assertIn(phrase, out.getvalue())
        self.assertNotIn("private", out.getvalue())

    def test_budget_sweep_uses_studio_arguments_and_private_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(ae=root / "private.exe", weights=root / "private.gguf", gpu=0,
                                   vram_mib=[8192, 8192], against="auto", out=root / "data")
            args.ae.touch()
            args.weights.touch()
            card = dict(gpu=0, name="fixture", sm=89, pci="private", vram_bytes=12 << 30)
            host = dict(physical_cores=4, available_bytes=32 << 30)
            app = SimpleNamespace(ae=args.ae, devices=[card], host=host, close=lambda: None,
                                  config=field.native.defaults(host, [card]), measurements=lambda cfg: {"rows": [1]})
            plan = sample(8192, "fast", 50)["plan"]
            variant = dict(plan, mtp_max=2)

            def exercise(server, **kwargs):
                data = sample(8192, "fast", 50)
                data["plan"] = server.plan
                data["summary"] = field.bench.summarize(data["records"])
                data["records"]["review1"].update(host="private", id="private")
                return data

            def recommend(app, action, config):
                self.assertEqual(action, "recommend")
                row = dict(kind="fast", ok=True, config=config, plan=plan)
                return dict(recommendations=[row])

            services = [nullcontext(SimpleNamespace(plan=p)) for p in (plan, variant)]
            with (patch("tools.studio_server.Studio", return_value=app),
                  patch.object(field.local_service, "check_benchmark_host"),
                  patch.object(field.bench.doctor, "qwen4_receipt",
                               return_value=dict(variant="q6_k_xl", quantization="UD-Q6_K_XL")),
                  patch.object(field, "action", side_effect=recommend),
                  patch.object(field.native, "preview", return_value=variant),
                  patch.object(field.local_service, "launch_command", side_effect=services) as launch,
                  patch.object(field.bench, "exercise", side_effect=exercise), redirect_stdout(StringIO())):
                data = field.run(args)
                field.report(data)
            self.assertEqual(len(list(args.out.glob("*.json"))), 2)
            self.assertNotIn("private", json.dumps(data))
            self.assertEqual(launch.call_args_list[-1].args[0].count("--gpu"), 1)
            self.assertEqual(data[-1]["recipe"], "mtp2")
            self.assertEqual(data[-1]["variant"], "q6_k_xl")
