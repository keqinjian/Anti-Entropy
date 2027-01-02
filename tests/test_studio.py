"""Studio HTTP boundary and policy lifecycle without a GPU."""
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import bunny, studio_bunny, studio_presets, studio_runtime, studio_server


CARDS = [dict(gpu=0, pci="02:00.0", vram_bytes=8 << 30), dict(gpu=1, pci="01:00.0", vram_bytes=16 << 30)]
HOST = dict(physical_cores=4, available_bytes=16 << 30)


class StudioTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.ae = self.root / "ae"
        self.model = self.root / "model.gguf"
        self.ae.write_bytes(b"dummy")
        self.model.write_bytes(b"dummy")
        self.cfg = dict(studio_runtime.defaults(HOST, CARDS, str(self.model)),
                        gpus=[dict(gpu=0, vram_mib=7168)], ram_mib=8192, pinned_mib=512)

    def test_stale_tab_cannot_replace_the_newer_preview(self):
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", CARDS, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(CARDS, "")), \
                patch.object(studio_runtime, "preview", return_value=dict(model_id=studio_runtime.QWEN)), \
                patch.object(studio_runtime, "Service") as service:
            app = studio_server.Studio(self.ae, self.root)
            app.submit(dict(action="plan", config=self.cfg))
            app.worker.join(2)
            self.assertEqual(app.task["status"], "done", app.task)
            current = app.config, app.plan, app.bunny
            for action in ("start", "trial_plan", "trial"):
                app.submit(dict(action=action, config=dict(self.cfg, context=4096)))
                app.worker.join(2)
                self.assertEqual(app.task["code"], "preview_required")
                self.assertEqual((app.config, app.plan, app.bunny), current)
            service.assert_not_called()

    def test_stop_preserves_draining_requests_and_releases_a_disconnected_child(self):
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", CARDS, HOST)):
            app = studio_server.Studio(self.ae, self.root)
        child = app.service = Mock()
        child.child.poll.return_value = None
        lost = studio_runtime.Error("engine_error", "local service: Connection")
        child.control.side_effect = [studio_runtime.Error("engine_error", "still draining"), lost, lost,
                                     studio_runtime.Error("engine_error", "连接失败")]
        child.call.side_effect = [dict(status="draining", active=1), dict(status="ok", queued=1),
                                  TimeoutError(), ConnectionRefusedError()]
        for _ in range(3):
            app.submit(dict(action="stop"))
            app.worker.join(2)
            self.assertEqual(app.task["code"], "engine_error")
            self.assertIs(app.service, child)
            child.close.assert_not_called()
        app.submit(dict(action="stop"))
        app.worker.join(2)
        self.assertEqual(app.task["status"], "done", app.task)
        child.close.assert_called_once()
        self.assertIsNone(app.service)
        app.submit(dict(action="shutdown"))

    def test_desktop_close_protects_service_worker_and_download(self):
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", CARDS, HOST)):
            app = studio_server.Studio(self.ae, self.root)
        with studio_server.Server(app) as server, patch.object(server, "shutdown") as shutdown:
            app.service = Mock()
            self.assertFalse(server.close_if_idle())
            app.service = None
            app.task = {"status": "running"}
            self.assertFalse(server.close_if_idle())
            app.task = None
            app.download.worker = Mock()
            self.assertFalse(server.close_if_idle())
            self.assertFalse(app.closing)
            shutdown.assert_not_called()
            app.download.worker.is_alive.return_value = False
            self.assertTrue(server.close_if_idle())
            shutdown.assert_called_once()

    def test_named_preset_weight_override_forgets_the_previous_draft(self):
        cards = [dict(c, name="fixture") for c in CARDS]
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", cards, HOST)):
            app = studio_server.Studio(self.ae, self.root)
        opts = dict(model_id=studio_runtime.FLASH, graph=True, checkpoint_mib=512, draft_dir=str(self.root))
        (self.root / "alias").mkdir()
        cfg = dict(self.cfg, weights=str(self.root / "alias" / ".." / self.model.name),
                   inference=opts, codec_policy="phase", kv_format="adaptive",
                   gpus=[dict(gpu=i, vram_mib=6500) for i in (0, 1)])
        app.store.save("RT", cfg, studio_runtime.FLASH, cards)
        app.preset("load_config", dict(name="RT"), self.model)
        self.assertEqual(app.config["inference"]["draft_dir"], str(self.root))
        app.preset("load_config", dict(name="RT"), self.root / "other.gguf")
        self.assertEqual(app.config["gpus"], cfg["gpus"])
        self.assertEqual((app.config["inference"], app.config["codec_policy"], app.config["kv_format"]),
                         ({}, "baseline", "f32"))

    def test_streamed_flash_tuning_without_rt(self):
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server +cublas", CARDS, HOST)):
            app = studio_server.Studio(self.ae, self.root)
        app.features = studio_runtime.engine_features("bunny-service-v2")
        app.config = self.cfg
        app.plan = dict(model_id=studio_runtime.FLASH, max_expert_h2d_per_step=1024)
        app.select_model(studio_runtime.FLASH)
        self.assertTrue(app.caps["bunny_v2"])
        app.plan["max_expert_h2d_per_step"] = 0
        app.select_model(studio_runtime.FLASH)
        self.assertFalse(app.caps["bunny_v2"])

    def test_flash_boost_keeps_phase_through_tuning_and_service_reload(self):
        cards = [dict(c, sm=89, name="fixture") for c in CARDS]
        opts = dict(model_id=studio_runtime.FLASH, graph=True, checkpoint_mib=640,
                    draft_dir=str(self.root), turn_cache=True, matmul="flash-iq")
        cfg = dict(self.cfg, inference=opts, codec_policy="phase",
                   gpus=[dict(gpu=i, vram_mib=6500) for i in (0, 1)])
        base = dict(model_id=studio_runtime.FLASH, graph=True, sgemm=True, flash_fused_fp32=False,
                    prefill_window=8192, flash_checkpoint_bytes=640 << 20, flash_turn_cache=True,
                    flash_draft_bytes=1 << 30, mtp_max=1, codec_policy="baseline", boost_matmul=None,
                    stages=[dict(gpu=i, bytes=6 << 30, end=24*(i+1)) for i in (0, 1)], vram_bytes=12 << 30)
        boost = dict(base, codec_policy="phase", codec_decision="resident", matmul="flash-iq",
                     boost_matmul="flash-iq", flash_packed_experts=True)
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server +cublas", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "boost bunny-service-v2")), \
                patch.object(studio_runtime, "preview", side_effect=[base, boost]):
            app = studio_server.Studio(self.ae, self.root)
            app.submit(dict(action="plan", config=cfg))
            app.worker.join(2)
            self.assertTrue(app.caps["bunny_v2"], app.task)
        workspace = studio_bunny.Workspace(self.root, self.ae, app.config, cards)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"):
            args = workspace.arguments("plan", {}, v2=True)
        self.assertEqual((args.matmul, args.flash_checkpoint_mib), ("boost", 640))
        command = studio_runtime.serve_args(self.ae, app.config, workspace.folder)
        self.assertIn("--bunny-state", command)
        self.assertEqual(command[command.index("--matmul")+1], "boost")
        self.assertNotIn("--codec-policy", command)
        for updates in (dict(matmul="strict"), dict(duet=True), dict(rt_chain="auto")):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.serve_args(self.ae, dict(cfg, inference=dict(opts, **updates)), workspace.folder)

    def test_bunny_preserves_flash_ahead_until_the_owner_changes_it(self):
        cards = [dict(c, sm=89, name="fixture") for c in CARDS]
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server +cublas", cards, HOST)):
            app = studio_server.Studio(self.ae, self.root)
        opts = dict(model_id=studio_runtime.FLASH, graph=True, checkpoint_mib=3840, draft_dir=str(self.root),
                    turn_cache=True, matmul="flash-iq", ahead=True, rt_chain="auto")
        app.config = dict(self.cfg, inference=opts, codec_policy="phase", context=65536,
                          gpus=[dict(gpu=i, vram_mib=6500) for i in (0, 1)])
        app.plan = dict(model_id=studio_runtime.FLASH, matmul="flash-iq", boost_matmul="flash-iq", flash_ahead=True,
                        prefill_window=8192, bunny_capabilities=dict(codec=["phase"], mtp=["auto"], window=[2048, 4096, 8192]))
        app.features = studio_runtime.engine_features("boost bunny-service-v2")
        app.select_model(studio_runtime.FLASH)
        self.assertFalse(app.caps["bunny_v2"])
        fallback = dict(app.config, **app.caps["bunny_handoff"])
        app.features |= {"bunny-flash-ahead"}
        app.select_model(studio_runtime.FLASH)
        self.assertTrue(app.caps["bunny_v2"])
        with patch.dict(app.config, goal="decode"):
            app.select_model(studio_runtime.FLASH)
            self.assertFalse(app.caps["bunny_v2"])
            self.assertEqual(app.caps["bunny_handoff"]["inference"], opts)
            self.assertEqual(app.caps["bunny_handoff"]["goal"], "balanced")
        workspace = studio_bunny.Workspace(self.root, self.ae, app.config, cards)
        plain = studio_bunny.Workspace(self.root, self.ae, fallback, cards)
        self.assertNotEqual(workspace.scope, plain.scope)
        self.assertEqual(workspace.read()["profile"], "v2:codec=phase,mtp=auto")
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0,1"):
            args = workspace.arguments("plan", {}, v2=True)
            self.assertFalse(plain.arguments("plan", {}, v2=True).flash_ahead)
        self.assertTrue(args.flash_ahead)
        self.assertIn("--flash-ahead", studio_runtime.serve_args(self.ae, app.config, workspace.folder))
        self.assertEqual(bunny.recipe.propose(app.plan, "complete", None, "", args.fixed_recipe),
                         ["v2:codec=phase,mtp=auto,window=4096", "v2:codec=phase,mtp=auto,window=2048"])
        binding = dict(format="bunny-service-v2", model_id=studio_runtime.FLASH, requested_matmul="boost",
                       matmul="flash-iq", flash_ahead=True)
        plan = dict(app.plan, bunny=binding, bunny_recipe=args.fixed_recipe, bunny_profile=workspace.read()["profile"])
        self.assertEqual(bunny.service.check_recipe(plan, args), "flash-iq")
        del binding["flash_ahead"]
        with self.assertRaisesRegex(RuntimeError, "Flash ahead"):
            bunny.service.check_recipe(plan, args)

    def test_one_time_session_and_origin(self):
        app = studio_server.Studio(self.root / "missing", self.root, api_key="private-inference-key")
        server = studio_server.Server(app, 0)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(app.close)
        threading.Thread(target=server.serve_forever, args=(.03,), daemon=True).start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        self.addCleanup(conn.close)
        headers = {}

        def request(path, data=None):
            conn.request("GET" if data is None else "POST", path, data, headers)
            r = conn.getresponse()
            raw = r.read()
            self.assertNotIn(b"private-inference-key", raw)
            if cookie := r.getheader("Set-Cookie"):
                self.assertIn("HttpOnly", cookie)
                headers["Cookie"] = cookie.split(";")[0]
            return r.status, json.loads(raw) if raw else {}

        api = studio_server.API
        self.assertEqual(request(api + "/state")[0], 401)
        entry = "/open/" + server.ticket
        self.assertEqual(request(entry)[0], 303)
        self.assertEqual(request(entry)[0], 403)
        headers["Accept"] = "text/html"
        self.assertEqual(request(entry)[0], 303)
        del headers["Accept"]
        self.assertEqual(request("/../tools/bunny.py")[0], 404)
        status, state = request(api + "/state")
        self.assertEqual(status, 200)
        self.assertEqual(state["diagnostics"][0]["code"], "engine_missing")
        body = b'{"action":"refresh"}'
        self.assertEqual(request(api + "/action", body)[0], 403)
        headers.update({"Content-Type": "application/json", "X-Studio-CSRF": state["csrf"],
                        "Origin": "http://other.invalid"})
        self.assertEqual(request(api + "/action", body)[0], 403)
        headers["Origin"] = server.origin
        status, error = request(api + "/action", b" " * (studio_server.MAX_REQUEST_BYTES + 1))
        self.assertEqual((status, error["error"]["code"]), (413, "request_too_large"))
        code, result = request(api + "/action", body.rjust(300*1024))
        self.assertEqual(code, 202)
        app.worker.join(2)
        self.assertEqual(app.task["id"], result["task_id"])
        self.assertEqual(app.task["status"], "done")
        with patch.object(studio_runtime, "pick_weights", return_value=str(self.model)):
            self.assertEqual(request(api + "/action", b'{"action":"pick_weights","kind":"file"}')[0], 202)
            app.worker.join(2)
            self.assertEqual(app.task["result"]["weights"], str(self.model))
            self.assertEqual(app.config["weights"], "")
        app.service = object()
        self.assertEqual(request(api + "/action", b'{"action":"shutdown"}')[0], 409)
        app.service = None
        code, result = request(api + "/action", b'{"action":"shutdown"}')
        self.assertEqual((code, result["status"]), (202, "closing"))

    def test_grants_are_ordered_and_shell_free(self):
        config = dict(self.cfg, gpus=[dict(gpu=1, vram_mib=7000), dict(gpu=0, vram_mib=3000)],
                      context=131072, parallel=4, kv_pool_tokens=262144)
        cfg = studio_runtime.configuration(config, HOST, CARDS)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,1", AE_CONTROL_KEY="control"):
            w = studio_bunny.Workspace(self.root, self.ae, cfg, CARDS)
            args = w.arguments("plan", dict(candidate="primary"))
            self.assertEqual(args.visible_devices, ["1", "3"])
            self.assertEqual(args.expected_pci, ["01:00.0", "02:00.0"])
            self.assertEqual(args.kv_pool_tokens, 262144)
            self.assertNotIn("AE_CONTROL_KEY", studio_runtime.environment())
        for change in (dict(cores=True), dict(cores=5), dict(weights="//network/model"),
                       dict(kv_pool_tokens=65536), dict(kv_pool_tokens=262145),
                       dict(gpus=cfg["gpus"]*2), dict(goal="--trace"), dict(command="other")):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration({**cfg, **change}, HOST, CARDS)
        with self.assertRaises(studio_runtime.Error):
            w.arguments("trial", dict(candidate="unregistered"))

    def test_budget_isolation_and_rollback_snapshot(self):
        def workspace(**changes):
            return studio_bunny.Workspace(self.root, self.ae, {**self.cfg, **changes}, CARDS)

        w = workspace()
        w.folder.mkdir()
        bunny.write(w.pointer, dict(profile="wide", revision=1, previous="default", trial="approved"))
        self.assertEqual(workspace(port=54321).read()["previous"]["profile"], "default")
        changed = workspace(ram_mib=4096)
        self.assertEqual(changed.read()["revision"], 0)
        with self.assertRaisesRegex(studio_runtime.Error, "预算"):
            changed.arguments("rollback", dict(expect=1, scope=w.scope))
        with self.assertRaisesRegex(ValueError, "STALE_REVISION"):
            w.execute("rollback", dict(expect=0), None)
        self.assertTrue(w.read()["can_rollback"])

    def test_presets_follow_pci_and_export_preferences_only(self):
        cards = [{**card, "name": "fixture GPU"} for card in CARDS]
        remapped = [dict(card, gpu=1-card["gpu"]) for card in cards]
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "")), \
                patch.object(studio_runtime, "preview", return_value={"model_id": studio_bunny.MODEL}):
            app = studio_server.Studio(self.ae, self.root)
            app.submit(dict(action="plan", config=self.cfg))
            app.worker.join(2)
            self.assertEqual(app.task["status"], "done", app.task)
            app.preset("save_config", dict(name="daily", config=app.config))
            portable = app.presets[0]["portable"]
            self.assertNotIn("weights", portable)
            self.assertNotIn("pci", json.dumps(portable))
            self.assertEqual(portable.pop("codec_policy"), "baseline")
            app.devices = remapped
            loaded = app.preset("load_config", dict(name="daily"))
            self.assertEqual(loaded["config"]["gpus"][0]["gpu"], 1)
            self.assertIsNone(app.plan)
            app.devices = []
            self.assertFalse(app.preset("load_config", dict(name="daily"))["config"]["gpus"])
            app.preset("import_config", dict(preset=portable))
            self.assertEqual((app.config["weights"], app.config["gpus"]), ("", []))
            self.assertEqual(app.config["codec_policy"], "baseline")
            with self.assertRaises(studio_runtime.Error):
                app.preset("import_config", dict(preset=dict(portable, weights="another.gguf")))
            app.preset("delete_config", dict(name="daily"))
            self.assertEqual(app.presets, [])

    def test_embedding_can_close_the_last_residency_gap(self):
        plan = dict(model_id=studio_runtime.QWEN, stages=[dict(gpu=0, end=40)], parallel=1,
                    matmul="guarded", mapped_embedding_bytes=540344320, mapped_expert_bytes=0,
                    resident_expert_layers=40, max_expert_h2d_per_step=0,
                    expert_cache_bytes=1024, expert_full_bytes=1024, elastic_slots=0)
        for mode in ("elastic", "mapped"):
            studio_bunny.check_codec(dict(plan, codec_policy=mode), mode)
            for change in (dict(mapped_embedding_bytes=0), dict(resident_expert_layers=39), dict(cpu_gate_slots=4)):
                with self.assertRaises(studio_runtime.Error):
                    studio_bunny.check_codec(dict(plan, codec_policy=mode) | change, mode)
        with self.assertRaises(studio_runtime.Error):
            studio_bunny.check_codec(dict(plan, codec_policy="adaptive"), "adaptive")

    def test_phase_modes_require_a_capable_engine_and_explicit_fused_choice(self):
        gpu = dict(gpu=0, sm=70)
        plan = dict(model_id=studio_runtime.QWEN, stages=[dict(gpu=0)], parallel=1, sgemm=True,
                    graph=True, prefill_window=512, expert_cache_slots=512, codec_policy="baseline")
        self.assertEqual(studio_bunny.codec_policies(plan, [gpu]), ["baseline"])
        plan.update(flash_fused_fp32=False)
        self.assertEqual(studio_bunny.codec_policies(plan, [gpu]), ["baseline", "phase"])
        plan.update(elastic_slots=0)
        self.assertIn("elastic", studio_bunny.codec_policies(plan, [gpu]))
        with self.assertRaises(studio_runtime.Error):
            studio_bunny.check_codec(dict(plan, codec_policy="elastic"), "elastic")
        studio_bunny.check_codec(dict(plan, codec_policy="elastic", elastic_slots=256), "elastic")
        pair = dict(plan, stages=[dict(gpu=0), dict(gpu=1)], mapped_expert_bytes=0)
        self.assertIn("mapped", studio_bunny.codec_policies(pair, [gpu, dict(gpu=1, sm=89)]))
        with self.assertRaises(studio_runtime.Error):
            studio_bunny.check_codec(dict(pair, codec_policy="mapped", lookup_max=8), "mapped")
        studio_bunny.check_codec(dict(pair, codec_policy="mapped", mapped_expert_bytes=512), "mapped")
        plan.update(model_id=studio_runtime.FLASH, codec_policy="phase-fused", codec_decision="cold cut 30")
        self.assertNotIn("elastic", studio_bunny.codec_policies(plan, [gpu]))
        self.assertIn("phase-fused", studio_bunny.codec_policies(plan, [gpu]))
        with self.assertRaises(studio_runtime.Error):
            studio_bunny.check_codec(plan, "phase-fused")
        studio_bunny.check_codec(dict(plan, flash_fused_fp32=True), "phase-fused")

    def test_adaptive_requires_temporary_layers_and_mapped_weights(self):
        gpu = dict(gpu=0, sm=70)
        base = dict(model_id=studio_runtime.QWEN, stages=[dict(gpu=0)], parallel=1, codec_policy="baseline",
                    flash_fused_fp32=False, expert_cache_slots=512, elastic_slots=0, mapped_expert_bytes=0)
        self.assertNotIn("adaptive", studio_bunny.codec_policies(base, [gpu]))
        base.update(adaptive_layers=0)
        self.assertIn("adaptive", studio_bunny.codec_policies(base, [gpu]))
        cfg = studio_runtime.configuration(dict(self.cfg, codec_policy="adaptive"), HOST, CARDS)
        args = studio_runtime.serve_args(self.ae, cfg, model_id=studio_runtime.QWEN)
        self.assertEqual(args[args.index("--codec-policy")+1], "adaptive")
        self.assertEqual(args[args.index("--projection-cache-mib")+1], "128")
        intent = studio_presets.portable(dict(config=cfg, model_id=studio_runtime.QWEN))
        self.assertEqual(studio_presets.migrate(intent)[0]["codec_policy"], "adaptive")
        plan = dict(base, codec_policy="adaptive", adaptive_layers=1, mapped_expert_bytes=512)
        studio_bunny.check_codec(plan, "adaptive")
        for change in (dict(adaptive_layers=0), dict(mapped_expert_bytes=0), dict(codec_policy="mapped"),
                       dict(codec_decision="unchanged: no room")):
            with self.subTest(change=change), self.assertRaises(studio_runtime.Error):
                studio_bunny.check_codec({**plan, **change}, "adaptive")

    def test_flash_bunny_host_workers(self):
        config = dict(self.cfg, inference={}, cores=8, parallel=1, gpus=[dict(gpu=0, vram_mib=8192)])
        plan = dict(model_id=studio_runtime.FLASH, bunny={"format": "bunny-service-v2"},
                    bunny_recipe={"cpu_experts": 4}, cpu_gate_slots=4, cpu_gate_workers=5,
                    stages=[dict(gpu=0, bytes=7 << 30, host_slots=300)], vram_bytes=7 << 30,
                    parallel=1, codec_policy="phase", graph=False)
        studio_runtime.check_inference(config, plan)
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(config, dict(plan, cpu_gate_workers=6))

    def test_mapped_cpu_assist_requires_a_matching_plan(self):
        qwen = studio_runtime.QWEN
        cards = [dict(CARDS[0], sm=89, name="fixture GPU")]
        cfg = dict(self.cfg, codec_policy="mapped", inference=dict(model_id=qwen, cpu_experts=4))
        old = dict(model_id=qwen, stages=[dict(gpu=0, bytes=6 << 30)], vram_bytes=6 << 30, parallel=1,
                   codec_policy="baseline", flash_fused_fp32=False, sgemm=True, ssd_backing_bytes=0,
                   expert_cache_slots=640, elastic_slots=0, mapped_expert_bytes=0,
                   mtp_max=0, lookup_max=0, adaptive_mtp=False)
        base = dict(old, cpu_gate_slots=0, cpu_gate_workers=0)
        plan = dict(base, codec_policy="mapped", graph=True, mapped_expert_bytes=1 << 28,
                    cpu_gate_slots=4, cpu_gate_workers=2)
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "--cpu-experts 0..8")), \
                patch.object(studio_runtime, "preview", side_effect=[old, base, plan]) as preview, \
                patch.object(studio_runtime, "Service") as service:
            app = studio_server.Studio(self.ae, self.root)
            def act(action):
                app.submit(dict(action=action, config=cfg))
                app.worker.join(2)
                return app.task
            self.assertEqual(act("start")["code"], "preview_required")
            self.assertEqual(act("plan")["code"], "cpu_experts")
            self.assertEqual(act("plan")["status"], "done", app.task)
            self.assertTrue(app.caps["cpu_gate_option"])
            initial, baseline, command = (call.args[0] for call in preview.call_args_list)
            self.assertEqual(initial, baseline)
            self.assertNotIn("--cpu-experts", baseline)
            for arg, value in (("--cpu-experts", "4"), ("--mtp", "0"), ("--lookup", "0"), ("--matmul", "strict")):
                self.assertEqual(command[command.index(arg)+1], value)
            service.return_value.model = dict(id=qwen, model_id=qwen)
            service.return_value.start.return_value = plan
            self.assertEqual(act("start")["status"], "done", app.task)
            self.assertEqual(service.call_args.args[1], command)
            for changed in (dict(cpu_gate_slots=0), dict(cpu_gate_workers=3), dict(mtp_max=1), dict(vram_bytes=9 << 30)):
                with self.assertRaises(studio_runtime.Error):
                    studio_runtime.check_inference(app.config, dict(plan, **changed))

    def test_elastic_pair_preserves_the_host_budget(self):
        opts = dict(model_id=studio_runtime.QWEN, mtp="0", lookup=0, cpu_experts=4)
        cfg = dict(self.cfg, parallel=2, cores=8, context=4096, kv_pool_tokens=0, codec_policy="elastic",
                   gpus=[dict(gpu=0, vram_mib=8192)], pinned_mib=128, inference=opts)
        args = studio_runtime.serve_args(self.ae, cfg, model_id=studio_runtime.QWEN)
        self.assertIn("--batch-decode", args)
        self.assertIn("--no-prefix-cache", args)
        plan = dict(model_id=studio_runtime.QWEN, matmul="strict", codec_policy="elastic", parallel=2,
                    batch_decode=True, batch_verify=False, graph=False, sgemm=True, cpu_gate_slots=4,
                    prefill_window=512, prefill_slice=512, prefix_cache=False, kv_pool_tokens=0,
                    mtp_max=0, lookup_max=0, adaptive_mtp=False, mapped_expert_bytes=0,
                    elastic_slots=640, expert_cache_slots=640, cpu_gate_workers=5, cpu_upload_workers=2,
                    stages=[dict(gpu=0, bytes=6 << 30)], vram_bytes=6 << 30)
        studio_runtime.check_inference(cfg, plan)
        for change in (dict(cpu_upload_workers=3), dict(batch_decode=False), dict(prefix_cache=True)):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.check_inference(cfg, dict(plan, **change))

    def test_mapped_cpu_assist_is_local_and_opt_in(self):
        cards = [dict(card, name="fixture GPU") for card in CARDS]
        opts = dict(model_id=studio_runtime.QWEN, mtp="0", lookup=0, cpu_experts=1)
        cfg = studio_runtime.configuration(dict(self.cfg, codec_policy="mapped", inference=opts), HOST, cards)
        library = studio_presets.Presets(self.root)
        library.save("assist", cfg, studio_runtime.QWEN, cards)
        entry = library.catalog()[0]
        self.assertEqual(entry["cpu_experts"], 1)
        self.assertEqual(library.load("assist", cards)[0], cfg)
        self.assertNotIn("cpu_experts", entry["portable"]["inference"])
        imported, _ = studio_presets.migrate(dict(entry["portable"], inference=opts))
        self.assertNotIn("cpu_experts", imported["inference"])
        pair = studio_runtime.configuration(dict(cfg, parallel=2, context=65536,
                                                 kv_pool_tokens=65536), HOST, cards)
        cmd = studio_runtime.serve_args("ae", pair, model_id=studio_runtime.QWEN)
        self.assertIn("--no-batch-decode", cmd)
        self.assertEqual(cmd[cmd.index("--kv-pool-tokens") + 1], "65536")
        grants = [dict(gpu=i, vram_mib=7000) for i in (0, 1)]
        dual = studio_runtime.configuration(dict(cfg, gpus=grants), HOST, cards)
        plan = dict(model_id=studio_runtime.QWEN, codec_policy="mapped", graph=True, cpu_gate_workers=dual["cores"] - 2,
                    cpu_gate_slots=1, mapped_expert_bytes=1, parallel=1, mtp_max=0, lookup_max=0, adaptive_mtp=False,
                    stages=[dict(gpu=i, bytes=6 << 30) for i in (1, 0)], vram_bytes=12 << 30)
        studio_runtime.check_inference(dual, plan)
        for depth in ("1", "2", "auto"):
            draft = studio_runtime.configuration(dict(dual, inference=dict(opts, mtp=depth)), HOST, cards)
            args = studio_runtime.serve_args("ae", draft, model_id=studio_runtime.QWEN)
            for key, value in (("--cpu-experts", "1"), ("--mtp", depth), ("--lookup", "0"), ("--matmul", "strict")):
                self.assertEqual(args[args.index(key) + 1], value)
            active = dict(plan, mtp_max=2 if depth == "auto" else int(depth), adaptive_mtp=depth == "auto",
                          cpu_gate_workers=draft["cores"] - 1)
            studio_runtime.check_inference(draft, active)
            for change in (dict(mtp_max=0), dict(adaptive_mtp=depth != "auto"), dict(batch_verify=True), dict(lookup_max=1),
                           dict(cpu_gate_workers=draft["cores"] - 2), dict(codec_policy="adaptive")):
                with self.assertRaises(studio_runtime.Error):
                    studio_runtime.check_inference(draft, dict(active, **change))
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration(dict(pair, inference=draft["inference"]), HOST, cards)
            recipe = dict(codec="mapped", cpu_experts=1, mtp=depth, lookup=0)
            tuned = dict(active, bunny={"format": "bunny-service-v2"}, bunny_recipe=recipe)
            studio_runtime.check_inference(dict(draft, inference={}), tuned)
            library.save("prefill" + depth, draft, studio_runtime.QWEN, cards)
            loaded, notes = library.load("prefill" + depth, cards)
            self.assertEqual(loaded, draft)
            self.assertIn("仅协助预填", notes[0])
            self.assertNotIn("解码每层", notes[0])
            # Removing only CPU assistance must preserve the fixed draft and its matching preview.
            native = studio_runtime.normalize(dict(draft, inference=dict(draft["inference"], cpu_experts=0)))
            cmd = studio_runtime.serve_args("ae", native)
            self.assertNotIn("--cpu-experts", cmd)
            self.assertEqual(cmd[cmd.index("--mtp") + 1], depth)
            gpu = dict(active, cpu_gate_slots=0, cpu_gate_workers=0)
            studio_runtime.check_inference(native, gpu)
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.check_inference(native, dict(gpu, mtp_max=0))
        plan["stages"][1]["bytes"] = 7 << 30
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(dual, plan)
        for change in (dict(cores=3), dict(parallel=2), dict(codec_policy="adaptive"),
                       dict(gpus=grants, parallel=2, kv_pool_tokens=65536, context=65536),
                       dict(inference=dict(opts, cpu_experts=5)), dict(inference=dict(opts, lookup=1)),
                       dict(inference=dict(opts, mtp="auto", lookup=1)), dict(inference=dict(opts, mtp="engine")),
                       dict(inference=dict(opts, mtp="3")), dict(inference=dict(opts, mtp="2", batch_verify=True)),
                       dict(inference=dict(opts, mtp="1", prefill_helper=True)), dict(inference=dict(opts, wide_cache=True)),
                       dict(inference=dict(opts, matmul=studio_runtime.PERFORMANCE))):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration({**cfg, **change}, HOST, cards)

    def test_codec_selection_uses_real_baseline_and_preserves_active_trial(self):
        cards = [dict(CARDS[0], sm=89, name="fixture GPU")]
        base = dict(model_id=studio_bunny.MODEL, stages=[dict(gpu=0)], parallel=1, sgemm=True,
                    codec_policy="baseline", resident_expert_layers=0, ssd_backing_bytes=4096,
                    expert_cache_slots=500, projection_cache_bytes=0)
        trial = dict(base, codec_policy="joint", resident_expert_layers=1, expert_cache_slots=244,
                     ssd_backing_bytes=0)
        config = dict(self.cfg, codec_policy="joint")
        old = studio_runtime.configuration(self.cfg, HOST, cards)
        old.pop("codec_policy")
        folder = studio_bunny.Workspace(self.root, self.ae, old, cards)
        folder.folder.mkdir()
        bunny.write(folder.pointer, dict(profile="wide", trial="approved", revision=1))
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "codec-residency")), \
                patch.object(studio_runtime, "preview", side_effect=[base, trial, base, base, base]) as preview, \
                patch.object(studio_runtime, "Service") as service:
            app = studio_server.Studio(self.ae, self.root)

            def run(action, cfg):
                app.submit(dict(action=action, config=cfg))
                app.worker.join(2)
                return app.task

            self.assertEqual(run("plan", config)["status"], "done")
            self.assertEqual(app.codec_baseline, base)
            self.assertFalse(app.caps["bunny"])
            candidate = preview.call_args.args[0]
            self.assertNotIn("--bunny-state", candidate)
            self.assertEqual(candidate[candidate.index("--projection-cache-mib")+1], "128")
            self.assertEqual(run("trial_plan", config)["code"], "manual_codec")
            service.return_value.start.return_value = trial
            service.return_value.model = {"id": studio_bunny.MODEL}
            self.assertEqual(run("start", config)["status"], "done")
            self.assertEqual(service.call_args.args[1], candidate)
            self.assertEqual(run("plan", self.cfg)["status"], "done")
            self.assertIn("--bunny-state", preview.call_args.args[0])
            self.assertEqual(app.bunny["trial"], "approved")
            self.assertIn("codec-residency", app.caps["single_profiles"])
            self.assertEqual(run("plan", config)["code"], "codec_inactive")
            self.assertIsNone(app.plan)
            self.assertEqual(app.codec_baseline, base)
        self.assertEqual(studio_bunny.codec_policies(dict(base, parallel=2), cards), ["baseline"])
        self.assertEqual(studio_bunny.codec_policies(dict(base, model_id=studio_runtime.BONSAI27), cards),
                         ["baseline", "representation"])
        self.assertEqual(studio_bunny.codec_policies(dict(base, model_id="ternary-bonsai-2-2b"), cards), ["baseline"])

    def test_codec_trials_are_opt_in(self):
        args = SimpleNamespace(service=True, parallel=1, candidate=None, policy={})
        session = SimpleNamespace(a=args, plan=lambda name: dict(bunny_profile=name, tag=name))
        args.max_runs = 6
        plans, _ = bunny.candidates(session, "default")
        self.assertTrue(set(plans).isdisjoint(bunny.service.CODECS))
        args.candidate = ["codec-residency"]
        self.assertIn("codec-residency", bunny.candidates(session, "default")[0])
        self.assertFalse(bunny.service.codec_applied(dict(codec_policy="residency", expert_cache_slots=123,
                                                         resident_expert_layers=0), "residency"))

    def test_bonsai_explicit_drafts_survive_codec_comparison(self):
        initial = studio_runtime.serve_args(self.ae, self.cfg)
        self.assertNotIn("--mtp", initial)
        self.assertNotIn("--lookup", initial)
        cfg = dict(self.cfg, bonsai_mtp="auto", bonsai_lookup=31, codec_policy="representation")
        base = dict(model_id=studio_runtime.BONSAI27, codec_policy="baseline", parallel=1,
                    has_nextn=True, mtp_max=2, adaptive_mtp=True, lookup_max=31)
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", CARDS, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(CARDS, "")), \
                patch.object(studio_runtime, "preview",
                             side_effect=[base, dict(base, codec_policy="representation")]) as preview:
            app = studio_server.Studio(self.ae, self.root)
            app.submit(dict(action="plan", config=cfg))
            app.worker.join(2)
            self.assertEqual(app.task["status"], "done", app.task)
            self.assertTrue(app.caps["bonsai_draft"] and app.caps["has_nextn"])
            for call in preview.call_args_list:
                command = call.args[0]
                self.assertNotIn("--projection-cache-mib", command)
                self.assertEqual(command[command.index("--mtp")+1], "auto")
                self.assertEqual(command[command.index("--lookup")+1], "31")
        off = studio_runtime.normalize(dict(cfg, bonsai_mtp="0", bonsai_lookup=0))
        studio_runtime.check_inference(off, dict(base, mtp_max=0, adaptive_mtp=False, lookup_max=0))
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(off, base)
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(off, dict(base, model_id=studio_bunny.MODEL))
        for change in (dict(parallel=2), dict(bonsai_lookup=32), dict(bonsai_mtp="5")):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration({**cfg, **change}, HOST, CARDS)

    def test_qwen_lookup_respects_manual_limits_and_bunny_history(self):
        opts = dict(model_id=studio_runtime.QWEN, mtp="auto", lookup=15)
        cfg = dict(self.cfg, inference=opts)
        plan = dict(model_id=studio_runtime.QWEN, mtp_max=2, adaptive_mtp=True, lookup_max=15)
        studio_runtime.check_inference(cfg, dict(plan, mtp_max=3))
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(cfg, dict(plan, mtp_max=4))
        legacy = studio_runtime.configuration(self.cfg, HOST, CARDS)
        legacy.pop("inference")
        previous = studio_bunny.Workspace(self.root, self.ae, legacy, CARDS)
        previous.folder.mkdir()
        bunny.write(previous.pointer, dict(profile="wide", trial="approved", revision=1))
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", CARDS, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(CARDS, "--lookup 0..15")), \
                patch.object(studio_runtime, "preview", return_value=plan) as preview:
            app = studio_server.Studio(self.ae, self.root)
            app.submit(dict(action="plan", config=cfg))
            app.worker.join(2)
            self.assertEqual(app.task["status"], "done", app.task)
            command = preview.call_args.args[0]
            self.assertNotIn("--bunny-state", command)
            self.assertEqual(command[command.index("--lookup")+1], "15")
            self.assertEqual(app.caps["draft_lookup_max"], 15)
            self.assertFalse(app.caps["bunny"])
            app.submit(dict(action="trial_plan", config=cfg))
            app.worker.join(2)
            self.assertEqual(app.task["code"], "manual_inference")
            self.assertEqual(app.config["inference"], opts)
            app.submit(dict(action="plan", config=self.cfg))
            app.worker.join(2)
            self.assertIn("--bunny-state", preview.call_args.args[0])
            self.assertEqual(app.bunny["trial"], "approved")
        wide = studio_runtime.normalize(dict(inference=dict(opts, lookup=30)))
        self.assertEqual(wide["inference"]["lookup"], 30)
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.normalize(dict(inference=dict(opts, lookup=31)))
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(cfg, dict(plan, lookup_max=7))

    def test_guarded_single_gpu_choice_and_reset(self):
        opts = dict(model_id=studio_runtime.QWEN, matmul="guarded")
        cfg = studio_runtime.normalize(dict(self.cfg, inference=opts))
        cmd = studio_runtime.serve_args(self.ae, cfg)
        self.assertEqual(cmd[cmd.index("--matmul")+1], "guarded")
        self.assertEqual(cmd[cmd.index("--projection-cache-mib")+1], "auto")
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.normalize(dict(self.cfg, inference=dict(opts, prefill_helper=True, window=4096)))
        studio_runtime.reset_matmul(cfg, [])
        self.assertEqual(studio_runtime.matmul(cfg), "strict")

    def test_qwen_mixed_preview_and_start_share_one_grant(self):
        for recipe in (None, "guarded"):
            with self.subTest(native_choice=recipe):
                self.check_mixed_grant(recipe)

    def check_mixed_grant(self, recipe):
        qwen, mode = studio_runtime.QWEN, recipe or studio_runtime.PERFORMANCE
        cards = [dict(card, sm=89) for card in CARDS]
        cfg = dict(self.cfg, inference=dict(model_id=qwen, matmul=mode))
        plan = dict(model_id=qwen, matmul=mode, sgemm=True, parallel=1, prefill_window=1024,
                    stages=[dict(gpu=0, bytes=6 << 30)], vram_bytes=6 << 30, codec_policy="baseline",
                    mtp_max=2, adaptive_mtp=True, lookup_max=7)
        if recipe:
            plan["boost_matmul"] = recipe
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server +cublas", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "--matmul strict|" + mode)), \
                patch.object(studio_runtime, "preview", return_value=plan) as preview, \
                patch.object(studio_runtime, "Service") as service:
            app = studio_server.Studio(self.ae, self.root)
            def act(action):
                app.submit(dict(action=action, config=cfg))
                app.worker.join(2)
                return app.task
            self.assertEqual(act("start")["code"], "preview_required")
            self.assertEqual(act("plan")["status"], "done", app.task)
            self.assertFalse(app.caps["bunny"])
            self.assertEqual(app.caps["performance_mode"], mode)
            command = preview.call_args.args[0]
            self.assertEqual(command[command.index("--matmul")+1], mode)
            self.assertEqual(command.count("--sgemm"), 1)
            self.assertNotIn("--bunny-state", command)
            self.assertEqual(act("trial_plan")["code"], "manual_inference")
            svc = service.return_value
            svc.model = dict(id=qwen, model_id=qwen, matmul=mode)
            svc.start.return_value = dict(plan, prefill_window=512)
            self.assertEqual(act("start")["code"], "matmul_mismatch")
            svc.close.assert_called_once()
            self.assertIsNone(app.service)
            self.assertEqual(act("start")["code"], "preview_required")
            self.assertEqual(act("plan")["status"], "done", app.task)
            svc.start.return_value = plan
            self.assertEqual(act("start")["status"], "done", app.task)
            self.assertEqual(service.call_args.args[1], command)
            svc.restart_required, svc.config = False, app.config
            self.assertFalse(app.requires_restart(svc))
            app.config = self.cfg
            self.assertTrue(app.requires_restart(svc))
        for change in (dict(matmul="strict"), dict(sgemm=False), dict(vram_bytes=9 << 30),
                       dict(stages=[dict(gpu=1, bytes=6 << 30)])):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.check_inference(studio_runtime.normalize(cfg), dict(plan, **change))

    def test_qwen_preset_keeps_budgets_without_transferring_permission(self):
        cards = [dict(card, name="fixture") for card in CARDS]
        opts = dict(model_id=studio_runtime.QWEN, matmul=studio_runtime.PERFORMANCE, wide_cache=True, lookup=7)
        cfg = studio_runtime.configuration(dict(self.cfg, inference=opts), HOST, cards)
        self.assertEqual(studio_runtime.serve_args(self.ae, cfg).count("--sgemm"), 1)
        library = studio_presets.Presets(self.root)
        library.save("reading", cfg, studio_runtime.QWEN, cards)
        intent = library.catalog()[0]["portable"]
        self.assertEqual(intent["inference"]["matmul"], studio_runtime.PERFORMANCE)
        for restored, notes in (library.load("reading", cards), studio_presets.migrate(intent)):
            self.assertEqual(studio_runtime.matmul(restored), "strict")
            self.assertTrue(any("已回到日用" in note for note in notes))
            self.assertTrue(restored["inference"]["wide_cache"])
            self.assertEqual(restored["inference"]["lookup"], 7)
        default = studio_runtime.normalize(dict(self.cfg, inference=dict(model_id=studio_runtime.QWEN, matmul="strict")))
        self.assertEqual(default["inference"], {})
        for change in (dict(gpus=[dict(gpu=i, vram_mib=7000) for i in (0, 1)]), dict(codec_policy="joint"),
                       dict(inference=dict(opts, matmul="fast")), dict(inference=dict(opts, model_id=studio_runtime.FLASH)),
                       dict(inference=dict(opts, prefill_helper=True, wide_cache=False))):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration({**cfg, **change}, HOST, cards)

    def test_qwen_single_wide_cache_is_optional_and_portable(self):
        cards = [dict(card, name="fixture") for card in CARDS]
        opts = dict(model_id=studio_runtime.QWEN, mtp="auto", lookup=15, wide_cache=True)
        cfg = studio_runtime.configuration(dict(self.cfg, inference=opts), HOST, cards)
        cmd = studio_runtime.serve_args(self.ae, cfg)
        for flag, value in (("--window", "4096"), ("--projection-cache-mib", "auto"),
                            ("--goal", "balanced"), ("--mtp", "auto"), ("--lookup", "15")):
            self.assertEqual(cmd[cmd.index(flag)+1], value)
        self.assertNotIn("--prefill-helper", cmd)
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.serve_args(self.ae, cfg, self.root)
        plan = dict(model_id=studio_runtime.QWEN, adaptive_mtp=True, mtp_max=2, lookup_max=15,
                    prefill_window=4096, projection_cache_bytes=0)
        studio_runtime.check_inference(cfg, plan)
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(cfg, dict(plan, prefill_window=1024))
        library = studio_presets.Presets(self.root)
        library.save("wide", cfg, studio_runtime.QWEN, cards)
        self.assertEqual(library.load("wide", cards)[0], cfg)
        intent = library.catalog()[0]["portable"]
        migrated, _ = studio_presets.migrate(intent)
        self.assertEqual((migrated["inference"], migrated["gpus"]), (opts, []))
        off = studio_runtime.normalize(dict(cfg, inference=dict(opts, wide_cache=False)))
        self.assertEqual(off["inference"], dict(model_id=studio_runtime.QWEN, mtp="auto", lookup=15))
        for flag in ("--window", "--projection-cache-mib"):
            self.assertNotIn(flag, studio_runtime.serve_args(self.ae, off))
            self.assertNotIn(flag, studio_runtime.serve_args(self.ae, self.cfg))
        for change in (dict(gpus=[dict(gpu=i, vram_mib=7000) for i in (0, 1)]), dict(context=2048),
                       dict(goal="ttft"), dict(codec_policy="joint"), dict(inference=dict(opts, prefill_helper=True)),
                       dict(inference=dict(opts, model_id=studio_runtime.BONSAI27))):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration({**cfg, **change}, HOST, cards)

    def test_qwen_batch_verify_is_opt_in_and_combines_with_wide_cache(self):
        opts = dict(model_id=studio_runtime.QWEN, mtp="auto", lookup=7, batch_verify=True)
        raw = dict(self.cfg, inference=opts, parallel=8)
        cfg = studio_runtime.configuration(dict(raw, inference=dict(opts, wide_cache=True)), HOST, CARDS)
        lead = studio_runtime.configuration(dict(cfg, goal="decode"), HOST, CARDS)
        command = studio_runtime.serve_args(self.ae, lead)
        self.assertEqual(command[command.index("--goal")+1], "decode")
        self.assertEqual(command[command.index("--window")+1], "4096")
        self.assertIn("--batch-verify", command)
        args = studio_runtime.serve_args(self.ae, cfg)
        self.assertEqual(args.count("--batch-verify"), 1)
        self.assertIn("--sgemm", args)
        for flag, value in (("--parallel", "8"), ("--window", "4096"), ("--mtp", "auto"), ("--lookup", "7")):
            self.assertEqual(args[args.index(flag)+1], value)
        plan = dict(model_id=studio_runtime.QWEN, adaptive_mtp=True, mtp_max=2, lookup_max=7,
                    prefill_window=4096, batch_verify=True)
        studio_runtime.check_inference(cfg, plan)
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(cfg, dict(plan, batch_verify=False))
        intent = studio_presets.portable(dict(config=cfg, model_id=studio_runtime.QWEN))
        self.assertEqual(studio_presets.migrate(intent)[0]["inference"], cfg["inference"])
        off = studio_runtime.normalize(dict(raw, inference=dict(opts, batch_verify=False)))
        self.assertNotIn("--batch-verify", studio_runtime.serve_args(self.ae, off))
        for source in (dict(opts, mtp="0"), dict(opts, lookup=0)):
            studio_runtime.configuration(dict(raw, parallel=2, inference=source), HOST, CARDS)
        for change in (dict(parallel=1), dict(gpus=[dict(gpu=i, vram_mib=6200) for i in (0, 1)]),
                       dict(inference=dict(opts, mtp="0", lookup=0)), dict(inference=dict(opts, batch_verify=1)),
                       dict(inference=dict(opts, prefill_helper=True)), dict(inference=dict(opts, model_id=studio_runtime.BONSAI27))):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration({**raw, **change}, HOST, CARDS)

    def test_qwen_replicas_require_two_private_resident_groups(self):
        opts = dict(model_id=studio_runtime.QWEN, replica_lanes=6)
        cards = [dict(c, name="fixture", vram_bytes=48 << 30) for c in CARDS]
        cfg = dict(self.cfg, inference=opts, parallel=8, context=16384, cores=3,
                   gpus=[dict(gpu=i, vram_mib=45056) for i in (0, 1)])
        cfg = studio_runtime.configuration(cfg, HOST, cards)
        cmd = studio_runtime.serve_args(self.ae, cfg)
        self.assertEqual([cmd[i+1] for i, k in enumerate(cmd) if k == "--replica"], ["1:6:4096", "1:2:2048"])
        self.assertFalse({"--goal", "--window", "--bunny-state"} & set(cmd))
        self.assertIn("--batch-verify", cmd)
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.serve_args(self.ae, cfg, profile="default")
        for change in (dict(kv_pool_tokens=16384), dict(parallel=7), dict(context=2048),
                       dict(inference=dict(opts, prefill_helper=True)), dict(inference=dict(opts, replica_lanes=7))):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration({**cfg, **change}, HOST, cards)
        intent = studio_presets.portable(dict(config=cfg, model_id=studio_runtime.QWEN))
        self.assertNotIn("inference", intent)
        self.assertFalse(studio_presets.migrate(dict(intent, inference=opts))[0]["inference"])
        common = dict(model_id=studio_runtime.QWEN, matmul="strict", context_per_lane=16384,
                      batch_decode=True, batch_verify=True, sgemm=True, adaptive_mtp=True, lookup_max=7,
                      resident_expert_layers=40, max_expert_h2d_per_step=0, kv_pool_tokens=0)
        stages = [dict(replica=i, gpu=i, begin=0, end=40, bytes=40 << 30) for i in (0, 1)]
        groups = [dict(common, replica=i, parallel=n, prefill_window=w, codec_policy="baseline",
                       cores=2-i, ram_limit_bytes=4 << 30, pinned_limit_bytes=256 << 20, ple_mapping_bytes=0,
                       pinned_bytes=16 << 20, peak_pinned_bytes=24 << 20, stages=[stages[i]], vram_bytes=40 << 30)
                  for i, n, w in ((0, 6, 4096), (1, 2, 2048))]
        plan = dict(common, replica_count=2, parallel=8, replicas=groups, stages=stages,
                    vram_bytes=80 << 30, peak_pinned_bytes=40 << 20, pinned_bytes=32 << 20)
        studio_runtime.check_inference(cfg, dict(plan, parallel_load=True, peak_pinned_bytes=48 << 20))
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(cfg, dict(plan, parallel_load=True))
        studio_runtime.check_inference(cfg, plan)
        for change in (dict(prefill_window=4096), dict(cores=2), dict(resident_expert_layers=39),
                       dict(stages=[dict(stages[1], gpu=0)]), dict(stages=[dict(stages[1], kv_loan_slots=1)])):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.check_inference(cfg, dict(plan, replicas=[groups[0], dict(groups[1], **change)]))

        for first in (2, 3):
            four = studio_runtime.configuration(dict(cfg, parallel=4, inference=dict(opts, replica_lanes=first)), HOST, cards)
            cmd = studio_runtime.serve_args(self.ae, four)
            self.assertEqual(cmd[cmd.index("--parallel")+1], "4")
            self.assertEqual(cmd[-4:], ["--replica", f"1:{first}:4096", "--replica", f"1:{4-first}:2048"])
            pair = [dict(groups[0], parallel=first),
                    dict(groups[1], parallel=4-first, batch_verify=first == 2, batch_decode=first == 2)]
            studio_runtime.check_inference(four, dict(plan, parallel=4, replicas=pair))
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.check_inference(four, dict(plan, replicas=pair))
        extra = dict(gpu=2, vram_mib=45056)
        for change in (dict(parallel=8), dict(inference=opts), dict(inference=dict(opts, replica_count=3)),
                       dict(gpus=[*cfg["gpus"], extra])):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration(dict(four, **change), HOST, [*cards, dict(gpu=2)])

    def test_qwen_third_replica_is_an_explicit_single_lane(self):
        opts = dict(model_id=studio_runtime.QWEN, replica_lanes=5, replica_count=3)
        cards = [dict(gpu=i, pci=str(i), name="fixture", vram_bytes=48 << 30) for i in range(4)]
        host = dict(HOST, physical_cores=8)
        cfg = dict(self.cfg, inference=opts, parallel=8, cores=8,
                   gpus=[dict(gpu=i, vram_mib=45056) for i in (0, 3, 2, 1)])
        cfg = studio_runtime.configuration(cfg, host, cards)
        cmd = studio_runtime.serve_args(self.ae, cfg)
        self.assertEqual(cmd[-6:], ["--replica", "1:5:4096", "--replica", "2:2:2048", "--replica", "1:1:2048"])
        three = studio_runtime.configuration(dict(cfg, gpus=cfg["gpus"][:3],
                                                  inference=dict(opts, replica_lanes=4)), host, cards)
        self.assertEqual(studio_runtime.serve_args(self.ae, three)[-5::2], ["1:4:4096", "1:3:2048", "1:1:2048"])
        for change in (dict(cores=2), dict(gpus=cfg["gpus"][:2]), dict(inference=dict(opts, replica_lanes=6)),
                       dict(inference=dict(opts, replica_count=4)), dict(inference=dict(opts, matmul="staged"))):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration(dict(cfg, **change), host, cards)

        common = dict(model_id=studio_runtime.QWEN, matmul="strict", context_per_lane=cfg["context"], kv_pool_tokens=0,
                      sgemm=True, adaptive_mtp=True, lookup_max=7, resident_expert_layers=40, max_expert_h2d_per_step=0)
        stages = [dict(replica=i, gpu=g, begin=a, end=b, bytes=20 << 30)
                  for i, g, a, b in ((0, 0, 0, 40), (1, 2, 0, 10), (1, 3, 10, 40), (2, 1, 0, 40))]
        groups = [dict(common, replica=i, parallel=n, prefill_window=2048 if i else 4096, codec_policy="baseline",
                       batch_decode=n > 1, batch_verify=n > 1, cores=(3, 3, 2)[i], pinned_bytes=0, peak_pinned_bytes=0,
                       ram_limit_bytes=(8 << 30)//3 + (i < 2), pinned_limit_bytes=(512 << 20)//3 + (i < 2),
                       stages=[s for s in stages if s["replica"] == i], vram_bytes=(40 if i == 1 else 20) << 30)
                  for i, n in enumerate((5, 2, 1))]
        plan = dict(common, replica_count=3, parallel=8, replicas=groups, stages=stages, batch_decode=True,
                    batch_verify=True, vram_bytes=80 << 30, pinned_bytes=0, peak_pinned_bytes=0, parallel_load=True)
        studio_runtime.check_inference(cfg, plan)
        for change in (dict(batch_decode=True), dict(batch_verify=True), dict(cores=3), dict(context_per_lane=4096),
                       dict(pinned_limit_bytes=groups[0]["pinned_limit_bytes"]), dict(resident_expert_layers=39)):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.check_inference(cfg, dict(plan, replicas=[*groups[:2], dict(groups[2], **change)]))

        with patch.object(studio_runtime, "inventory", return_value=("fixture +server +cublas", cards, host)):
            app = studio_server.Studio(self.ae, self.root)
        app.features = studio_runtime.engine_features("--replica GPUs:lanes:window --replica GPUs:lanes:window")
        self.assertTrue(app.supports_replicas())
        self.assertFalse(app.supports_replicas(3))
        app.features = studio_runtime.engine_features("--replica GPUs:lanes:window ... (2+ groups, strict Qwen4)")
        self.assertTrue(app.supports_replicas(3))
        app.store.save("three", cfg, studio_runtime.QWEN, cards)
        self.assertEqual(app.store.load("three", cards)[0]["inference"], opts)
        self.assertNotIn("inference", app.store.catalog()[0]["portable"])

    def test_staged_helpers_check_each_cut_and_budget(self):
        model, mode = studio_runtime.QWEN, studio_runtime.PERFORMANCE
        cards = [dict(name="fixture", gpu=i, pci=str(i), sm=sm, vram_bytes=32 << 30)
                 for i, sm in enumerate((89, 70, 89, 89))]
        opts = dict(model_id=model, prefill_helper=True, window=4096, matmul=mode)
        cfg = dict(self.cfg, gpus=[dict(gpu=i, vram_mib=8192) for i in (0, 2, 1, 3)],
                   inference=opts, context=32768, codec_policy="phase")
        stages = [dict(gpu=0, begin=0, end=40, bytes=8 << 30)]
        head = dict(gpu=2, layers=7, minimum_tokens=16384, min_step=4096, bytes=3 << 30, following=[
            dict(gpu=1, begin=7, end=20, bytes=5 << 30), dict(gpu=3, begin=20, end=24, bytes=2 << 30)])
        plan = dict(model_id=model, stages=stages, prefill_helper=head, prefill_window=4096,
                    codec_policy="phase", codec_decision="resident", flash_fused_fp32=False,
                    sgemm=True, matmul=mode, resident_expert_layers=40, vram_bytes=18 << 30,
                    adaptive_mtp=False, mtp_max=0, lookup_max=0)
        bad = [dict(gpu=1, begin=7, end=21, bytes=5 << 30), dict(gpu=3, begin=21, end=24, bytes=2 << 30)]
        for change in (dict(cuts=[7, 21, 24]), dict(window=2048), dict(batch_verify=True)):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration(dict(cfg, inference=dict(opts, **change)), HOST, cards)
        normalized = studio_runtime.configuration(cfg, HOST, cards)
        for change in (dict(prefill_helper=dict(head, following=bad)), dict(resident_expert_layers=39),
                       dict(stages=[dict(stages[0], bytes=9 << 30)], vram_bytes=19 << 30), dict(batch_verify=True)):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.check_inference(normalized, dict(plan, **change), cards)
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server +cublas", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "--prefill-helper --matmul " + mode)), \
                patch.object(studio_runtime, "preview", return_value=plan) as preview, \
                patch.object(studio_runtime, "Service") as service:
            app = studio_server.Studio(self.ae, self.root)
            service.return_value.model = dict(id=model, model_id=model, matmul=mode)
            service.return_value.start.return_value = plan
            for action in ("plan", "start"):
                app.submit(dict(action=action, config=cfg))
                app.worker.join(2)
                self.assertEqual(app.task["status"], "done", app.task)
            preview.assert_called_once()
            self.assertFalse(app.caps["bunny"])
            command = preview.call_args.args[0]
            self.assertEqual(service.call_args.args[1], command)
            self.assertEqual(command.count("--sgemm"), 1)
            self.assertIn("--prefill-helper", command)
            for key, value in (("--matmul", mode), ("--codec-policy", "phase"), ("--window", "4096")):
                self.assertEqual(command[command.index(key)+1], value)
            app.preset("save_config", dict(name="relay", config=app.config))
            restored, _ = app.store.load("relay", cards)
            self.assertEqual(studio_runtime.matmul(restored), "strict")
            self.assertTrue(restored["inference"]["prefill_helper"])

    def test_prefill_chain_uses_one_order_for_plan_command_and_start(self):
        cards = [dict(name="fixture", sm=89, gpu=i, pci=f"0{i}:00.0", vram_bytes=32 << 30) for i in range(4)]
        grants = [dict(gpu=i, vram_mib=24000) for i in (3, 1, 2, 0)]
        opts = dict(model_id=studio_runtime.QWEN, prefill_helper=True, window=4096, mtp="auto", lookup=7)
        cfg = dict(self.cfg, inference=opts, gpus=grants, context=65536, parallel=4, kv_pool_tokens=65536)
        head = dict(gpu=1, layers=7, minimum_tokens=16384, following=[
            dict(gpu=2, begin=7, end=13), dict(gpu=0, begin=13, end=22)])
        plan = dict(model_id=studio_runtime.QWEN, stages=[dict(gpu=3, begin=0, end=40)], prefill_helper=head,
                    prefill_window=4096, mtp_max=2, adaptive_mtp=True, lookup_max=7)
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="1,3,0,2", AE_CONTROL_KEY="secret"), \
                patch.object(studio_runtime, "inventory", return_value=("fixture +server", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "--prefill-helper")), \
                patch.object(studio_runtime, "preview", return_value=plan) as preview, \
                patch.object(studio_runtime, "Service") as service:
            app = studio_server.Studio(self.ae, self.root, api_key="secret")

            def act(action):
                app.submit(dict(action=action, config=cfg))
                app.worker.join(2)
                return app.task

            self.assertEqual(act("plan")["status"], "done", app.task)
            self.assertTrue(app.caps["prefill_helper"])
            self.assertFalse(app.caps["bunny"])
            self.assertEqual(app.hints[0]["code"], "helper_experiment")
            command = app.snapshot()["command"]
            self.assertIn("--prefill-helper --projection-cache-mib auto --window 4096", command)
            self.assertIn("--plan", command)
            self.assertIn("'1,3,0,2'", command)
            self.assertNotIn("secret", command)
            self.assertNotIn("--split", command)
            self.assertEqual(act("trial_plan")["code"], "unsupported_devices")
            app.preset("save_config", dict(name="long", config=app.config))
            portable = app.presets[0]["portable"]
            self.assertNotIn("command", portable)
            self.assertNotIn("gpus", portable)
            self.assertEqual(portable["inference"], dict(opts, split=None))
            service.return_value.start.return_value = plan
            service.return_value.model = {"id": studio_runtime.QWEN}
            self.assertEqual(act("start")["status"], "done", app.task)
            args = service.call_args.args[1]
            self.assertEqual(args, preview.call_args.args[0])
            self.assertEqual([args[i+1] for i, arg in enumerate(args) if arg == "--gpu"], ["3", "1", "2", "0"])
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(app.config, dict(plan, prefill_helper=dict(head, following=[])))
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.configuration(dict(cfg, inference=dict(opts, split=14)), HOST, cards)

    def test_prefill_split_and_trigger(self):
        opts = dict(model_id=studio_runtime.QWEN, prefill_helper=True, split=14)
        cfg = dict(self.cfg, inference=opts, gpus=[dict(gpu=i, vram_mib=7000) for i in (1, 0)])
        config = studio_runtime.configuration(cfg, HOST, CARDS)
        args = studio_runtime.serve_args(self.ae, config)
        self.assertEqual(args[args.index("--split")+1], "14")
        self.assertNotIn("--window", args)
        phase = studio_runtime.configuration(dict(cfg, codec_policy="phase", inference=dict(opts, window=4096)), HOST, CARDS)
        args = studio_runtime.serve_args(self.ae, phase, model_id=studio_runtime.QWEN)
        self.assertEqual(args.count("--projection-cache-mib"), 1)
        self.assertEqual(args[args.index("--handoff")+1], "adaptive")
        self.assertEqual(studio_bunny.prefill_notes(config, {"prefill_helper": {"minimum_tokens": 8192}})[0]["code"],
                         "helper_context")
        for change in (dict(cores=1), dict(codec_policy="joint"), dict(inference=dict(opts, split=40)),
                       dict(inference=dict(opts, window=127)), dict(inference=dict(opts, prefill_helper=False))):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration({**cfg, **change}, HOST, CARDS)
        cmd = studio_runtime.preview_command([self.ae, "serve", "model's ’$dir"])
        self.assertIn("'model''s ’’$dir'", cmd)

    def test_prefill_advice_survives_stop_and_requires_new_plan(self):
        cards = [dict(name="fixture", sm=89, gpu=i, pci=f"0{i}:00.0", vram_bytes=32 << 30) for i in range(3)]
        grants = [dict(gpu=i, vram_mib=24000) for i in (0, 2, 1)]
        opts = dict(model_id=studio_runtime.QWEN, prefill_helper=True, window=4096)
        cfg = dict(self.cfg, inference=opts, gpus=grants, context=65536)
        head = dict(gpu=2, layers=7, minimum_tokens=16384, following=[dict(gpu=1, begin=7, end=20)])
        plan = dict(model_id=studio_runtime.QWEN, stages=[dict(gpu=0, begin=0, end=40)], prefill_helper=head,
                    prefill_window=4096, mtp_max=2, adaptive_mtp=True, lookup_max=7, sgemm=True)
        read = dict(id="first", reason="stop", input_tokens=31926, cached_tokens=0, prompt_ms=5080,
                    helper_stages_ms=[3373, 4074], suffix_stage_ms=3279, handoff_ms=80, handoff_bytes=707510272)
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "--prefill-helper --prefill-cut N")) as probe, \
                patch.object(studio_runtime, "preview", return_value=plan) as preview, \
                patch.object(studio_runtime, "Service") as service:
            app = studio_server.Studio(self.ae, self.root)

            def act(action, config=cfg):
                app.submit(dict(action=action, config=config))
                app.worker.join(2)
                return app.task

            self.assertEqual(act("plan")["status"], "done")
            svc = service.return_value
            svc.start.return_value = plan
            svc.model = {"id": studio_runtime.QWEN}
            svc.snapshot.return_value = dict(service=dict(status="ok", config=app.config, plan=plan), recent=[read])
            self.assertEqual(act("start")["status"], "done")
            advice = app.snapshot()["prefill_advice"]
            self.assertTrue(advice["automatic"])
            self.assertIs(advice, app.snapshot()["prefill_advice"])
            self.assertEqual(act("stop")["status"], "done")
            self.assertEqual(app.snapshot()["prefill_advice"], advice)
            cuts = advice["candidates"][0]["cuts"]
            manual = dict(cfg, inference=dict(opts, cuts=cuts))
            self.assertEqual(act("start", manual)["code"], "preview_required")
            self.assertIsNone(app.snapshot()["prefill_advice"])
            self.assertEqual(act("plan", manual)["code"], "helper_mismatch")
            preview.return_value = dict(plan, prefill_helper=dict(head, following=[dict(gpu=1, begin=7, end=18)]))
            self.assertEqual(act("plan", manual)["status"], "done")
            self.assertIn("--prefill-cut 7 --prefill-cut 18", app.snapshot()["command"])
            app.preset("save_config", dict(name="cuts", config=app.config))
            self.assertEqual(app.presets[0]["portable"]["inference"]["cuts"], cuts)
            probe.return_value = (cards, "--prefill-helper")
            self.assertEqual(act("plan", manual)["code"], "unsupported_cuts")
            preview.return_value = plan
            self.assertEqual(act("plan")["status"], "done")
            self.assertFalse(app.caps["prefill_cuts"])
            self.assertNotIn("--prefill-cut", app.snapshot()["command"])
        for change in (dict(cuts=[10, 9]), dict(cuts=[7, 18], split=7), dict(cuts=[5, 12, 22])):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration(dict(cfg, inference={**opts, **change}), HOST, cards)

    def test_offline_trial_requires_explicit_activation_and_rollback(self):
        class Fixture:
            def __init__(self, args):
                self.a, self.scope = args, {"limits": {"context": args.context}}
                self.started = bunny.clock()
                self.end = self.started + args.seconds

            def plan(self, name):
                return dict(bunny_profile=name, stages=[dict(gpu=0)], prefill_window=1024 if name == "default" else 4096)

            def measure(self, name, path):
                speed = 1 if name == "default" else 1.1
                stats = dict(sampled_tokens=4, finish=["stop", "stop"], total_ms=1000/speed,
                             decode_tps=100*speed, prefill_tps=1200*speed, ttft_ms=50/speed,
                             fresh_prefill_tps=1300*speed, follow_ms=20/speed)
                return dict(profile=name, input=path.name, output="same", plan=self.plan(name),
                            stats=stats, seconds=.1, turns=[dict(input_tokens=300, reason="stop")])

        def act(action, **extra):
            app.submit(dict(action=action, **extra))
            app.worker.join(3)
            self.assertEqual(app.task["status"], "done", app.task)
            return app.task["result"]

        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", CARDS, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(CARDS, "")), \
                patch.object(studio_runtime, "preview", return_value={"model_id": studio_bunny.MODEL}) as preview, \
                patch.object(bunny, "Session", Fixture):
            app = studio_server.Studio(self.ae, self.root)
            cfg = dict(self.cfg, goal="decode")
            act("plan", config=cfg)
            args = dict(config=cfg, candidate="wide", max_runs=6)
            self.assertEqual(act("trial_plan", **args)["screening_order"], ["default", "wide"])
            result = act("trial", **args)
            self.assertEqual(result["decision"]["status"], "eligible")
            self.assertEqual(len(result["runs"]), 6)
            self.assertEqual(app.bunny["revision"], 0)
            estimate = act("trial_plan", **args)
            self.assertEqual(estimate["history"]["trial"], result["trial"])
            self.assertEqual(estimate["selection"]["estimated_seconds"], .66)
            self.assertEqual(act("activate", trial=result["trial"], expect=0)["profile"], "wide")
            act("plan", config=cfg)
            self.assertIn("--bunny-state", preview.call_args.args[0])
            self.assertEqual(app.bunny["previous"]["profile"], "default")
            self.assertEqual(act("rollback", expect=1)["profile"], "default")
            self.assertEqual(app.bunny["revision"], 2)
            act("plan", config=cfg)
            self.assertEqual(preview.call_args.args[0][-2:], ["--goal", "decode"])
            preview.return_value = {"model_id": "other"}
            act("plan", config=cfg)
            self.assertFalse(app.caps["bunny"])

    def test_chat_history_accepts_only_complete_plain_text_turns(self):
        pair = [dict(role="user", content="第一问"), dict(role="assistant", content="第一答")]
        self.assertEqual(len(studio_runtime.chat_messages("继续", pair*32)), 65)
        for invalid in (None, pair[:1], pair[::-1], pair*33, [dict(pair[0], role="system"), pair[1]],
                        [pair[0], dict(pair[1], role="tool")], [pair[0], dict(pair[1], tool_calls=[])],
                        [pair[0], dict(pair[1], reasoning_content="private")],
                        [pair[0], dict(pair[1], content="   ")], [dict(pair[0], content=["text"]), pair[1]]):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.chat_messages("继续", invalid)
        error = studio_runtime.Error("context_length_exceeded",
                                     "Requested token count exceeds the context window of 128 tokens "
                                     "(input 110 + requested output 24).")
        self.assertIn("输入 110 加输出上限 24 超过 128", str(studio_runtime.explain(error)))

    def chat_fixture(self):
        sent = []

        class Local:
            chat = studio_runtime.Service.chat
            plan = {}
            incarnation = "test-service"
            config = dict(max_tokens=64)
            model = dict(id=studio_runtime.QWEN, reasoning_efforts=["off", "high"],
                         response_formats=["text", "json_object"])

            def response(self, route, body, timeout):
                sent.append(body)
                thinking = body["reasoning_effort"] == "high"
                output = '{"answer":42}' if "response_format" in body else "42"
                deltas = [{"content": ""}]
                if thinking:
                    deltas.append({"reasoning_content": "private fragment"})
                deltas.append({"content": output})
                chunks = [{"choices": [{"delta": d}]} for d in deltas]
                chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}]})
                chunks.append({"usage": {"completion_tokens_details": {"reasoning_tokens": 7 if thinking else 0}}})
                data = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
                reply = io.BytesIO(data.encode() + b"data: [DONE]\n\n")
                reply.getheader = lambda name: "fixture"
                return reply

        app = studio_server.Studio(self.root / "missing", self.root)
        app.service = Local()

        def ask(**options):
            app.submit(dict(action="chat", text="6 × 7", **options))
            app.worker.join(2)
            return app.task

        return app, sent, ask

    def test_chat_effort_and_json_follow_loaded_capabilities(self):
        app, sent, ask = self.chat_fixture()
        with patch.object(app, "update", wraps=app.update) as progress:
            task = ask(reasoning_effort="high")
            events = [call.args[0] for call in progress.call_args_list]
        self.assertTrue(any(r["thinking"] and not r["text"] for r in events))
        self.assertFalse(task["result"]["thinking"])
        self.assertEqual(task["result"]["text"], "42")
        self.assertTrue(all(r["first_answer_ms"] is None for r in events if r["thinking"]))
        self.assertGreaterEqual(task["result"]["first_answer_ms"], 0)
        self.assertEqual(task["result"]["usage"]["completion_tokens_details"]["reasoning_tokens"], 7)
        self.assertNotIn("private fragment", json.dumps([events, task]))
        self.assertNotIn("response_format", sent[-1])
        self.assertEqual(ask(response_format="json_object")["result"]["text"], '{"answer":42}')
        self.assertEqual(sent[-1]["response_format"], {"type": "json_object"})
        self.assertEqual(sent[-1]["messages"], [dict(role="user", content="6 × 7")])
        self.assertEqual(ask(reasoning_effort="low")["code"], "unsupported_effort")
        self.assertEqual(ask(reasoning_effort="high", response_format="json_object")["code"], "json_requires_off")
        app.service.model = dict(app.service.model, json_with_reasoning=True)
        result = ask(reasoning_effort="high", response_format="json_object")["result"]
        self.assertEqual(result["text"], '{"answer":42}')
        self.assertEqual(sent[-1]["reasoning_effort"], "high")
        self.assertEqual(sent[-1]["response_format"], {"type": "json_object"})
        app.service.model = {"id": studio_runtime.FLASH}
        self.assertEqual(ask(reasoning_effort="high")["code"], "unsupported_effort")
        self.assertEqual(ask(response_format="json_object")["code"], "unsupported_format")
        self.assertEqual(len(sent), 3)

    def test_bonsai_preserves_empty_thought_tags_for_cached_chat(self):
        app, sent, ask = self.chat_fixture()
        app.service.model = dict(app.service.model, id=studio_runtime.BONSAI27)
        ask()
        self.assertTrue(sent[-1]["chat_template_kwargs"]["preserve_thinking"])
        ask(reasoning_effort="high")
        self.assertNotIn("chat_template_kwargs", sent[-1])

    def test_chat_sampling_uses_loaded_plan(self):
        app, sent, ask = self.chat_fixture()
        app.service.model.update(json_with_reasoning=True)
        opts = dict(temperature=.7, top_k=0, top_p=.95, seed=2**32-1)
        history = [dict(role="user", content="上一问"), dict(role="assistant", content="上一答")]
        self.assertEqual(ask(**opts, history=history, incarnation=app.service.incarnation,
                             reasoning_effort="high", response_format="json_object")["status"], "done")
        self.assertEqual({key: sent[-1][key] for key in opts}, opts)
        self.assertEqual(sent[-1]["messages"][:-1], history)
        self.assertEqual(sent[-1]["reasoning_effort"], "high")
        self.assertEqual(sent[-1]["response_format"], {"type": "json_object"})
        for bad in (dict(temperature=True), dict(temperature=2.1), dict(top_p=0), dict(top_p=float("nan")),
                    dict(top_k=-1), dict(top_k=3.5), dict(seed=False), dict(seed=2**32)):
            self.assertEqual(ask(**bad)["code"], "invalid_sampling")
        self.assertEqual(ask(tools=[])["code"], "invalid_chat")
        app.service.model = dict(id=studio_runtime.FLASH)
        app.service.plan = dict(flash_draft_bytes=1024, flash_rt_sampling=False)
        self.assertEqual(ask(**opts)["code"], "flash_rt_greedy")
        self.assertEqual(len(sent), 1)
        self.assertEqual(ask()["status"], "done")
        self.assertEqual(sent[-1]["temperature"], 0)
        self.assertEqual(ask(temperature=2, top_k=1)["status"], "done")
        app.service.plan["flash_rt_sampling"] = True
        self.assertEqual(ask(**opts)["status"], "done")
        self.assertEqual({key: sent[-1][key] for key in opts}, opts)

    def test_flash_rt_chain_is_local_and_plan_bound(self):
        cards = [dict(c, sm=89, name="fixture") for c in CARDS]
        opts = dict(model_id=studio_runtime.FLASH, graph=True, checkpoint_mib=640, draft_dir=str(self.root), rt_chain=True)
        cfg = dict(self.cfg, inference=opts, gpus=[dict(gpu=i, vram_mib=6500) for i in (0, 1)])
        off = studio_runtime.normalize(dict(cfg, inference=dict(opts, rt_chain=False)))
        self.assertNotIn("rt_chain", off["inference"])
        for change in (dict(rt_chain=1), dict(draft_dir=""), dict(graph=False)):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration(dict(cfg, inference=dict(opts, **change)), HOST, cards)
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.configuration(cfg, HOST, [cards[0], dict(cards[1], sm=86)])
        old = dict(model_id=studio_runtime.FLASH, graph=True, flash_checkpoint_bytes=640 << 20,
                   flash_draft_bytes=1 << 30, mtp_max=1, resident_expert_layers=48,
                   stages=[dict(gpu=i, bytes=6 << 30, end=24*(i+1)) for i in (0, 1)])
        plan = dict(old, flash_rt_max_proposals=2, mtp_max=2)
        auto = studio_runtime.normalize(dict(cfg, inference=dict(opts, rt_chain="auto")))
        cmd = studio_runtime.serve_args(self.ae, auto)
        self.assertEqual(cmd[cmd.index("--mtp")+1], "auto")
        studio_runtime.check_inference(auto, dict(plan, adaptive_mtp=True))
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(auto, plan)
        for change in (dict(flash_rt_max_proposals=1), dict(mtp_max=1), dict(resident_expert_layers=0),
                       dict(stages=old["stages"][::-1])):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.check_inference(cfg, dict(plan, **change))
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", cards, HOST)) as inventory, \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "--flash-draft DIR")), \
                patch.object(studio_runtime, "preview", side_effect=[old, plan]) as preview, \
                patch.object(studio_runtime, "Service") as service:
            app = studio_server.Studio(self.ae, self.root)
            def act(action, config):
                app.submit(dict(action=action, config=config))
                app.worker.join(2)
                return app.task
            self.assertEqual(act("plan", off)["status"], "done", app.task)
            self.assertEqual(app.caps["flash_rt_max_proposals"], 1)
            self.assertEqual(act("start", cfg)["code"], "preview_required")
            self.assertEqual(act("plan", cfg)["status"], "done", app.task)
            self.assertEqual(app.caps["flash_rt_max_proposals"], 2)
            for call, depth in zip(preview.call_args_list, ("1", "2")):
                cmd = call.args[0]
                self.assertEqual(cmd.count("--mtp"), 1)
                self.assertEqual(cmd[cmd.index("--mtp")+1], depth)
            app.preset("save_config", dict(name="chain", config=app.config))
            self.assertTrue(app.store.load("chain", cards)[0]["inference"]["rt_chain"])
            exported = app.presets[0]["portable"]
            self.assertNotIn("rt_chain", exported["inference"])
            exported["inference"]["rt_chain"] = True
            self.assertNotIn("rt_chain", studio_presets.migrate(exported)[0]["inference"])
            svc = service.return_value
            svc.model, svc.config, svc.restart_required = dict(id=studio_runtime.FLASH), app.config, False
            svc.start.return_value = plan
            self.assertEqual(act("start", cfg)["status"], "done", app.task)
            self.assertEqual(service.call_args.args[1], preview.call_args.args[0])
            inventory.return_value = ("fixture +server", [cards[0], dict(cards[1], pci="03:00.0")], HOST)
            app.refresh()
            self.assertNotIn("rt_chain", app.config["inference"])
            self.assertTrue(app.requires_restart(svc))

    def test_flash_ahead_requires_local_single_stream_rt(self):
        cards = [dict(c, sm=89, name="fixture") for c in CARDS]
        opts = dict(model_id=studio_runtime.FLASH, graph=True, checkpoint_mib=640,
                    draft_dir=str(self.root), rt_chain="auto", ahead=True)
        cfg = dict(self.cfg, inference=opts, codec_policy="phase", gpus=[dict(gpu=i, vram_mib=6500) for i in (0, 1)])
        plan = dict(model_id=studio_runtime.FLASH, graph=True, parallel=1, flash_ahead=True, sgemm=True,
                    codec_policy="phase", flash_fused_fp32=False, codec_decision="resident", prefill_window=1024,
                    flash_checkpoint_bytes=640 << 20, flash_draft_bytes=1 << 30, resident_expert_layers=48,
                    mtp_max=2, adaptive_mtp=True, flash_rt_max_proposals=2,
                    stages=[dict(gpu=i, bytes=6 << 30, end=24*(i+1)) for i in (0, 1)])
        base = dict(plan, codec_policy="baseline", flash_ahead=False)
        off = studio_runtime.normalize(dict(cfg, inference=dict(opts, ahead=False)))
        self.assertNotIn("ahead", off["inference"])
        self.assertNotIn("--flash-ahead", studio_runtime.serve_args(self.ae, off))
        self.assertIsNone(studio_runtime.bunny_owner_options(cfg))
        fixed = dict(cfg, inference=dict(opts, rt_chain=True))
        studio_runtime.check_inference(fixed, dict(plan, adaptive_mtp=False))
        for change in (dict(ahead=1), dict(duet=True), dict(rt_chain=False), dict(graph=False)):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration(dict(cfg, inference=dict(opts, **change)), HOST, cards)
        for change in (dict(codec_policy="baseline"), dict(cores=1)):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration(dict(cfg, **change), HOST, cards)
        for change in (dict(flash_ahead=False), dict(mtp_cost=True), dict(parallel=2), dict(flash_duet=True)):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.check_inference(cfg, dict(plan, **change))
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "--flash-draft DIR")) as probe, \
                patch.object(studio_runtime, "preview", side_effect=[base, plan]) as preview, \
                patch.object(studio_runtime, "Service") as service:
            app = studio_server.Studio(self.ae, self.root)
            def act(action):
                app.submit(dict(action=action, config=cfg))
                app.worker.join(2)
                return app.task
            self.assertEqual(act("plan")["code"], "flash_ahead")
            preview.assert_not_called()
            probe.return_value = (cards, "--flash-draft DIR --flash-ahead")
            self.assertEqual(act("plan")["status"], "done", app.task)
            self.assertTrue(app.caps["flash_ahead_option"])
            self.assertNotIn("--flash-ahead", preview.call_args_list[0].args[0])
            cmd = preview.call_args.args[0]
            self.assertEqual(cmd[cmd.index("--codec-policy")+1], "phase")
            self.assertEqual(cmd.count("--flash-ahead"), 1)
            self.assertEqual(cmd[cmd.index("--temperature")+1], "0")
            app.preset("save_config", dict(name="ahead", config=app.config))
            self.assertTrue(app.store.load("ahead", cards)[0]["inference"]["ahead"])
            self.assertNotIn("ahead", app.store.load("ahead", cards[:1])[0]["inference"])
            exported = app.presets[0]["portable"]
            self.assertNotIn("ahead", exported["inference"])
            exported["inference"]["ahead"] = True
            self.assertNotIn("ahead", studio_presets.migrate(exported)[0]["inference"])
            service.return_value.start.return_value = plan
            service.return_value.model = {"id": studio_runtime.FLASH}
            self.assertEqual(act("start")["status"], "done", app.task)
            self.assertEqual(service.call_args.args[1], cmd)

    def test_flash_duet_is_local_opt_in_and_startup_can_fall_back(self):
        cards = [dict(c, name="fixture") for c in CARDS]
        opts = dict(model_id=studio_runtime.FLASH, graph=True, checkpoint_mib=640, draft_dir=str(self.root), duet=True)
        cfg = dict(self.cfg, inference=opts, gpus=[dict(gpu=i, vram_mib=6500) for i in (0, 1)])
        off = studio_runtime.normalize(dict(cfg, inference=dict(opts, duet=False)))
        self.assertNotIn("duet", off["inference"])
        for change in (dict(duet=1), dict(draft_dir=""), dict(graph=False), dict(checkpoint_mib=0)):
            with self.assertRaises(studio_runtime.Error):
                studio_runtime.configuration(dict(cfg, inference={**opts, **change}), HOST, cards)
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.configuration(dict(cfg, gpus=cfg["gpus"][:1]), HOST, cards)

        rt = dict(model_id=studio_runtime.FLASH, stages=[dict(gpu=i) for i in (0, 1)], graph=True,
                  flash_checkpoint_bytes=640 << 20, flash_draft_bytes=1 << 30, mtp_max=1)
        with self.assertRaises(studio_runtime.Error):
            studio_runtime.check_inference(cfg, rt)
        plan = dict(rt, parallel=2, runtime_submitters=1, flash_duet=True, flash_duet_extra_bytes=8 << 20,
                    flash_duet_peer_prompt=1024, flash_duet_peer_tokens=4096, flash_duet_reason="")
        reason = "insufficient host RAM for the second request"
        running = dict(rt, parallel=1, runtime_submitters=1, flash_duet=False, flash_duet_reason=reason)
        with patch.object(studio_runtime, "inventory", return_value=("fixture +server", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "--flash-draft DIR")) as probe, \
                patch.object(studio_runtime, "preview", return_value=plan) as preview, \
                patch.object(studio_runtime, "Service") as service:
            app = studio_server.Studio(self.ae, self.root)

            def act(action):
                app.submit(dict(action=action, config=cfg))
                app.worker.join(2)
                return app.task

            self.assertEqual(act("plan")["code"], "flash_duet")
            preview.assert_not_called()
            probe.return_value = (cards, "--flash-draft DIR --flash-duet")
            self.assertEqual(act("plan")["status"], "done", app.task)
            self.assertTrue(app.caps["flash_duet_option"])
            command = preview.call_args.args[0]
            self.assertEqual(command.count("--flash-duet"), 1)
            self.assertNotIn("--parallel", command)
            app.preset("save_config", dict(name="RT", config=app.config))
            self.assertTrue(app.store.load("RT", cards)[0]["inference"]["duet"])
            self.assertNotIn("duet", app.presets[0]["portable"]["inference"])
            service.return_value.start.return_value = running
            service.return_value.model = {"id": studio_runtime.FLASH}
            self.assertEqual(act("start")["status"], "done", app.task)
            self.assertEqual(service.call_args.args[1], command)
            self.assertEqual((app.plan["flash_duet"], app.plan["flash_duet_reason"]), (False, reason))

    def test_local_flash_rt_plan_chat_and_portable_privacy(self):
        messages = []

        class Endpoint(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                payload = {"/v1/models": {"data": [{"id": studio_runtime.FLASH}]}, "/health": {"status": "ok"},
                           "/v1/requests": {"requests": [], "recent": [
                               {"reasoning_effort": "off", "reasoning_tokens": 0, "pipelined_tokens": 0,
                                "flash_ahead": {"enabled": True, "attempts": 9, "reused": 6}, "ple_read_ms": 31.5,
                                "reasoning_content": "private"}]}}[self.path]
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

            def do_POST(self):
                messages.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("X-Request-Id", "fixture-request")
                self.end_headers()
                if self.path.endswith("/cancel"):
                    self.wfile.write(b'{"status":"cancelling"}')
                    return
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"42"},"finish_reason":"stop"}]}\n\n'
                                 b'data: {"usage":{"completion_tokens":1,"prompt_tokens":17,'
                                 b'"prompt_tokens_details":{"cached_tokens":9}},"choices":[]}\n\ndata: [DONE]\n\n')

        server = ThreadingHTTPServer(("127.0.0.1", 0), Endpoint)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(.03,), daemon=True).start()
        folder = self.root / "private RT"
        folder.mkdir()
        cards = [dict(c, name="fixture") for c in CARDS]
        opts = dict(model_id=studio_runtime.FLASH, graph=True, checkpoint_mib=640, draft_dir=str(folder), turn_cache=True)
        cfg = dict(self.cfg, inference=opts, gpus=[dict(gpu=i, vram_mib=6500) for i in (0, 1)])
        plan = dict(model_id=studio_runtime.FLASH, stages=[], graph=True, flash_checkpoint_bytes=384 << 20,
                    flash_draft_bytes=1 << 30, mtp_max=1, flash_turn_cache=True)
        with patch.object(studio_runtime.subprocess, "Popen") as spawn, patch.object(studio_runtime, "run") as run, \
                patch.object(studio_runtime, "check_cuda_command"), \
                patch.object(studio_runtime, "inventory", return_value=("fixture +server", cards, HOST)), \
                patch.object(studio_runtime, "probe_selected", return_value=(cards, "--flash-draft DIR")), \
                patch.object(studio_runtime, "preview", return_value=plan) as preview:
            spawn.return_value.poll.return_value = None
            # An old preview has no explicit cap. The running plan publishes its own.
            running = dict(plan, flash_rt_context_max=262144, flash_rt_sampling=True)
            spawn.return_value.stderr = io.StringIO(json.dumps(running) + '\n' +
                                                     json.dumps(dict(listening="127.0.0.1", port=server.server_port)))
            app = studio_server.Studio(self.ae, self.root)
            for action in ("plan", "start"):
                app.submit(dict(action=action, config=cfg))
                app.worker.join(2)
                self.assertEqual(app.task["status"], "done", app.task)
                self.assertEqual(app.caps["flash_rt_context_max"], 16384 if action == "plan" else 262144)
                self.assertEqual(app.caps["flash_rt_sampling"], action != "plan")
            command = spawn.call_args.args[0]
            self.assertEqual(command, preview.call_args.args[0])
            self.assertIn("--graph", command)
            self.assertNotIn("--window", command)
            prefill = studio_runtime.serve_args(self.ae, dict(app.config, goal="prefill"))
            self.assertEqual(prefill[prefill.index("--window")+1], "1024")
            long_read = studio_runtime.serve_args(self.ae, dict(app.config, context=65536, goal="prefill"))
            self.assertNotIn("--window", long_read)
            self.assertEqual(command[command.index("--mtp")+1], "1")
            self.assertEqual(command[command.index("--flash-draft")+1], str(folder.resolve()))
            self.assertTrue(app.caps["flash_options"])
            self.assertIn("--flash-turn-cache", command)
            self.assertTrue(app.caps["flash_turn_option"])
            self.assertFalse(app.caps["flash_duet_option"])
            self.assertNotIn("--flash-duet", command)
            self.assertEqual(command[command.index("--parallel")+1], "1")
            app.preset("save_config", dict(name="RT", config=app.config))
            portable = app.presets[0]["portable"]
            self.assertNotIn("private RT", json.dumps(app.presets))
            self.assertNotIn("draft_dir", portable["inference"])
            self.assertTrue(portable["inference"]["turn_cache"])
            self.assertEqual(app.store.load("RT", cards)[0], app.config)
            with self.assertRaises(studio_runtime.Error):
                app.preset("import_config", dict(preset=dict(portable, inference=opts)))
            service = app.service
            self.assertNotEqual(service.control_key, service.api_key)
            state = service.snapshot()
            self.assertEqual(state["service"]["status"], "ok")
            self.assertEqual(state["recent"], [
                dict(reasoning_effort="off", reasoning_tokens=0, pipelined_tokens=0, ple_read_ms=31.5,
                     flash_ahead=dict(enabled=True, attempts=9, reused=6))])
            updates = []
            result = service.chat("fixture", 4, updates.append)
            self.assertEqual((messages[-1]["model"], messages[-1]["temperature"]), (studio_runtime.FLASH, 0))
            self.assertEqual(messages[-1]["reasoning_effort"], "off")
            self.assertNotIn("response_format", messages[-1])
            self.assertEqual((result["text"], result["request_id"]), ("42", "fixture-request"))
            incarnation = app.snapshot()["service"]["incarnation"]
            history = [dict(role="user", content="上一问"), dict(role="assistant", content="上一答")]
            turn = dict(action="chat", text="再算一次", history=history, incarnation=incarnation, max_tokens=4)
            app.submit(turn)
            app.worker.join(2)
            self.assertEqual(app.task["status"], "done", app.task)
            self.assertEqual(messages[-1]["messages"], [*history, dict(role="user", content="再算一次")])
            self.assertEqual(app.task["result"]["usage"]["prompt_tokens_details"]["cached_tokens"], 9)
            self.assertNotIn("上一问", json.dumps(app.snapshot(), ensure_ascii=False))
            app.submit(dict(action="chat", text="独立单轮"))
            app.worker.join(2)
            self.assertEqual(messages[-1]["messages"], [dict(role="user", content="独立单轮")])
            self.assertEqual(service.cancel("fixture-request")["status"], "cancelling")
            for action, status in (("drain", "draining"), ("resume", "ok"), ("unload", "unloaded"), ("load", "ok")):
                run.return_value = SimpleNamespace(stdout=json.dumps(dict(status=status)))
                self.assertEqual(service.control(action)["status"], status)
                self.assertEqual(run.call_args.args[0][1:3], ["control", action])
                self.assertEqual(run.call_args.kwargs["AE_CONTROL_KEY"], service.control_key)
                if action == "unload":
                    self.assertIsNone(service.incarnation)
            self.assertNotEqual(incarnation, service.incarnation)
            count = len(messages)
            app.submit(turn)
            app.worker.join(2)
            self.assertEqual(app.task["code"], "stale_chat")
            self.assertEqual(len(messages), count)
            service.close()
            spawn.return_value.send_signal.assert_called_once()


if __name__ == "__main__":
    unittest.main()
