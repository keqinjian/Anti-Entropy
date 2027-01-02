"""Studio's KV grant, physical plan and local preferences without CUDA."""
import io
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import studio_bunny, studio_presets as presets, studio_runtime as native, studio_server


HOST = dict(physical_cores=6)
CARDS = [dict(gpu=i, sm=sm, name=f"GPU {i}", pci=f"0{i}:00.0", vram_bytes=32 << 30)
         for i, sm in enumerate((89, 70))]


class StudioKV(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "model.gguf").write_bytes(b"fixture")
        self.cfg = dict(native.defaults(HOST, CARDS, str(self.root)), kv_format="adaptive")
        self.plan = dict(model_id=native.QWEN, parallel=1, context_per_lane=8192, kv_pool_tokens=0,
                         kv_format="mixed", kv_layers=10, kv_fp16_layers=2, kv_i8_layers=0,
                         kv_bytes=288 << 20, kv_f32_bytes=320 << 20, vram_bytes=24 << 30,
                         stages=[dict(gpu=0, bytes=24 << 30)])

    def test_old_config_and_expert_codec_never_authorize_lossy_history(self):
        old = dict(self.cfg, codec_policy="adaptive")
        del old["kv_format"]
        cfg = native.configuration(old, HOST, CARDS)
        self.assertEqual(cfg["kv_format"], "f32")
        self.assertNotIn("kv_format", native.compact_config(cfg))
        command = native.serve_args("ae", cfg, model_id=native.QWEN)
        self.assertEqual(command[command.index("--codec-policy") + 1], "adaptive")
        self.assertEqual(command[command.index("--kv-format") + 1], "f32")
        self.assertNotIn("--kv-format", native.serve_args("ae", cfg, supports_kv=False))
        with self.assertRaises(native.Error):
            native.check_inference(cfg, self.plan)
        with self.assertRaises(native.Error):
            native.serve_args("ae", self.cfg, supports_kv=False)

    def test_unsupported_layouts_fail_before_launch(self):
        for change in (dict(kv_format="i8"), dict(context=2048), dict(parallel=2), dict(kv_pool_tokens=8192),
                       dict(inference=dict(model_id=native.BONSAI27)),
                       dict(inference=dict(model_id=native.QWEN, prefill_helper=True)),
                       dict(inference=dict(model_id=native.FLASH, graph=False)),
                       dict(gpus=[dict(gpu=i, vram_mib=8192) for i in (0, 1)])):
            with self.subTest(change=change), self.assertRaises(native.Error):
                native.configuration(dict(self.cfg, **change), HOST, CARDS)

    def test_preview_start_and_bunny_keep_the_same_grant(self):
        cfg = native.configuration(self.cfg, HOST, CARDS)
        for profile in (None, self.root):
            command = native.serve_args("ae", cfg, profile)
            self.assertEqual(command.count("--kv-format"), 1)
            self.assertEqual(command[command.index("--kv-format") + 1], "adaptive")
            self.assertNotIn("--codec-policy", command)
            with patch.object(native, "run", return_value=SimpleNamespace(stderr=json.dumps(self.plan))) as run:
                self.assertEqual(native.preview(command), self.plan)
                run.assert_called_once_with([*command, "--plan"])
        native.check_inference(cfg, self.plan)
        full = dict(self.plan, kv_format="f32", kv_fp16_layers=0, kv_bytes=self.plan["kv_f32_bytes"])
        native.check_inference(cfg, full)
        grant = dict(format="bunny-service-v2", requested_kv_format="adaptive")
        native.check_inference(cfg, dict(full, bunny=grant, bunny_recipe={}))
        native.check_inference(cfg, dict(self.plan, bunny=grant, bunny_recipe={"kv": "adaptive"}))
        for change in (dict(bunny=grant, bunny_recipe={}), dict(bunny=grant, bunny_recipe={"kv": "fit"}),
                       dict(kv_format="adaptive"), dict(kv_bytes=0), dict(kv_i8_layers=10), dict(batch_decode=True),
                       dict(stages=[dict(gpu=1, bytes=24 << 30)]), dict(vram_bytes=33 << 30)):
            with self.subTest(change=change), self.assertRaises(native.Error):
                native.check_inference(cfg, dict(self.plan, **change))

    def test_qwen_preview_and_live_limits_match(self):
        opts = dict(model_id=native.QWEN, mtp="2", lookup=0)
        cfg = dict(self.cfg, kv_format="f32", codec_policy="elastic", inference=opts)
        preview = native.serve_args("ae", cfg)
        self.assertEqual(preview, native.serve_args("ae", cfg, model_id=native.QWEN))
        self.assertEqual(preview.count("--projection-cache-mib"), 1)
        plan = dict(self.plan, kv_format="f32", kv_fp16_layers=0, kv_bytes=self.plan["kv_f32_bytes"],
                    mtp_max=2, lookup_max=0, adaptive_mtp=False)
        native.check_inference(cfg, plan)
        for change in (dict(context_per_lane=4096), dict(parallel=2), dict(kv_pool_tokens=8192)):
            with self.assertRaises(native.Error):
                native.check_inference(cfg, dict(plan, **change))
        svc = self.chat_service()
        svc.config, svc.plan, svc.ready, svc.load_trace = cfg, plan, Mock(), native.LoadTrace()
        svc.call = Mock(return_value=dict(data=[dict(id=native.QWEN, mtp_max=0)]))
        with self.assertRaisesRegex(native.Error, "服务参数"):
            svc.start()

    def chat_service(self):
        svc = native.Service.__new__(native.Service)
        svc.model, svc.config = dict(id=native.QWEN), self.cfg
        svc.port, svc.api_key, svc.child = 1, "fixture", Mock()
        svc.child.poll.return_value = None
        return svc

    def test_cut_chunk_flushes_text_and_closes_the_connection(self):
        def frame(token):
            data = b'data: {"choices":[{"delta":{"content":"' + token + b'"}}]}\n\n'
            return b"%x\r\n" % len(data) + data + b"\r\n"

        wire = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nX-Request-Id: local\r\n\r\n"
        data = io.BytesIO(wire + frame(b"A") + frame(b"B") + b"8\r\nda")
        response = native.http.client.HTTPResponse(Mock(makefile=Mock(return_value=io.BufferedReader(data))))
        response.begin()
        svc, updates = self.chat_service(), []
        with patch.object(native.http.client, "HTTPConnection") as connect, self.assertRaises(native.Error) as caught:
            connect.return_value.getresponse.return_value = response
            svc.chat("test", 5, updates.append)
        self.assertEqual(caught.exception.code, "stream_interrupted")
        self.assertEqual(updates[-1]["text"], "AB")
        self.assertTrue(response.closed)
        connect.return_value.close.assert_called_once()
        self.assertIsNone(svc.stream)

    def test_cancel_wakes_only_the_matching_stream_and_releases_studio(self):
        waiting, closed = threading.Event(), threading.Event()

        class WaitingReply(io.BytesIO):
            status = 200

            def getheader(self, name):
                return "local"

            def __iter__(self):
                waiting.set()
                closed.wait(2)
                return iter(())

        app = studio_server.Studio(self.root / "missing", self.root)
        app.service = svc = self.chat_service()
        svc.call = Mock(return_value={"status": "cancelling"})
        with patch.object(native.http.client, "HTTPConnection") as connect:
            conn = connect.return_value
            conn.getresponse.return_value = WaitingReply()
            conn.sock.shutdown.side_effect = lambda _: closed.set()
            app.submit(dict(action="chat", text="test"))
            self.assertTrue(waiting.wait(1))
            svc.cancel("remote")
            self.assertFalse(closed.is_set())
            svc.cancel("local")
            app.worker.join(1)
            self.assertEqual(app.task.get("code"), "cancelled", app.task)
            self.assertIsNone(svc.stream)
            app.submit(dict(action="chat", text=""))
            app.worker.join(1)
            self.assertEqual(app.task.get("code"), "empty_text")

    def test_flash_mixed_rt_requires_ordered_cards_phase_and_fixed_depth(self):
        opts = dict(model_id=native.FLASH, graph=True, checkpoint_mib=640, draft_dir=str(self.root), rt_chain=True)
        cfg = dict(self.cfg, inference=opts, codec_policy="phase", gpus=[dict(gpu=i, vram_mib=30000) for i in (0, 1)])
        command = native.serve_args("ae", native.configuration(cfg, HOST, CARDS))
        self.assertIn("--graph", command)
        self.assertEqual(command[command.index("--mtp") + 1], "2")
        disabled = dict(CARDS[0], capabilities={"flash_rt_peers": {"auto": 89}})
        with self.assertRaisesRegex(native.Error, "三行验证"):
            native.configuration(cfg, HOST, [disabled, CARDS[1]])
        plan = dict(self.plan, model_id=native.FLASH, graph=True, flash_checkpoint_bytes=640 << 20,
                    flash_rt_max_proposals=2, mtp_max=2, flash_draft_bytes=1 << 30, resident_expert_layers=48,
                    kv_layers=12, kv_f32_bytes=384 << 20, kv_bytes=352 << 20, vram_bytes=48 << 30,
                    stages=[dict(gpu=i, end=24*(i+1), bytes=24 << 30) for i in (0, 1)])
        native.check_inference(cfg, plan)
        for change in (dict(inference=dict(opts, duet=True)), dict(inference=dict(opts, rt_chain="auto")),
                       dict(gpus=cfg["gpus"][::-1]), dict(codec_policy="baseline")):
            with self.subTest(change=change), self.assertRaises(native.Error):
                native.configuration(dict(cfg, **change), HOST, CARDS)

    def test_flash_phase_survives_a_non_sgemm_baseline_on_ada_volta(self):
        ae = self.root / "ae"
        ae.touch()
        opts = dict(model_id=native.FLASH, graph=True, checkpoint_mib=2048, draft_dir=str(self.root),
                    rt_chain=True, matmul=native.FLASH_IQ)
        cfg = dict(self.cfg, inference=opts, codec_policy="phase", context=131072,
                   gpus=[dict(gpu=0, vram_mib=29184), dict(gpu=1, vram_mib=30208)])
        stages = [dict(gpu=0, end=25, bytes=30494745344), dict(gpu=1, end=48, bytes=31659929344)]
        base = dict(self.plan, model_id=native.FLASH, graph=True, sgemm=False, flash_fused_fp32=False,
                    context_per_lane=131072, flash_checkpoint_bytes=2048 << 20, flash_draft_bytes=1 << 30,
                    kv_layers=12, kv_f32_bytes=6144 << 20, kv_bytes=5632 << 20,
                    matmul="strict", codec_policy="baseline", expert_cache_slots=512, prefill_window=1024,
                    flash_rt_max_proposals=1, mtp_max=1, resident_expert_layers=48,
                    stages=stages, vram_bytes=sum(s["bytes"] for s in stages))
        self.assertEqual(studio_bunny.codec_policies(base, CARDS), ["baseline", "phase"])
        for change in (dict(graph=False), dict(stages=stages[:1]), dict(expert_cache_slots=0)):
            self.assertEqual(studio_bunny.codec_policies(dict(base, **change), CARDS), ["baseline"])

        target = dict(base, codec_policy="phase", codec_decision="all experts resident", sgemm=True,
                      matmul=native.FLASH_IQ, boost_matmul=native.FLASH_IQ, flash_packed_experts=True,
                      flash_rt_max_proposals=2, mtp_max=2)
        help_text = "--matmul strict|boost --kv-format f32|adaptive SM89 + SM70 phase"
        with patch.object(native, "inventory", return_value=("fixture +server +cublas", CARDS, HOST)), \
                patch.object(native, "probe_selected", return_value=(CARDS, help_text)), \
                patch.object(native, "preview", side_effect=[base, target]) as preview:
            app = studio_server.Studio(ae, self.root)
            app.submit(dict(action="plan", config=cfg))
            app.worker.join(2)
        self.assertEqual(app.task["status"], "done", app.task)
        self.assertEqual(app.caps["performance_mode"], native.FLASH_IQ)
        baseline, selected = (call.args[0] for call in preview.call_args_list)
        self.assertNotIn("--sgemm", baseline)
        self.assertEqual(baseline[baseline.index("--mtp") + 1], "1")
        for flag, value in (("--mtp", "2"), ("--matmul", "boost"), ("--codec-policy", "phase"),
                            ("--kv-format", "adaptive")):
            self.assertEqual(selected[selected.index(flag) + 1], value)
        with self.assertRaises(native.Error):
            native.check_inference(app.config, dict(target, sgemm=False))

    def test_only_matching_local_preset_restores_adaptive(self):
        library = presets.Presets(self.root)
        library.save("local", self.cfg, native.QWEN, CARDS)
        self.assertEqual(library.load("local", CARDS)[0]["kv_format"], "adaptive")
        self.assertEqual(library.load("local", CARDS[1:])[0]["kv_format"], "f32")
        intent = library.catalog()[0]["portable"]
        self.assertEqual(intent["kv_format"], "adaptive")
        migrated, notes = presets.migrate(intent)
        self.assertEqual(migrated["kv_format"], "f32")
        self.assertIn("FP32", "".join(notes))
        del intent["kv_format"]
        self.assertEqual(presets.migrate(intent)[0]["kv_format"], "f32")

    def test_reload_uses_a_fresh_stderr_plan(self):
        svc = native.Service.__new__(native.Service)
        svc.ae, svc.port, svc.control_key = "ae", 1234, "fixture"
        svc.plan, svc.incarnation = {"kv_format": "f32"}, None
        svc.ready, svc.plan_ready = threading.Event(), threading.Event()
        svc.child = Mock(stderr=io.StringIO(json.dumps(self.plan)))
        svc.child.poll.return_value = None

        def reply(*args, **kwargs):
            svc._listen()
            return SimpleNamespace(stdout='{"status":"ok"}')

        with patch.object(native, "run", side_effect=reply):
            svc.control("load")
        self.assertEqual(svc.plan, self.plan)
        self.assertTrue(svc.incarnation)

    def test_tk_picker_runs_without_sibling_imports(self):
        # Emulate only Tk, running the genuine picker script as isolated
        # __main__ in a subprocess without requiring a display or tkinter.
        harness = textwrap.dedent("""
            import runpy
            import sys
            from types import SimpleNamespace

            path, kind, selected = sys.argv[1:]
            sys.argv = [path, kind]
            actions = []
            root = SimpleNamespace(withdraw=lambda: actions.append("withdraw"),
                                   attributes=lambda *a: actions.append(a),
                                   destroy=lambda: actions.append("destroy"))
            def choose(expected):
                def dialog(**kwargs):
                    assert kind == expected and kwargs["parent"] is root
                    if kind == "directory":
                        assert kwargs["mustexist"] is True
                    actions.append("dialog")
                    return selected
                return dialog
            sys.modules["tkinter"] = SimpleNamespace(
                Tk=lambda: root, filedialog=SimpleNamespace(
                    askopenfilename=choose("file"), askdirectory=choose("directory")))
            try:
                runpy.run_path(path, run_name="__main__")
            except SystemExit as exc:
                assert exc.code in (None, 0), exc.code
            assert actions == ["withdraw", ("-topmost", True), "dialog", "destroy"], actions
            assert "device_inventory" not in sys.modules
        """)
        for kind, path in (("file", "C:/本地 模型/甲.gguf"), ("directory", "/tmp/分片 & RT"),
                           ("file", ""), ("directory", "")):
            with self.subTest(kind=kind, selected=path):
                child = subprocess.run([sys.executable, "-I", "-S", "-c", harness,
                                        native.__file__, kind, path],
                                       cwd=self.root, capture_output=True, timeout=15)
                self.assertEqual(child.returncode, 0, child.stderr.decode(errors="replace"))
                self.assertEqual(json.loads(child.stdout), path)

    def test_tk_picker_rejects_invalid_kind_in_actual_isolated_command(self):
        for args in ([], ["invalid"]):
            with self.subTest(args=args):
                child = subprocess.run([sys.executable, "-I", "-S", native.__file__, *args],
                                       cwd=self.root, capture_output=True, timeout=15)
                self.assertEqual(child.returncode, 2, child.stderr.decode(errors="replace"))
                self.assertIn("file|directory", child.stderr.decode())
                self.assertEqual(child.stdout, b"")

    def test_windows_picker_without_tk_preserves_unicode_and_cancel(self):
        with patch.object(native, "TK_PICKER", False), patch.object(native, "PICKER", True), \
                patch.dict(native.os.environ, AE_API_KEY="private"), \
                patch.object(native.subprocess, "Popen") as spawn:
            child = spawn.return_value.__enter__.return_value
            child.returncode = 0
            for kind, path in (("file", "C:/本地 模型/甲.gguf"), ("directory", "C:/分片 & RT"), ("directory", "")):
                child.communicate.return_value = json.dumps(path, ensure_ascii=False).encode(), None
                observer = Mock()
                self.assertEqual(native.pick_weights(kind, observer), path or None)
                observer.attach.assert_called_once_with(child)
                self.assertEqual(spawn.call_args.kwargs["env"]["AE_PICKER_KIND"], kind)
                self.assertNotIn("AE_API_KEY", spawn.call_args.kwargs["env"])
                self.assertIn("-STA", spawn.call_args.args[0])
                self.assertEqual(spawn.call_args.args[0][-1], native.WINDOWS_PICKER)
            child.poll.return_value = None
            child.communicate.side_effect = native.subprocess.TimeoutExpired("picker", 300)
            with self.assertRaisesRegex(native.Error, "超时"):
                native.pick_weights("file", Mock())
            child.kill.assert_called_once()
            spawn.side_effect = PermissionError()
            with self.assertRaisesRegex(native.Error, "粘贴"):
                native.pick_weights("directory", Mock())
