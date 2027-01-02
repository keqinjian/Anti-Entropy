"""Offline grading and timing checks, no engine required."""
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools import free_text


class FreeTextTests(unittest.TestCase):
    def test_expression_variants(self):
        for expr in ("(items + capacity - 1) // capacity + 1", "-(-items // capacity) + 1",
                     "items // capacity + (items % capacity != 0) + 1",
                     "items // capacity + (2 if items % capacity else 1)"):
            self.assertTrue(all(free_text.code_checks(expr).values()), expr)
        wrapped = free_text.code_checks("\x60(items - 1) // capacity + 1\x60\n\nExplanation")
        self.assertFalse(wrapped["expression_only"])
        self.assertFalse(wrapped["9/3"])
        self.assertFalse(all(free_text.code_checks("round(items / capacity) + 1").values()))

    def test_full_group_requires_sustained_prose(self):
        a = dict(natural=True, prose=True, checks={"anchor": True}, repeated=False,
                 usage={"completion_tokens": 601}, first=1, last=7, decode_tps=100)
        b = dict(a, last=4, decode_tps=200)
        self.assertAlmostEqual(free_text.summarize([a, b], True)["weighted_decode"], 1200 / 9)
        for change in (dict(natural=False), dict(usage={"completion_tokens": 599}),
                       dict(prose=False), dict(repeated=True), dict(decode_tps=None)):
            summary = free_text.summarize([a, dict(b, **change)], True)
            self.assertIsNone(summary["weighted_decode"])
            self.assertEqual(summary["partial_decode"], 100)

    @staticmethod
    def fake_turn(port, headers, model, history, limit, *, sampling=None):
        history.append(dict(role="assistant", content="answer"))
        return dict(status="completed", finish="stop", usage={"completion_tokens": 2},
                    first=0.1, last=0.2, decode_tps=10, error=None)

    def test_local_entry_point_isolates_environment_and_records_explicit_experiments(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            draft = folder / "private draft.basalt"
            draft.write_bytes(b"synthetic draft fixture")
            environment = dict(AE_DFLASH_CUDA=str(draft), AE_DFLASH_SCREEN="1",
                               AE_BUNNY_OPS=str(draft), AE_Q8_MATRIX="aligned",
                               AE_DFLASH_PIPELINE="1", AE_API_KEY="parent-key",
                               AE_CLIENT_KEYS="parent-client-key", AE_LOAD_PROGRESS="1",
                               CUDA_VISIBLE_DEVICES="2,0")

            for inherit in ([], ["AE_DFLASH_CUDA", "AE_DFLASH_SCREEN", "AE_BUNNY_OPS", "AE_Q8_MATRIX"]):
                with self.subTest(inherit=inherit):
                    output = folder / "run.json"
                    argv = ["free_text.py", "--ae", "ae", "--weights", "model", "--suite", "short",
                            "--out", str(output)]
                    for name in inherit:
                        argv.extend(["--inherit-experiment", name])
                    with (patch("sys.argv", argv), patch.dict(os.environ, environment, clear=True),
                          patch.object(free_text.local_service, "check_benchmark_host"),
                          patch.object(free_text.local_service.LocalService, "call",
                                       side_effect=[{"data": [{"id": "model"}]}] + [{"recent": [{}]}]*5),
                          patch.object(free_text.spec_compare, "turn", side_effect=self.fake_turn),
                          patch.object(subprocess, "Popen") as spawn, patch("builtins.print")):
                        child = spawn.return_value
                        child.poll.return_value = None
                        child.stderr = StringIO('{"stages":[]}\n{"listening":"127.0.0.1","port":8123}\n')
                        free_text.main()
                        self.assertEqual(dict(os.environ), environment)

                    sent = spawn.call_args.kwargs["env"]
                    self.assertEqual({k for k in sent if k.startswith("AE_")}, {*inherit, "AE_API_KEY"})
                    self.assertNotEqual(sent["AE_API_KEY"], environment["AE_API_KEY"])
                    self.assertEqual(sent["CUDA_VISIBLE_DEVICES"], "2,0")
                    for name in inherit:
                        self.assertEqual(sent[name], environment[name])
                    report = json.loads(output.read_bytes())
                    self.assertEqual(report["format"], "ae.m5cb.free.v1")
                    self.assertEqual(report["plan"], {"stages": []})
                    identity = {"bytes": draft.stat().st_size, "sha256": hashlib.sha256(draft.read_bytes()).hexdigest()}
                    expected = dict(AE_DFLASH_CUDA=identity, AE_DFLASH_SCREEN="1",
                                    AE_BUNNY_OPS=identity, AE_Q8_MATRIX="aligned") if inherit else {}
                    self.assertEqual(report["engine_environment"], {"policy": "isolated", "overrides": expected})
                    self.assertNotIn("private draft.basalt", output.read_text(encoding="utf-8"))
                    self.assertNotIn("parent-key", output.read_text(encoding="utf-8"))

            before = free_text.engine_environment(["AE_DFLASH_CUDA"], environment)[1]
            draft.write_bytes(b"synthetic draft fixturE")
            after = free_text.engine_environment(["AE_DFLASH_CUDA"], environment)[1]
            before_file = before["overrides"]["AE_DFLASH_CUDA"]
            after_file = after["overrides"]["AE_DFLASH_CUDA"]
            self.assertEqual(before_file["bytes"], after_file["bytes"])
            self.assertNotEqual(before_file["sha256"], after_file["sha256"])

    def test_invalid_experiments_refused(self):
        for name, environment in (("AE_API_KEY", {"AE_API_KEY": "secret"}),
                                  ("AE_DFLASH_SCREEN", {"AE_DFLASH_SCREEN": "secret"}),
                                  ("AE_Q8_MATRIX", {}),
                                  ("AE_DFLASH_CUDA", {"AE_DFLASH_CUDA": "missing-private-file"})):
            with self.subTest(name=name), self.assertRaises(ValueError):
                free_text.engine_environment([name], environment)

    def test_external_server_environment_unknown(self):
        with TemporaryDirectory() as root:
            output = Path(root) / "run.json"
            argv = ["free_text.py", "--port", "8123", "--model", "model", "--suite", "short",
                    "--out", str(output)]
            with (patch("sys.argv", argv), patch.dict(os.environ, {"AE_API_KEY": "external-key",
                                                                  "AE_DFLASH_SCREEN": "1"}),
                  patch.object(free_text.local_service, "check_benchmark_host"),
                  patch.object(free_text.local_service, "launch") as launch,
                  patch.object(free_text.spec_compare, "turn", side_effect=self.fake_turn) as turn,
                  patch("builtins.print")):
                free_text.main()
                launch.assert_not_called()
                self.assertEqual(turn.call_args.args[1]["Authorization"], "Bearer external-key")
                self.assertEqual(json.loads(output.read_bytes())["engine_environment"], {"policy": "external_unknown"})
                self.assertNotIn("external-key", output.read_text(encoding="utf-8"))
                with patch("sys.argv", argv + ["--inherit-experiment", "AE_DFLASH_SCREEN"]), patch("sys.stderr", StringIO()):
                    with self.assertRaises(SystemExit) as error:
                        free_text.main()
                    self.assertEqual(error.exception.code, 2)
