"""Optional CLI argument/refusal checks, no GPU or model weights.

Build the explicitly opt-in tool first and set AE_CPU_QWEN_TRIAL to its path.
"""
import os
import pathlib
import subprocess
import tempfile
import unittest


@unittest.skipUnless(os.environ.get("AE_CPU_QWEN_TRIAL"), "experimental CPU trial not built")
class CpuQwenTrialTests(unittest.TestCase):
    def run_trial(self, *args):
        return subprocess.run(
            [str(pathlib.Path(os.environ["AE_CPU_QWEN_TRIAL"]).resolve()), *args],
            capture_output=True, text=True, encoding="utf-8", timeout=20,
        )

    def test_help_and_no_path(self):
        result = self.run_trial("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("EXPERIMENTAL", result.stdout)
        self.assertIn("not validated on real 35B weights", result.stdout)
        for flag in ("--plan", "--tokens-file", "--trace", "--input-ids", "--output-ids", "--gqa"):
            self.assertIn(flag, result.stdout)
        self.assertEqual(result.stderr, "")
        for args in [(), ("--cores", "1", "--ram-mib", "1024", "--plan")]:
            with self.subTest(args=args):
                result = self.run_trial(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertEqual(result.stdout, "")
                self.assertIn("weights path", result.stderr)

    def test_observation_argument_contract(self):
        if "--observe-file" not in self.run_trial("--help").stdout:
            self.skipTest("AE_QWEN_OBSERVE not compiled")
        with tempfile.TemporaryDirectory() as root:
            path = str(pathlib.Path(root) / "missing")
            out = str(pathlib.Path(root) / "observation.jsonl")
            common = (path, "--cores", "1", "--ram-mib", "1024")
            for args, reason in [
                (("--plan", "--observe-file", out, "--observe-timing"), "observation requires"),
                (("--tokens", "1", "--observe-file", out), "observation requires"),
                (("--tokens", "1", "--observe-file", out, "--observe-pos", "0", "--observe-timing"), "observation requires"),
                (("--tokens", "1", "--observe-file", out, "--observe-pos", "0,0"), "duplicate or out-of-context"),
                (("--tokens", "1", "--observe-file", out, "--observe-pos", "2048"), "duplicate or out-of-context"),
                (("--tokens", "1", "--observe-file", out, "--observe-timing", "--trace"), "cannot be combined"),
                (("--tokens", "1", "--observe-file", out, "--observe-pos", "0", "--max-tokens", "2"), "requires --max-tokens 1"),
                (("--tokens", "1", "--observe-file", out, "--observe-pos", "1", "--max-tokens", "1"), "present in the actual input"),
                (("--tokens", "1", "--observe-file", out, "--observe-pos", "0", "--max-tokens", "1", "--observe-qsa-layer", "35"), "QSA replay requires"),
                (("--tokens", "1", "--observe-file", out, "--observe-pos", "2051", "--max-tokens", "1", "--context", "4096", "--window", "16", "--observe-qsa-layer", "34"), "QSA replay requires"),
            ]:
                result = self.run_trial(*common, *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(reason, result.stderr)
                self.assertFalse(pathlib.Path(out).exists())

    def test_invalid_arguments_before_loading(self):
        # The path doesn't exist. Every case must fail at argument parsing,
        # not at model I/O or inference.
        with tempfile.TemporaryDirectory() as root:
            path = str(pathlib.Path(root) / "missing")
            common = (path, "--cores", "1", "--ram-mib", "1024")
            cases = [
                ((path, "--plan"), "explicit grants"),
                ((path, "--cores", "0", "--ram-mib", "1024", "--plan"), "invalid integer"),
                ((path, "--cores", "4294967296", "--ram-mib", "1024", "--plan"), "invalid integer"),
                ((path, "--cores", "1", "--ram-mib", "18446744073709551615", "--plan"), "invalid integer"),
                ((*common, "--window", "16.5", "--plan"), "invalid integer"),
                ((*common, "--window", "4097", "--plan"), "invalid integer"),
                ((*common, "--context", "16", "--window", "17", "--plan"), "--window cannot exceed"),
                ((*common, "--context", "8", "--window", "8", "--max-tokens", "9", "--plan"), "--max-tokens cannot exceed"),
                ((*common, "--staging-mib", "1025", "--plan"), "--staging-mib exceeds"),
                ((*common, "--input-mib", "0", "--plan"), "invalid integer"),
                ((*common, "--input-mib", "1024", "--plan"), "invalid integer"),
                ((*common, "--input-mib", "9", "--plan"), "--input-mib reserve exceeds"),
                ((*common, "--gqa", "shared12", "--plan"), "--gqa expects"),
                ((*common, "--gqa", "auto", "--plan"), "--gqa expects"),
                ((*common, "--core", "fast", "--plan"), "--core expects"),
                ((*common, "--experts", "fast", "--plan"), "--experts expects"),
                ((*common, "--experts", "fit", "--experts", "stream", "--plan"), "duplicate argument"),
                ((*common, "--cores", "1", "--plan"), "duplicate argument"),
                ((*common, "--plan", "--gpu", "0"), "unknown argument"),
                ((*common, "--prompt"), "missing value"),
                ((*common,), "exactly one"),
                ((*common, "--prompt", "", "--plain"), "exactly one"),
                ((*common, "--tokens", "1", "--prompt", "hello"), "exactly one"),
                ((*common, "--tokens", "1,"), "invalid integer"),
                ((*common, "--tokens", "248320"), "invalid integer"),
                ((*common, "--tokens", "-1"), "invalid integer"),
                ((*common, "--tokens", "1.5"), "invalid integer"),
                ((*common, "--plain", "--tokens", "1"), "--plain applies"),
                ((*common, "--plan", "--tokens", "1"), "--plan accepts no"),
                ((*common, "--plan", "--prompt-file", "not-read"), "--plan accepts no"),
                ((*common, "--prompt", "A", "--prompt-file", "not-read"), "exactly one"),
                ((*common, "--tokens", "1", "--prompt-file", "not-read"), "exactly one"),
                ((*common, "--prompt-file", ""), "exactly one"),
                ((*common, "--plan", "--output-ids"), "--plan accepts no"),
                ((*common, "--plan", "--trace"), "--plan accepts no"),
                ((*common, "--plan", "--input-ids"), "--plan accepts no"),
                ((*common, "--plan", "--tokens-file", "not-read"), "--plan accepts no"),
                ((*common, "--tokens-file", ""), "exactly one"),
                ((*common, "--tokens-file", "not-read", "--tokens", "1"), "exactly one"),
                ((*common, "--tokens-file", "not-read", "--prompt", "A"), "exactly one"),
                ((*common, "--tokens-file", "not-read", "--prompt-file", "not-read"), "exactly one"),
                ((*common, "--tokens-file", "not-read", "--plain"), "--plain applies"),
                ((*common, "--tokens", "1", "--trace", "--trace"), "duplicate argument"),
                ((*common, "--tokens", "1", "--input-ids", "--input-ids"), "duplicate argument"),
                ((*common, "--context", "2", "--window", "1", "--max-tokens", "1",
                  "--tokens", "0,1"), "exceeds the context"),
                ((*common, "--context", "1", "--window", "1", "--max-tokens", "1",
                  "--prompt", "A"), "at least one input token"),
            ]
            for args, message in cases:
                with self.subTest(args=args[1:]):
                    result = self.run_trial(*args)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertIn(message, result.stderr)

    def test_bounded_unicode_prompt_file(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(pathlib.Path(root) / "缺失的权重")
            prompt = pathlib.Path(root) / "复习材料.txt"
            common = (path, "--cores", "1", "--ram-mib", "1024")
            for filename in [prompt, pathlib.Path(root)]:
                result = self.run_trial(*common, "--prompt-file", str(filename))
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("regular file", result.stderr)

            prompt.write_bytes(b"")
            result = self.run_trial(*common, "--prompt-file", str(prompt))
            self.assertIn("empty", result.stderr)
            with prompt.open("wb") as handle:
                handle.truncate(1024 * 1024 + 1)
            result = self.run_trial(*common, "--prompt-file", str(prompt))
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("exceeds the planned text-byte budget", result.stderr)
            self.assertEqual(result.stdout, "")
            # Same bounded file allowed with an explicit larger input
            # allowance, followed by the unrelated missing model refusal.
            result = self.run_trial(*common, "--input-mib", "2", "--prompt-file", str(prompt))
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn("--prompt-file", result.stderr)

            prompt.write_text("请把这句中文写成英文。", encoding="utf-8")
            result = self.run_trial(*common, "--prompt-file", str(prompt), "--plain")
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn("--prompt-file", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_bounded_tokens_file_and_context(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(pathlib.Path(root) / "missing")
            tokens = pathlib.Path(root) / "词元 IDs.txt"
            common = (path, "--cores", "1", "--ram-mib", "1024",
                      "--context", "8193", "--window", "16", "--max-tokens", "1")

            for filename in (tokens, pathlib.Path(root)):
                result = self.run_trial(*common, "--tokens-file", str(filename))
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("regular file", result.stderr)
            for payload, message in (
                (b"", "empty"),
                (b"1,", "invalid integer"),
                (b"1,,2", "invalid integer"),
                (b",1", "invalid integer"),
                (b"1, \r\n", "invalid integer"),
                (b"1\n2", "invalid integer"),
                (b"-1", "invalid integer"),
                (b"248320", "invalid integer"),
                (b"18446744073709551616", "invalid integer"),
                (b"\xef\xbb\xbf1", "invalid integer"),
                (b"1\0,2", "invalid integer"),
                (b" ", "invalid integer"),
                (b"1" * (1024 * 1024 + 1), "exceeds the planned text-byte budget"),
                (b",".join([b"1"] * 8193), "exceeds the context"),
            ):
                with self.subTest(bytes=len(payload), message=message):
                    tokens.write_bytes(payload)
                    result = self.run_trial(*common, "--tokens-file", str(tokens))
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(message, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertNotIn('"input_ids":', result.stderr)
                    self.assertNotIn('"top_logprobs":', result.stderr)
            # Valid exact-capacity 8192-token sequence is longer than the
            # Windows command line limit. Parser must reach the *missing
            # model* error, with no inference/trace callback yet.
            tokens.write_bytes(b",\r\n".join([b" 248319 "] * 8192) + b"\r\n")
            result = self.run_trial(*common, "--tokens-file", str(tokens), "--trace", "--input-ids")
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertEqual(result.stdout, "")
            baseline = self.run_trial(*common, "--tokens", "248319")
            self.assertEqual(result.stderr, baseline.stderr)
            self.assertNotIn('"input_ids":', result.stderr)
            self.assertNotIn('"top_logprobs":', result.stderr)

    def test_missing_model_refuses_plan_and_run(self):
        with tempfile.TemporaryDirectory() as root:
            path = str(pathlib.Path(root) / "缺失的权重")
            for opts in [("--plan", "--experts", "stream"), ("--tokens", "0,1", "--output-ids", "--experts", "resident"),
                         ("--tokens", "0,1", "--trace", "--input-ids")]:
                with self.subTest(opts=opts):
                    result = self.run_trial(path, "--cores", "1", "--ram-mib", "1024", *opts)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertEqual(result.stdout, "")
                    self.assertNotIn('"kind":"experimental_cpu_qwen_result"', result.stderr)
                    self.assertNotIn('"input_ids":', result.stderr)
                    self.assertNotIn('"top_logprobs":', result.stderr)


if __name__ == "__main__":
    unittest.main()
