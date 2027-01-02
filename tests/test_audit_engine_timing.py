from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools import compare_strata

from tools.audit_engine_timing import audit


def metric(**changes):
    row = dict(prompt_tokens=12, sampled_tokens=4, finish="stop",
               first_ms=25, prompt_ms=12, cached_tokens=0,
               prefill_tps=1000, decode_tps=30, request_ms=150)
    row.update(changes)
    return row


def report(runs, raw=False):
    return dict(format="ae.compare.raw.v1" if raw else "ae.compare.qwen.v1",
                prompt_tokens=12, max_tokens=4, runs=runs)


def pair(first, warm=None):
    return dict(first=first, warm=first if warm is None else warm)


class TimingAudit(unittest.TestCase):
    def test_clock_basis_not_shared(self):
        native = metric(model_first_ms=19, proposed=3, accepted=2)
        pipe = metric(first_ms=19, proposed=3, accepted=2,
                      done="DONE 4 12 12 60 stop 2 3 0")
        llama = metric(first_ms=28)
        rows = audit(report({"strict-mtp": pair(native), "strata-mtp": pair(pipe),
                             "llama": pair(llama)}))["rows"]
        self.assertTrue(all(r["status"] == "completed" for r in rows))
        self.assertEqual(rows[0]["timing"]["first_basis"], "client_visible_from_request")
        self.assertEqual(rows[0]["timing"]["model_first_ms"], 19)
        self.assertEqual(rows[2]["timing"]["first_basis"], "wire_T_from_GEN")
        self.assertEqual(rows[2]["timing"]["gen_internal_decode_ms"], 60)
        self.assertEqual(rows[2]["timing"]["reported_decode_tps"], 30)
        self.assertNotEqual(rows[2]["timing"]["decode_basis"], rows[4]["timing"]["decode_basis"])
        self.assertEqual([rows[i]["nonterminal_samples"] for i in (0, 2, 4)], [3, None, None])

    def test_one_terminal_sample_and_truncation(self):
        raw = audit(report({"strict": dict(metrics=metric(sampled_tokens=1, ttft_ms=12, decode_tps=None),
                                           output_ids=[248046])}, raw=True))["rows"][0]
        self.assertEqual(raw["nonterminal_samples"], 0)
        self.assertIsNone(raw["timing"]["reported_decode_tps"])
        rows = audit(report({"strict": pair(metric(finish="length")),
                             "llama": pair(metric(finish="limit", sampled_tokens=3))}))["rows"]
        self.assertEqual(rows[0]["status"], "truncated")
        self.assertEqual(rows[0]["nonterminal_samples"], 4)
        self.assertEqual(rows[2]["status"], "invalid")
        self.assertIn("truncation before sampling limit", rows[2]["issues"])

    def test_raw_window_and_eos(self):
        m = metric(proposed=7, accepted=2, lookup_proposed=0, lookup_accepted=0,
                   verify_batches=3, ttft_ms=20)
        ids = [1, 2, 3, 248046]
        rows = audit(report({"strict-mtp": dict(metrics=m, output_ids=ids)}, raw=True))["rows"]
        r = rows[0]
        self.assertEqual(r["status"], "completed")
        self.assertEqual(r["counted_terminal_samples"], 1)
        self.assertEqual(r["post_first_samples"], 3)
        self.assertEqual(r["work"]["nonlookup_proposed"], 7)
        self.assertEqual(r["work"]["nonlookup_accepted"], 2)
        self.assertIsNone(r["work"]["observed_rows_per_post_first_sample"])
        self.assertNotIn("output_ids", r)

    def test_missing_windows_not_zero_and_alias_mismatch(self):
        r, bad = audit(report({"boost-mtp": pair(metric(proposed=3, accepted=1),
                                                 metric(verify_batches=1, verified_batches=2))}))["rows"]
        self.assertIsNone(r["work"]["verified_rows"])
        self.assertIsNone(r["work"]["observed_rows_per_post_first_sample"])
        self.assertEqual(bad["status"], "invalid")

    def test_invalid_inputs(self):
        cases = [
            dict(sampled_tokens=True), dict(proposed=-1), dict(accepted=3, proposed=2),
            dict(proposed=3, accepted=2, lookup_proposed=2, lookup_accepted=0),
            dict(verified_batches=2, verified_rows=1), dict(first_ms=float("inf")),
            dict(decode_tps=0), dict(finish=["stop"]), dict(cached_tokens=1),
        ]
        for change in cases:
            with self.subTest(change=change):
                rows = audit(report({"strict-mtp": pair(metric(**change))}))["rows"]
                self.assertEqual(rows[0]["status"], "invalid")
                json.dumps(rows, allow_nan=False)

    def test_gen_done_conflicts(self):
        for done in ("DONE 4 12 12 60 stop 2 4 0",
                     "DONE 4 12 12 60 stop 2 3 1",
                     "DONE 4 12 12 nan stop 2 3 0",
                     "DONE 4 12 12 60 eos 2 3 0"):
            rows = audit(report({"maya-mtp": pair(metric(proposed=3, accepted=2, done=done))}))["rows"]
            self.assertIn("invalid or inconsistent GEN DONE", rows[0]["issues"])

    def test_raw_ids_contradictions(self):
        for ids in ([1, 2, 3], [248046, 2, 3, 4], [1, 2, True, 248046]):
            r = audit(report({"strict": dict(metrics=metric(), output_ids=ids)}, raw=True))["rows"][0]
            self.assertEqual(r["status"], "invalid")


    def test_cold_cli_gen_report(self):
        a = dict(engine="Anti-Entropy", metrics=metric(proposed=7, accepted=2,
                 lookup_proposed=3, lookup_accepted=1, verify_batches=3, verified_rows=10,
                 ttft_ms=20))
        b = dict(engine="Strata", metrics=metric(proposed=3, accepted=2, ttft_ms=25,
                 prompt_ms=None, prefill_tps=480, done="DONE 4 12 12 60 stop 2 3 0"))
        source = dict(format="ae.compare.strata.v1", sampling=dict(max_tokens=4, draft=True),
                      status="different-contract", runs=[a, b])
        rows = audit(source)["rows"]
        self.assertEqual([r["status"] for r in rows], ["completed", "completed"])
        self.assertEqual(rows[0]["timing"]["first_basis"], "model_sample_from_prompt_start")
        self.assertEqual(rows[1]["timing"]["prefill_basis"], "GEN_to_first_T")
        self.assertEqual(rows[1]["timing"]["gen_internal_prompt_ms"], 12)
        self.assertEqual(rows[0]["work"]["nonlookup_proposed"], 4)
        self.assertEqual(rows[0]["work"]["nonlookup_accepted"], 1)
        self.assertEqual(rows[0]["work"]["observed_rows_per_post_first_sample"], 10 / 3)
        source["runs"].pop()
        self.assertEqual(audit(source)["rows"][-1]["status"], "failed")


    def test_actual_gen_collector_same_timestamp(self):
        # Exercise the producer; the wire clock has no measurable interval,
        # although DONE contains positive internal timings.
        pipe = SimpleNamespace(stdin=StringIO(), stdout=StringIO(
            "T 7\nT 248046\nDONE 2 12 10 8 stop 0 0 0\n"))
        with patch.object(compare_strata, "clock", side_effect=[0, 0, 0, .25]):
            ids, metrics = compare_strata.single_request(pipe, list(range(12)), 4)
        self.assertEqual(ids, [7, 248046])
        a = dict(engine="Anti-Entropy", metrics=metric(ttft_ms=20))
        source = dict(format="ae.compare.strata.v1", sampling=dict(max_tokens=4, draft=False),
                      runs=[a, dict(engine="Strata", metrics=metrics)])
        r = audit(source)["rows"][1]
        self.assertEqual(r["status"], "completed")
        self.assertEqual(r["timing"]["first_ms"], 0)
        self.assertIn("reported_decode_tps", r["timing"]["unavailable"])
        self.assertEqual(r["timing"]["gen_internal_decode_ms"], 8)
        self.assertIsNone(r["timing"]["reported_decode_tps"])

    def test_no_lookup_qwen_pair(self):
        r = audit(report({"strict-mtp": pair(metric(proposed=2, accepted=1,
                                                  lookup_proposed=2, lookup_accepted=1))}))["rows"][0]
        self.assertIn("unexpected lookup in no-lookup Qwen comparison", r["issues"])

    def test_cold_llama_and_external_report(self):
        a = dict(engine="Anti-Entropy", metrics=metric(ttft_ms=20))
        b = dict(engine="llama.cpp", metrics=metric(), timings=dict(prompt_ms=15, cache_n=0),
                 request_to_visible_ms=25, request_ms=150)
        source = dict(format="ae.compare.v1", sampling=dict(max_tokens=4, draft=False),
                      status="different-contract", runs=[a, b, dict(engine="Strata", external=True)])
        rows = audit(source)["rows"]
        self.assertEqual([r["status"] for r in rows], ["completed", "completed", "external"])
        self.assertEqual(rows[1]["timing"]["prompt_ms"], 15)
        self.assertEqual(rows[1]["timing"]["first_ms"], 25)


    def test_raw_native_stop_missing_control_id_external_unknown(self):
        r = audit(report({
            "strict": dict(metrics=metric(ttft_ms=12), output_ids=[1, 2, 3, 4]),
            "llama": dict(metrics=metric(), output_ids=[1, 2, 3, 4])
        }, raw=True))["rows"]
        self.assertIn("AE raw stop contradicts Qwen4 terminal IDs", r[0]["issues"])
        self.assertIsNone(r[0]["counted_terminal_samples"])
        # Other engines may omit EOS from their output trace; do not infer
        # one from a generic stop reason or mark otherwise sound evidence bad.
        self.assertEqual(r[1]["status"], "completed")
        self.assertIsNone(r[1]["counted_terminal_samples"])

    def test_raw_native_qwen4_vocabulary_boundary_does_not_restrict_external(self):
        rows = audit(report({
            "strict": dict(metrics=metric(ttft_ms=12), output_ids=[0, 248319, 41, 248046]),
            "boost": dict(metrics=metric(ttft_ms=12), output_ids=[0, 248319, 248320, 248046]),
            "llama": dict(metrics=metric(), output_ids=[0, 248319, 248320, 248046])
        }, raw=True))["rows"]
        self.assertEqual(rows[0]["status"], "completed")
        self.assertEqual(rows[1]["status"], "invalid")
        self.assertIn("AE raw token outside Qwen4 vocabulary", rows[1]["issues"])
        self.assertEqual(rows[2]["status"], "completed")

    def test_no_speculation_partial_positive_counters(self):
        for counter in ("accepted", "lookup_batches", "verify_batches",
                        "verified_batches", "verified_rows"):
            with self.subTest(counter=counter):
                result = audit(report({"strict": pair(metric(**{counter: 1}))}))["rows"][0]
                self.assertIn("unexpected speculation in no-MTP variant", result["issues"])

    def test_rounded_ae_http_first_and_request_bounds(self):
        first, warm = metric(first_ms=10.1, request_ms=10.070), metric(first_ms=10.1, request_ms=10.049)
        rows = audit(report({"strict": pair(first, warm), "llama": pair(first)}))["rows"]
        self.assertEqual(rows[0]["status"], "completed")
        self.assertIn("invalid request duration", rows[1]["issues"])
        self.assertIn("invalid request duration", rows[2]["issues"])

    def test_native_paired_http_terminal_only_has_no_visible_event(self):
        for first in (None, 1.0):
            r = audit(report({"strict": pair(metric(sampled_tokens=1, decode_tps=None,
                                                    first_ms=first))}))["rows"][0]
            self.assertEqual(r["status"], "invalid")
            self.assertIn("missing or impossible AE HTTP first visible event", r["issues"])

    def test_failed_report_or_row_cannot_pass_and_unknown_finish_is_not_echoed(self):
        source = report({"strict": pair(metric(error=""), metric(finish="local/private/path"))})
        source["status"] = "failed"
        rows = audit(source)["rows"]
        self.assertEqual([r["status"] for r in rows], ["failed", "invalid", "failed"])
        self.assertIsNone(rows[1]["finish"])
        self.assertNotIn("local/private/path", json.dumps(rows))

    def test_external_cannot_replace_measurement_and_failed_row_remains_failed(self):
        source = dict(format="ae.compare.v1", sampling=dict(max_tokens=4),
                      runs=[dict(engine="Anti-Entropy", metrics=metric(ttft_ms=20)),
                            dict(engine="llama.cpp", external=True)])
        self.assertEqual([r["status"] for r in audit(source)["rows"]],
                         ["completed", "invalid", "failed"])
        source["runs"][1] = dict(engine="llama.cpp", status="failed", metrics=metric())
        self.assertEqual([r["status"] for r in audit(source)["rows"]], ["completed", "failed"])

    def test_malformed_report_objects(self):
        for source in ([], {"format": "ae.compare.v1", "sampling": None}):
            with self.subTest(source=source), self.assertRaises(ValueError):
                audit(source)

    def test_partial_lookup_counter_contradiction(self):
        for counters in (dict(proposed=2, lookup_proposed=3),
                         dict(accepted=1, lookup_accepted=2),
                         dict(lookup_proposed=0, lookup_accepted=1)):
            with self.subTest(counters=counters):
                r = dict(engine="Anti-Entropy", metrics=metric(ttft_ms=20, **counters))
                source = dict(format="ae.compare.v1", sampling=dict(max_tokens=4, draft=True), runs=[r])
                self.assertIn("lookup counters are not a subset of total proposals",
                              audit(source)["rows"][0]["issues"])

    def test_cli_rejects_duplicate_json_fields(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "duplicate.json"
            path.write_text('{"format":"ae.compare.v1","format":"ae.compare.raw.v1"}',
                            encoding="utf-8")
            p = subprocess.run([sys.executable, "tools/audit_engine_timing.py", str(path)],
                               capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertEqual(json.loads(p.stdout), [{"error":"invalid report","rows":[]}])

    def test_cli_retains_failed_engine_without_private_error_or_text(self):
        fixture = report({"strict": pair(metric()), "llama": {"error": "private-path"}})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "synthetic.json"
            path.write_text(json.dumps(fixture), encoding="utf-8")
            p = subprocess.run([sys.executable, "tools/audit_engine_timing.py", str(path)],
                               capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertNotIn("private-path", p.stdout)
        result = json.loads(p.stdout)[0]
        self.assertEqual([r["status"] for r in result["rows"]], ["completed", "completed", "failed"])


if __name__ == "__main__":
    unittest.main()
