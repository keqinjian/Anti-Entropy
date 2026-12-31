"""Opt-in catalog reads with a fake HTTPS connection and a temporary cache."""
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import observation, studio_community as community


def sample(*passed):
    gpu = dict(name="RTX 4090", sm=89, vram_mib=49152, device_gbps=870.1,
               fp32_tflops=55.4, copy_gbps=25.1, mapped_gbps=24.3)
    report = dict(format=observation.FORMAT, engine=observation.ENGINE, platform="windows",
                  kind="benchmark" if passed else "hardware", cores=4, gpus=[gpu])
    if passed:
        cases = [dict(input_tokens=n, output_tokens=128, cached_tokens=0, prompt_ms=420,
                      decode_ms=823, total_ms=1252, ttft_ms=429, passed=ok)
                 for n, ok in zip(observation.INPUT_TOKENS, passed)]
        report["benchmark"] = dict(observation.CONDITIONS, ram_mib=26624, pinned_mib=128, grants_mib=[45056],
                                   layers=[40], window=1024, mtp=2, lookup=7, resident=40, cases=cases)
    return dict(id=observation.digest(report), report=report, metrics=observation.metrics(report))


def catalog(*rows):
    return json.dumps(dict(format=community.FORMAT, records=rows)).encode()


class Reply(BytesIO):
    def __init__(self, body, status=200, **headers):
        super().__init__(body)
        self.status = status
        self.getheader = headers.get


class CommunityTest(unittest.TestCase):
    def setUp(self):
        https = patch.object(community, "HTTPSConnection")
        self.connect = https.start()
        self.addCleanup(https.stop)
        self.conn = self.connect.return_value
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "state"
        self.store = community.Community(self.root)

    def fetch(self, body, status=200, **headers):
        self.conn.getresponse.return_value = Reply(body, status, **headers)
        self.store.update(True)

    def test_only_explicit_get_then_deduplicate_restore_and_clear_offline(self):
        self.assertFalse(self.store.enabled)
        for flag in (None, 1, "true"):
            with self.assertRaises(ValueError):
                self.store.update(flag)
        self.connect.assert_not_called()
        rows = [sample(), sample(False, False), sample(True, False), sample(True, True)]
        body = catalog(*rows, rows[1])
        self.fetch(body, **{"Content-Length": str(len(body))})
        self.connect.assert_called_once_with("keqinjian.github.io", timeout=community.TIMEOUT)
        self.conn.request.assert_called_once_with("GET", "/Anti-Entropy-Observatory/data-v2.json",
                                                  headers={"Accept": "application/json"})
        self.assertCountEqual(self.store.records, [row["report"] for row in rows])
        restored = community.Community(self.root)
        self.assertEqual(restored.records, self.store.records)
        restored.update(False)
        self.assertFalse(restored.enabled)
        self.assertFalse(community.Community(self.root).enabled)
        self.assertEqual(list(self.root.iterdir()), [])
        self.connect.assert_called_once()

    def test_invalid_record_prevents_partial_replacement(self):
        self.fetch(catalog(sample()))
        saved = self.store.path.read_bytes()
        row = sample(True, False)
        for bad in (dict(row, id="0" * 64), dict(row, extra=True),
                    dict(row, report=dict(row["report"], path="/private")),
                    dict(row, metrics=dict(row["metrics"], passed=True)),
                    dict(row, metrics=dict(row["metrics"], decode=99999))):
            with self.assertRaises(ValueError):
                self.fetch(catalog(sample(True, True), bad))
            self.assertEqual(self.store.records, [sample()["report"]])
            self.assertEqual(self.store.path.read_bytes(), saved)

    def test_old_cache_remains_available_without_a_download(self):
        record = sample()
        record["report"]["engine"] = observation.LEGACY_ENGINE
        record["id"] = observation.digest(record["report"])
        self.root.mkdir()
        self.store.path.write_bytes(json.dumps(dict(format="ae-catalog-v1", records=[record])).encode())
        restored = community.Community(self.root)
        self.assertEqual(restored.records, [record["report"]])
        self.assertIsNone(restored.prior())
        self.connect.assert_not_called()

    def test_no_redirect_and_bounded_download(self):
        body = catalog()
        with self.assertRaises(ValueError):
            self.fetch(body, 302, Location="https://example.invalid")
        self.conn.request.assert_called_once()
        with self.assertRaises(ValueError):
            self.fetch(body, **{"Content-Length": str(len(body) + 1)})
        with patch.object(community, "MAX_BYTES", 20), self.assertRaises(ValueError):
            self.fetch(body)
        with patch.object(community, "monotonic", side_effect=[0, 99]), self.assertRaises(ValueError):
            self.fetch(body)
        self.assertFalse(self.store.enabled)
        self.assertFalse(self.root.exists())

    def test_empty_is_enabled_but_damaged_cache_stays_offline(self):
        self.fetch(catalog())
        self.assertTrue(community.Community(self.root).enabled)
        with patch.object(Path, "replace", side_effect=PermissionError), self.assertRaises(ValueError):
            self.fetch(catalog(sample()))
        self.assertEqual(list(self.root.iterdir()), [self.store.path])
        self.assertEqual(community.Community(self.root).records, [])
        self.store.path.write_bytes(b'{"format":"ae-catalog-v1","records":[],"records":[]}')
        self.assertFalse(community.Community(self.root).enabled)
        self.assertEqual(self.connect.call_count, 2)
