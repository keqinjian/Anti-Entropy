"""Pinned Flash Next download coverage with synthetic files, never a live transfer."""
import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from urllib.error import HTTPError
import unittest
from unittest.mock import patch

from tools import studio_weights as weights


class Response(BytesIO):
    def __init__(self, data, start=0):
        super().__init__(data[start:])
        self.status = 206 if start else 200
        self.headers = {"Content-Range": f"bytes {start}-{len(data)-1}/{len(data)}",
                        "Content-Length": str(len(data)-start)}


class FlashDownloadTest(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.state = self.root / "state"
        self.parent = self.root / "模型 目录"
        self.variant = weights.FLASH_VARIANT
        self.folder = weights.target(str(self.parent), self.variant)
        self.params = dict(mode="start", parent=str(self.parent), variant=self.variant)

    def test_pinned_manifest_and_variant_specific_sources(self):
        job = weights.Download(self.state)
        self.assertEqual(job.snapshot()["variant"], weights.DEFAULT_VARIANT)
        info = job.control(self.params | {"mode": "inspect"})
        self.assertEqual(info["total"], 83848431296)
        self.assertEqual(info["total"], info["required"])
        self.assertEqual(info["folder"], str(self.folder))
        self.assertEqual(info["model_id"], "qwen3.8-flash-next-q8g")
        self.assertFalse(info["mtp"])
        self.assertTrue(info["experimental"])
        self.assertEqual(info["source"], "huggingface")
        self.assertEqual(info["sources"], {"huggingface": "Hugging Face"})
        self.assertEqual(info["revision"], "148a8d27f94a3965e3acaf9044b15b49356ae839")
        root = f"https://huggingface.co/{weights.FLASH_REPO}"
        self.assertEqual(info["model_url"], f"{root}/tree/{info['revision']}")
        self.assertEqual(info["license_url"], f"{root}/blob/{info['revision']}/LICENSE")
        self.assertEqual(info["license_name"], "Qwen Community License 1.0")
        self.assertEqual(weights.shards(self.variant), (
            ("Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-IQ3_S-00001-of-00002.gguf", 55048292864,
             "d86514044309167f47127d2a3e06bc2cec2a293e9b85e059c312a4c268f38be2"),
            ("Qwen3.8-Flash-Next-GSQ-RCO-uncensored-q8g-IQ3_S-00002-of-00002.gguf", 28800138432,
             "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"),
        ))
        for name, *_ in weights.shards(self.variant):
            self.assertEqual(weights.shard_url("huggingface", name, self.variant),
                             f"{root}/resolve/{info['revision']}/{name}")
        self.assertEqual(weights.target(str(self.folder), self.variant), self.folder)
        self.assertFalse(self.folder.exists())
        self.assertIsNone(job.worker)
        for mode in ("inspect", "start"):
            with self.assertRaisesRegex(ValueError, "来源"):
                job.control(self.params | {"mode": mode, "source": "modelscope"})
        self.assertIsNone(job.worker)

    def test_flash_resume_sha_and_separate_receipt(self):
        first, second = b"first-main", b"second-ple"
        names = [name for name, _, _ in weights.FLASH_SHARDS]
        fixed = tuple((name, len(data), hashlib.sha256(data).hexdigest())
                      for name, data in zip(names, (first, second)))
        self.folder.mkdir(parents=True)
        (self.folder / names[0]).write_bytes(first)
        weights.partial(self.folder / names[1]).write_bytes(second[:4])
        with patch.object(weights, "FLASH_SHARDS", fixed):
            job = weights.Download(self.state)
            self.assertEqual(weights.inspect(self.folder, self.variant)["required"], len(second)-4)
            with patch.object(weights, "urlopen", return_value=Response(second, 4)) as http:
                job.control(self.params)
                job.worker.join(5)
                self.assertFalse(job.worker.is_alive())
                self.assertEqual(http.call_count, 1)
                request = http.call_args.args[0]
                self.assertEqual(request.get_header("Range"), "bytes=4-")
                self.assertTrue(request.full_url.endswith("/" + names[1]))
            snap = job.snapshot()
            self.assertEqual(snap["status"], "ready")
            self.assertEqual(snap["model_id"], "qwen3.8-flash-next-q8g")
            self.assertEqual((self.folder / names[1]).read_bytes(), second)
            self.assertTrue(job.receipt(self.variant).is_file())
            self.assertFalse(job.receipt(weights.DEFAULT_VARIANT).exists())
            self.assertFalse(job.receipt("iq3_xxs").exists())
            self.assertEqual(weights.Download(self.state).snapshot()["status"], "ready")
            # No valid two-shard receipt after losing the PLE shard.
            (self.folder / names[1]).unlink()
            self.assertEqual(weights.Download(self.state).snapshot()["status"], "paused")

    def test_invalid_ple_hash_never_admitted(self):
        first, second = b"main", b"ple!"
        names = [name for name, _, _ in weights.FLASH_SHARDS]
        fixed = tuple((name, len(data), hashlib.sha256(data).hexdigest())
                      for name, data in zip(names, (first, second)))
        self.folder.mkdir(parents=True)
        (self.folder / names[0]).write_bytes(first)
        with patch.object(weights, "FLASH_SHARDS", fixed):
            job = weights.Download(self.state)
            with patch.object(weights, "urlopen", return_value=Response(b"bad!")):
                job.control(self.params)
                job.worker.join(5)
            self.assertEqual(job.snapshot()["status"], "error")
            self.assertIn("SHA-256", job.snapshot()["error"])
            self.assertFalse((self.folder / names[1]).exists())
            self.assertEqual((self.folder / names[0]).read_bytes(), first)
            self.assertTrue(list(self.folder.glob("*.bad")))
            self.assertNotEqual(weights.Download(self.state).snapshot()["status"], "ready")

    def test_http_failure_only_offers_supported_sources(self):
        for variant in (self.variant, weights.DEFAULT_VARIANT):
            with self.subTest(variant=variant):
                name = weights.shards(variant)[0][0]
                manifest = ((name, 1, hashlib.sha256(b"x").hexdigest()),)
                manifest_attr = "FLASH_SHARDS" if variant == self.variant else "SHARDS"
                with patch.object(weights, manifest_attr, manifest):
                    job = weights.Download(self.state)
                    failure = HTTPError("https://example.invalid", 503, "Unavailable", {}, None)
                    with patch.object(weights, "urlopen", side_effect=failure):
                        job.control(self.params | {"variant": variant})
                        job.worker.join(5)
                    self.assertFalse(job.worker.is_alive())
                    snap = job.snapshot()
                    self.assertEqual(snap["status"], "error")
                    self.assertIn("HTTP 503", snap["error"])
                    self.assertEqual("切换来源" in snap["error"], variant != self.variant)

    def test_one_worker_across_model_families(self):
        name = weights.FLASH_SHARDS[0][0]
        payload = b"abcdef"
        started, release = Event(), Event()

        def hold(request, timeout):
            started.set()
            release.wait(5)
            return Response(payload)

        with patch.object(weights, "FLASH_SHARDS", ((name, len(payload), hashlib.sha256(payload).hexdigest()),)):
            job = weights.Download(self.state)
            with patch.object(weights, "urlopen", side_effect=hold):
                job.control(self.params)
                try:
                    self.assertTrue(started.wait(3))
                    with self.assertRaisesRegex(ValueError, "已有下载任务"):
                        job.control(dict(mode="start", parent=str(self.parent)))
                    with self.assertRaisesRegex(ValueError, "下载任务已改变"):
                        job.control(dict(mode="pause", variant=weights.DEFAULT_VARIANT))
                    self.assertFalse(job.stop.is_set())
                finally:
                    release.set()
                    job.worker.join(5)
                self.assertEqual(job.snapshot()["status"], "ready")
