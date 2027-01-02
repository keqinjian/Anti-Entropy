"""Exercise both pinned sources offline with a six-byte shard."""
import hashlib
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from tools import studio_weights as weights


class MirrorTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.file = weights.target(root.name) / weights.SHARDS[0][0]
        self.digest = hashlib.sha256(b"abcdef").hexdigest()
        shards = patch.object(weights, "SHARDS", ((self.file.name, 6, self.digest),))
        shards.start()
        self.addCleanup(shards.stop)

    def download(self, data, headers=None, **options):
        response = BytesIO(data)
        response.status = 206 if headers else 200
        response.headers = headers or {}
        job = weights.Download(self.root)
        with patch.object(weights, "urlopen", return_value=response) as http:
            job.control(dict(mode="start", parent=str(self.root), **options))
            job.worker.join(3)
            self.assertFalse(job.worker.is_alive())
        return job.snapshot(), http.call_args.args[0]

    def test_resume_on_modelscope_after_huggingface_interruption(self):
        state, first = self.download(b"abc")
        self.assertEqual(state["status"], "error")
        self.assertEqual(state["source"], "huggingface")
        self.assertEqual(state["sources"]["modelscope"], "ModelScope")
        self.assertEqual(first.full_url, f"https://huggingface.co/{weights.REPO}/resolve/"
                                         f"{weights.REVISION}/UD-Q6_K_XL/{self.file.name}")
        headers = {"Content-Range": "bytes 3-5/6", "X-Linked-ETag": self.digest}
        state, second = self.download(b"def", headers, source="modelscope")
        self.assertEqual(second.get_header("Range"), "bytes=3-")
        url = urlsplit(second.full_url)
        self.assertEqual((url.scheme, url.netloc, url.path),
                         ("https", "modelscope.cn", f"/api/v1/models/{weights.REPO}/repo"))
        self.assertEqual(parse_qs(url.query), {
            "Revision": ["0cf55b45d14d0748b18b60b317acef3f8acf6091"],
            "FilePath": [f"UD-Q6_K_XL/{self.file.name}"],
        })
        self.assertEqual(state["status"], "ready")
        self.assertEqual(self.file.read_bytes(), b"abcdef")
        restored = weights.Download(self.root).snapshot()
        self.assertEqual((restored["status"], restored["source"]), ("ready", "modelscope"))

    def test_wrong_revision_preserves_partial_and_body_is_always_hashed(self):
        self.file.parent.mkdir()
        partial = weights.partial(self.file)
        partial.write_bytes(b"abc")
        headers = {"Content-Range": "bytes 3-5/6", "X-Linked-ETag": "0" * 64}
        state, _ = self.download(b"def", headers, source="modelscope")
        self.assertIn("SHA-256", state["error"])
        self.assertEqual(partial.read_bytes(), b"abc")
        headers["X-Linked-ETag"] = self.digest
        state, _ = self.download(b"xyz", headers, source="modelscope")
        self.assertIn("SHA-256", state["error"])
        self.assertFalse(self.file.exists())

    def test_old_receipt_and_unknown_source(self):
        self.file.parent.mkdir()
        self.file.write_bytes(b"abcdef")
        stamp = self.file.stat()
        receipt = dict(parent=str(self.root), revision=weights.REVISION,
                       stamps=[[stamp.st_size, stamp.st_mtime_ns]])  # legacy two-field receipt
        weights.Download(self.root).record.write_text(json.dumps(receipt), encoding="utf-8")
        job = weights.Download(self.root)
        self.assertEqual(job.snapshot()["status"], "paused")
        self.assertEqual(job.snapshot()["done"], 6)
        with self.assertRaisesRegex(ValueError, "来源"):
            job.control(dict(mode="start", parent=str(self.root), source="https://example.org"))
        self.assertIsNone(job.worker)
        with patch.object(weights, "urlopen") as http:
            job.control(dict(mode="start", parent=str(self.root)))
            job.worker.join(3)
            http.assert_not_called()
        self.assertEqual(job.snapshot()["status"], "ready")
        new_receipt = json.loads(job.record.read_text(encoding="utf-8"))
        self.assertEqual(len(new_receipt["stamps"][0]), 5)
        self.assertEqual(new_receipt["manifest"], [[self.file.name, 6, self.digest]])
        self.assertEqual(weights.Download(self.root).snapshot()["status"], "ready")

    def test_variant_manifest_and_pinned_mirrors(self):
        job = weights.Download(self.root)
        self.assertEqual(job.snapshot()["variant"], "q6_k_xl")
        info = job.control(dict(mode="inspect", variant="iq3_xxs", parent=str(self.root)))
        self.assertEqual((info["quantization"], info["bytes"], info["required"]),
                         ("UD-IQ3_XXS", 28822122784, 28822122784))
        self.assertEqual(Path(info["folder"]), self.root.resolve() / weights.IQ3_FOLDER)
        self.assertEqual(info["revision"], "e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda")
        self.assertTrue(info["mtp"] and info["experimental"])
        name = weights.IQ3_SHARDS[0][0]
        self.assertEqual(weights.shard_url("huggingface", name, "iq3_xxs"),
                         f"https://huggingface.co/{weights.REPO}/resolve/{info['revision']}/UD-IQ3_XXS/{name}")
        self.assertEqual(parse_qs(urlsplit(weights.shard_url("modelscope", name, "iq3_xxs")).query), {
            "Revision": ["4f337fc72572913dbcadce9390076d255c6586e0"], "FilePath": [f"UD-IQ3_XXS/{name}"],
        })
        for variant in ("../custom", None, []):
            with self.assertRaisesRegex(ValueError, "量化版本"):
                job.control(dict(mode="start", parent=str(self.root), variant=variant))
        self.assertIsNone(job.worker)

    def test_variants_keep_separate_resume_and_integrity_records(self):
        self.assertEqual(self.download(b"abcdef")[0]["status"], "ready")
        name = weights.IQ3_SHARDS[0][0]
        iq = self.root / weights.IQ3_FOLDER / name
        with patch.object(weights, "IQ3_SHARDS", ((name, 6, self.digest),)):
            state, _ = self.download(b"abc", variant="iq3_xxs")
            self.assertEqual([v["status"] for v in state["variants"]], ["ready", "error", "idle"])
            headers = {"Content-Range": "bytes 3-5/6", "X-Linked-ETag": self.digest}
            state, request = self.download(b"def", headers, variant="iq3_xxs", source="modelscope")
            self.assertEqual(request.get_header("Range"), "bytes=3-")
            self.assertEqual((state["status"], state["variant"]), ("ready", "iq3_xxs"))
            self.assertEqual(iq.read_bytes(), b"abcdef")
            self.assertEqual(self.file.read_bytes(), b"abcdef")
            iq.unlink()
            restored = weights.Download(self.root).snapshot()["variants"]
            self.assertEqual([(d["status"], d["source"]) for d in restored],
                             [("ready", "huggingface"), ("paused", "modelscope"), ("idle", "huggingface")])
