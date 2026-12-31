"""Offline coverage for the fixed preview download. Never fetch weights in the test suite."""
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import studio_weights as weights


class Response(BytesIO):
    def __init__(self, data, start):
        super().__init__(data[start:])
        self.status = 206 if start else 200
        self.headers = {"Content-Range": f"bytes {start}-{len(data)-1}/{len(data)}"}


class DownloadTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.home = Path(root.name)
        self.state = self.home / "state"
        self.params = dict(mode="start", parent=str(self.home / "模型 目录"))
        self.folder = weights.target(self.params["parent"])
        self.folder.mkdir(parents=True)
        self.payload = {"a.gguf": b"first", "b.gguf": b"second"}
        patcher = patch.object(weights, "SHARDS", tuple(
            (name, len(data), hashlib.sha256(data).hexdigest()) for name, data in self.payload.items()))
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_job(self, response):
        job = weights.Download(self.state)
        with patch.object(weights, "urlopen", return_value=response) as http:
            job.control(self.params)
            job.worker.join(4)
            self.assertFalse(job.worker.is_alive())
        return job.snapshot(), http

    def test_resume_existing_and_reopen(self):
        (self.folder / "a.gguf").write_bytes(b"first")
        (self.folder / "b.gguf.part").write_bytes(b"sec")
        self.assertEqual(weights.inspect(self.folder)["required"], 3)
        state, http = self.run_job(Response(b"second", 3))
        self.assertEqual(state["status"], "ready")
        self.assertEqual(http.call_count, 1)
        self.assertEqual(http.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual((self.folder / "b.gguf").read_bytes(), b"second")
        self.assertEqual(weights.Download(self.state).snapshot()["status"], "ready")
        (self.folder / "b.gguf").write_bytes(b"short")
        self.assertNotEqual(weights.Download(self.state).snapshot()["status"], "ready")

    def test_invalid_download_never_published(self):
        state, _ = self.run_job(Response(b"wrong", 0))
        self.assertEqual(state["status"], "error")
        self.assertIn("SHA-256", state["error"])
        self.assertFalse((self.folder / "a.gguf").exists())

    def test_local_conflict_untouched(self):
        path = self.folder / "a.gguf"
        path.write_bytes(b"other")
        state, http = self.run_job(None)
        http.assert_not_called()
        self.assertEqual(state["status"], "error")
        self.assertEqual(path.read_bytes(), b"other")

    def test_ignored_range_does_not_append(self):
        path = self.folder / "a.gguf.part"
        path.write_bytes(b"fir")
        state, _ = self.run_job(Response(b"first", 0))
        self.assertEqual(state["status"], "error")
        self.assertEqual(path.read_bytes(), b"fir")

    def test_one_writer_per_folder(self):
        from threading import Event
        opened, resume = Event(), Event()

        def hold(request, timeout):
            opened.set()
            resume.wait(4)
            return Response(self.payload[request.full_url.split("/")[-1]], 0)

        first = weights.Download(self.state)
        second = weights.Download(self.home / "other")
        with patch.object(weights, "urlopen", side_effect=hold) as http:
            first.control(self.params)
            try:
                self.assertTrue(opened.wait(2))
                with self.assertRaisesRegex(ValueError, "下载任务已改变"):
                    first.control(dict(mode="pause", variant="iq3_xxs"))
                self.assertFalse(first.stop.is_set())
                second.control(self.params)
                second.worker.join(1)
                self.assertEqual(second.snapshot()["status"], "error")
                self.assertEqual(http.call_count, 1)
            finally:
                resume.set()
                first.worker.join(3)
                second.worker.join(3)
        self.assertEqual(first.snapshot()["status"], "ready")

    def test_restart_when_one_shard_was_removed(self):
        for name, data in self.payload.items():
            (self.folder / name).write_bytes(data)
        self.assertEqual(self.run_job(None)[0]["status"], "ready")
        (self.folder / "a.gguf").unlink()
        saved = weights.Download(self.state).snapshot()
        self.assertEqual(saved["parent"], self.params["parent"])
        self.assertEqual(saved["status"], "paused")
        self.assertEqual(weights.inspect(self.folder)["required"], 5)

    def test_two_bad_responses_leave_the_path_retryable(self):
        for _ in range(2):
            state, _ = self.run_job(Response(b"wrong", 0))
            self.assertEqual(state["status"], "error")
            self.assertEqual(weights.inspect(self.folder)["required"], 11)
