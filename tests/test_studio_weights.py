"""Offline coverage for the fixed preview download. Never fetch weights in the test suite."""
import hashlib
from io import BytesIO
import os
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


class TransferOriginTest(unittest.TestCase):
    def test_https_provider_cdn_and_redirect_policy(self):
        from urllib.request import Request
        domains = weights._DOWNLOAD_DOMAINS["huggingface.co"]
        redirect = weights._DownloadRedirect(domains)
        request = Request("https://huggingface.co/example/repo/resolve/main/model.gguf",
                          headers={"Range": "bytes=5-"})
        for url in ("https://us.aws.cdn.hf.co/model", "https://cdn-lfs.huggingface.co/model"):
            result = redirect.redirect_request(request, None, 302, "Found", {}, url)
            self.assertEqual(result.full_url, url)
            self.assertEqual(result.get_header("Range"), "bytes=5-")
        for url in ("http://huggingface.co/model", "https://example.org/model",
                    "https://huggingface.co:8443/model", "https://user@huggingface.co/model"):
            with self.subTest(url=url), self.assertRaises(weights.ResponseMismatch):
                redirect.redirect_request(request, None, 302, "Found", {}, url)
        self.assertTrue(weights._trusted_download_url("https://cdn-lfs-cn-1.modelscope.cn/model",
                                                       weights._DOWNLOAD_DOMAINS["modelscope.cn"]))
        with self.assertRaises(weights.ResponseMismatch):
            weights.urlopen(Request("https://example.org/model"), timeout=1)


class FileStampTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "model.gguf"
        self.path.write_bytes(b"ordinary local data")

    def test_windows_style_path_birthtime_differs_from_handle_ctime(self):
        """Emulate CPython #157671 on every CI platform."""
        from types import SimpleNamespace
        real_path_info = weights._path_file_info

        def birth_stamp(path):
            info = real_path_info(path)
            if info is None:
                return None
            return SimpleNamespace(st_mode=info.st_mode, st_size=info.st_size,
                st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns-1234567,
                st_dev=info.st_dev, st_ino=info.st_ino, st_nlink=info.st_nlink)

        with patch.object(weights, "_WINDOWS_FILE_STAMPS", True),              patch.object(weights, "_path_file_info", side_effect=birth_stamp):
            with self.path.open("rb") as stream:
                expected = os.fstat(stream.fileno())
                self.assertNotEqual(birth_stamp(self.path).st_ctime_ns, expected.st_ctime_ns)
                self.assertEqual(weights._fingerprint(weights.file_stamp(self.path)),
                                 weights._fingerprint(expected))
            self.assertIsNone(weights.file_stamp(self.path.with_name("absent")))

    def test_path_identity_mismatch_is_not_accepted(self):
        from types import SimpleNamespace
        real_path_info = weights._path_file_info

        def wrong_inode(path):
            info = real_path_info(path)
            if info is None:
                return None
            return SimpleNamespace(st_mode=info.st_mode, st_size=info.st_size,
                st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns,
                st_dev=info.st_dev, st_ino=info.st_ino+1, st_nlink=info.st_nlink)

        if not self.path.stat().st_ino:
            self.skipTest("filesystem does not expose an inode identity")
        with patch.object(weights, "_WINDOWS_FILE_STAMPS", True),              patch.object(weights, "_path_file_info", side_effect=wrong_inode):
            with self.assertRaisesRegex(ValueError, "本机文件已改变"):
                weights.file_stamp(self.path)

    @unittest.skipUnless(os.name == "nt", "real Windows descriptor metadata check")
    def test_windows_canonical_stamp_matches_open_descriptor(self):
        self.path.write_bytes(b"a changed timestamp")
        with self.path.open("rb") as stream:
            expected = os.fstat(stream.fileno())
            self.assertEqual(weights._fingerprint(weights.file_stamp(self.path)),
                             weights._fingerprint(expected))



class TransportLoopbackTest(unittest.TestCase):
    """Exercise actual HTTP range reads, not only mocked response objects."""

    payload = b"0123456789abcdef"

    def setUp(self):
        import http.server
        import threading
        import time
        from urllib.request import urlopen

        opener = patch.object(weights, "urlopen", urlopen)
        opener.start()
        self.addCleanup(opener.stop)
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.home = Path(root.name)
        self.path = self.home / "model.gguf"
        self.digest = hashlib.sha256(self.payload).hexdigest()
        self.requests = []
        case = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                route, requested = self.path, self.headers.get("Range")
                case.requests.append((route, requested))
                payload = case.payload
                start, end = 0, len(payload)-1
                if requested:
                    first, last = requested.removeprefix("bytes=").split("-")
                    start = int(first)
                    end = int(last) if last else end
                if route == "/slow":
                    time.sleep(0.08)
                if route == "/failure" and requested:
                    self.send_error(503)
                    return
                self.send_response(206 if requested else 200)
                if requested:
                    position = start + 1 if route == "/wrong" else start
                    self.send_header("Content-Range", f"bytes {position}-{end}/{len(payload)}")
                self.send_header("Content-Length", str(end-start+1))
                self.end_headers()
                body = payload[start:end+1]
                if route in ("/failure", "/retry") and not requested:
                    body = body[:5]
                self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        worker.start()

        def close():
            server.shutdown()
            server.server_close()
            worker.join(1)

        self.addCleanup(close)
        self.url = f"http://127.0.0.1:{server.server_port}"
        self.stop = threading.Event()
        self.events, self.progress = [], []

    def transfer(self, sources, **options):
        weights.transfer(self.path, len(self.payload), self.digest, self.stop,
                         lambda phase, done: self.progress.append((phase, done)),
                         {k: self.url + v for k, v in sources.items()},
                         event=self.events.append, **options)

    def test_ranks_bounded_range_samples_real_throughput(self):
        with patch.object(weights, "PROBE_BYTES", 4):
            ranked = weights.rank_sources(len(self.payload), self.digest, self.stop,
                {"slow": self.url + "/slow", "fast": self.url + "/good"}, self.events.append)
        self.assertEqual(list(ranked), ["fast", "slow"])
        self.assertEqual(self.requests, [("/slow", "bytes=0-3"), ("/good", "bytes=0-3")])
        self.assertEqual([p["status"] for p in self.events[-1]["probes"]], ["ok", "ok"])
        self.assertFalse(self.path.exists())
        self.assertFalse(weights.partial(self.path).exists())

    def test_retry_from_same_connection_offset(self):
        self.transfer({"huggingface": "/retry"}, attempts=2)
        self.assertEqual(self.requests, [("/retry", None), ("/retry", "bytes=5-")])
        self.assertTrue(any(e["phase_kind"] == "retry" for e in self.events))
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertFalse(weights.partial(self.path).exists())

    def test_fallback_exact_offset_after_exhaustion(self):
        self.transfer({"huggingface": "/failure", "modelscope": "/good"}, attempts=2)
        self.assertEqual(self.requests, [("/failure", None), ("/failure", "bytes=5-"), ("/good", "bytes=5-")])
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual([e["active_source"] for e in self.events if e["phase_kind"] == "connect"],
                         ["huggingface", "huggingface", "modelscope"])

    def test_manual_choice_never_switches_and_keeps_partial(self):
        with self.assertRaises(weights.TransferInterrupted):
            self.transfer({"huggingface": "/failure"}, attempts=1)
        self.assertEqual(self.requests, [("/failure", None)])
        self.assertEqual(weights.partial(self.path).read_bytes(), self.payload[:5])
        self.assertFalse(self.path.exists())

    def test_bad_range_does_not_append_and_next_mirror_can_resume(self):
        weights.partial(self.path).write_bytes(self.payload[:5])
        self.transfer({"huggingface": "/wrong", "modelscope": "/good"}, attempts=2)
        self.assertEqual(self.requests, [("/wrong", "bytes=5-"), ("/good", "bytes=5-")])
        self.assertEqual(self.path.read_bytes(), self.payload)

    def test_pause_interrupts_retry_delay(self):
        def stop_on_retry(event):
            self.events.append(event)
            if event["phase_kind"] == "retry":
                self.stop.set()

        weights.transfer(self.path, len(self.payload), self.digest, self.stop, lambda *_: None,
                         {"huggingface": self.url + "/retry"}, event=stop_on_retry, attempts=2)
        self.assertEqual(self.requests, [("/retry", None)])
        self.assertEqual(weights.partial(self.path).read_bytes(), self.payload[:5])
        self.assertFalse(self.path.exists())

    def test_auto_job_uses_measured_source_and_restores_receipt(self):
        names = ("a.gguf", "b.gguf")
        manifest = tuple((name, len(self.payload), self.digest) for name in names)
        state = self.home / "state"
        with patch.object(weights, "SHARDS", manifest), patch.object(weights, "PROBE_BYTES", 4), \
             patch.object(weights, "shard_url", side_effect=lambda source, *_:
                          self.url + ("/good" if source == "modelscope" else "/slow")):
            job = weights.Download(state)
            self.assertEqual(job.snapshot()["source"], weights.AUTO_SOURCE)
            job.control(dict(mode="start", parent=str(self.home), source=weights.AUTO_SOURCE))
            job.worker.join(3)
            self.assertFalse(job.worker.is_alive())
            snap = job.snapshot()
            self.assertEqual((snap["status"], snap["source"], snap["active_source"]),
                             ("ready", "auto", "modelscope"))
            self.assertEqual(snap["done"], snap["total"])
            self.assertEqual(snap["verified"], snap["total"])
            self.assertEqual((snap["network_bytes_s"], snap["eta_seconds"]), (0, None))
            restored = weights.Download(state).snapshot()
            self.assertEqual((restored["status"], restored["source"], restored["active_source"]),
                             ("ready", "auto", "modelscope"))

    def test_git_blob_reference_and_hash_failure(self):
        path = self.home / "config.json"
        digest = hashlib.sha1(b"blob 16\0" + self.payload, usedforsecurity=False).hexdigest()
        weights.transfer(path, len(self.payload), digest, self.stop, lambda *_: None,
                         {"huggingface": self.url + "/good"}, algorithm="git-sha1")
        self.assertEqual(path.read_bytes(), self.payload)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            weights.transfer(self.path, len(self.payload), "0" * 64, self.stop, lambda *_: None,
                {"huggingface": self.url + "/good", "modelscope": self.url + "/good"})
        self.assertFalse(self.path.exists())
        self.assertTrue((self.home / "model.gguf.bad").is_file())
        # A final mismatch must not silently retry another mirror.
        self.assertEqual(self.requests, [("/good", None), ("/good", None)])

    def test_empty_file_and_single_source_hash_requirement(self):
        path = self.home / "empty"
        weights.transfer(path, 0, hashlib.sha256(b"").hexdigest(), self.stop, lambda *_: None,
                         {"huggingface": self.url + "/good"})
        self.assertEqual(path.read_bytes(), b"")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            weights.transfer(self.path, len(self.payload), "0" * 40, self.stop, lambda *_: None,
                {"huggingface": self.url + "/good", "modelscope": self.url + "/good"}, algorithm="git-sha1")
        self.assertEqual(self.requests, [])

    def test_progress_retained_hashing_and_final_integrity_are_distinct(self):
        manifest = tuple((name, len(self.payload), self.digest) for name in ("a.gguf", "b.gguf"))
        state = self.home / "state"
        folder = weights.target(str(self.home))
        folder.mkdir()
        weights.partial(folder / "a.gguf").write_bytes(self.payload[:5])
        (folder / "b.gguf").write_bytes(self.payload)
        actual_transfer = weights.transfer
        snapshots = []

        def observe(path, size, digest, stop, progress, sources, **kwargs):
            def capture(phase, count):
                progress(phase, count)
                snapshots.append(job.snapshot())
            return actual_transfer(path, size, digest, stop, capture, sources, **kwargs)

        with patch.object(weights, "SHARDS", manifest), \
             patch.object(weights, "shard_url", return_value=self.url + "/good"), \
             patch.object(weights, "transfer", side_effect=observe):
            job = weights.Download(state)
            job.control(dict(mode="start", parent=str(self.home), source="huggingface"))
            job.worker.join(3)
            self.assertFalse(job.worker.is_alive())
            self.assertEqual(job.snapshot()["status"], "ready")
        self.assertEqual(snapshots[0]["done"], 21)  # includes the already present later shard
        self.assertEqual(snapshots[0]["verified"], 0)
        self.assertEqual(snapshots[0]["network_bytes_s"], 0)
        b = [snap for snap in snapshots if snap["file_name"] == "b.gguf"]
        self.assertTrue(b)
        self.assertTrue(all(snap["done"] == 32 and snap["verified"] == 16 for snap in b))
        self.assertEqual(b[-1]["hashed"], 32)  # digest has not been compared yet
        self.assertEqual(b[-1]["file_verified"], 0)
        self.assertEqual(job.snapshot()["verified"], 32)
        self.assertEqual(job.snapshot()["file_verified"], 16)

    def test_receipt_same_size_replacement_requires_new_validation(self):
        import os
        manifest = (("a.gguf", len(self.payload), self.digest),)
        state = self.home / "state"
        params = dict(mode="start", parent=str(self.home))
        folder = weights.target(params["parent"])
        folder.mkdir()
        file = folder / "a.gguf"
        file.write_bytes(self.payload)
        with patch.object(weights, "SHARDS", manifest):
            first = weights.Download(state)
            first.control(params)
            first.worker.join(3)
            self.assertEqual(first.snapshot()["status"], "ready")
            stamp = file.stat()
            replacement = folder / "replacement"
            data = b"X" * len(self.payload)
            replacement.write_bytes(data)
            os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            replacement.replace(file)
            second = weights.Download(state)
            self.assertEqual(second.snapshot()["status"], "paused")
            self.assertEqual(second.snapshot()["done"], len(self.payload))
            second.control(params)
            second.worker.join(3)
            self.assertEqual(second.snapshot()["status"], "error")
            self.assertIn("SHA-256", second.snapshot()["error"])
        self.assertEqual(file.read_bytes(), data)
        self.assertEqual(self.requests, [])  # existing user files were not replaced

    def test_verified_bytes_do_not_make_job_ready_when_receipt_write_fails(self):
        manifest = (("a.gguf", len(self.payload), self.digest),)
        state = self.home / "state"
        params = dict(mode="start", parent=str(self.home))
        folder = weights.target(params["parent"])
        folder.mkdir()
        (folder / "a.gguf").write_bytes(self.payload)
        with patch.object(weights, "SHARDS", manifest):
            job = weights.Download(state)
            save = job.save

            def fail_finished(folder, finished=False, **kwargs):
                if finished:
                    raise OSError("simulated disk error")
                return save(folder, finished, **kwargs)

            with patch.object(job, "save", side_effect=fail_finished):
                job.control(params)
                job.worker.join(3)
            snap = job.snapshot()
            self.assertEqual(snap["status"], "error")
            self.assertEqual(snap["verified"], len(self.payload))
            self.assertEqual(weights.Download(state).snapshot()["status"], "paused")
        self.assertEqual(self.requests, [])

    def test_http_retry_after_longer_than_bound_does_not_retry_early(self):
        from urllib.error import HTTPError
        failure = HTTPError(self.url + "/good", 429, "Slow down", {"Retry-After": "120"}, None)
        with patch.object(weights, "urlopen", side_effect=failure) as http:
            with self.assertRaises(HTTPError):
                self.transfer({"huggingface": "/good"})
            self.assertEqual(http.call_count, 1)
        self.assertFalse(self.path.exists())

    def test_unconfirmed_retained_bytes_are_not_ready(self):
        manifest = (("a.gguf", len(self.payload), self.digest),)
        state = self.home / "state"
        params = dict(mode="start", parent=str(self.home))
        folder = weights.target(params["parent"])
        folder.mkdir()
        (folder / "a.gguf").write_bytes(self.payload)
        real_inspect = weights.inspect
        count = 0

        def fail_final_inspect(*args):
            nonlocal count
            count += 1
            if count >= 3:
                raise PermissionError("simulated unavailable filesystem")
            return real_inspect(*args)

        with patch.object(weights, "SHARDS", manifest):
            job = weights.Download(state)
            with patch.object(weights, "inspect", side_effect=fail_final_inspect):
                job.control(params)
                job.worker.join(3)
                self.assertEqual(job.snapshot()["status"], "error")
                self.assertFalse(job.snapshot()["retained_known"])
                restored = weights.Download(state)
                self.assertEqual(restored.snapshot()["status"], "paused")
                self.assertFalse(restored.snapshot()["retained_known"])
        self.assertEqual(self.requests, [])

    def test_overlong_body_without_length_keeps_only_expected_bytes(self):
        response = BytesIO(self.payload + b"extra")
        response.status, response.headers = 200, {}
        with patch.object(weights, "urlopen", return_value=response):
            with self.assertRaisesRegex(weights.ResponseMismatch, "额外数据"):
                self.transfer({"huggingface": "/good"})
        self.assertFalse(self.path.exists())
        self.assertEqual(weights.partial(self.path).read_bytes(), self.payload)

    def test_non_sha_linked_etag_is_not_content_hash(self):
        response = BytesIO(self.payload)
        response.status, response.headers = 200, {"X-Linked-ETag": '"opaque-version-tag"'}
        with patch.object(weights, "urlopen", return_value=response):
            self.transfer({"modelscope": "/good"})
        self.assertEqual(self.path.read_bytes(), self.payload)

    def test_unavailable_probes_do_not_claim_fastest(self):
        from urllib.error import HTTPError
        denial = HTTPError(self.url, 503, "Unavailable", {}, None)
        with patch.object(weights, "urlopen", side_effect=denial):
            ranked = weights.rank_sources(len(self.payload), self.digest, self.stop,
                {"huggingface": self.url, "modelscope": self.url}, self.events.append)
        self.assertEqual(list(ranked), ["huggingface", "modelscope"])
        self.assertEqual([p["status"] for p in self.events[-1]["probes"]], ["unavailable", "unavailable"])
        self.assertIn("未取得", self.events[-1]["probe_reason"])

    def test_replaced_partial_between_retries_requires_local_recheck(self):
        import os
        part = weights.partial(self.path)

        def replace_between_attempts(event):
            if event["phase_kind"] == "retry":
                stamp = part.stat()
                other = self.home / "replacement-part"
                other.write_bytes(b"XXXXX")
                os.utime(other, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                other.replace(part)

        with self.assertRaisesRegex(ValueError, "本机文件已改变"):
            weights.transfer(self.path, len(self.payload), self.digest, self.stop, lambda *_: None,
                             {"huggingface": self.url + "/retry"}, event=replace_between_attempts, attempts=2)
        self.assertEqual(self.requests, [("/retry", None)])
        self.assertEqual(part.read_bytes(), b"XXXXX")
        self.assertFalse(self.path.exists())

    def test_earlier_verified_file_changed_before_bundle_receipt(self):
        import os
        manifest = tuple((name, len(self.payload), self.digest) for name in ("a.gguf", "b.gguf"))
        folder = weights.target(str(self.home))
        folder.mkdir()
        first = folder / "a.gguf"
        first.write_bytes(self.payload)
        (folder / "b.gguf").write_bytes(self.payload)
        actual_transfer = weights.transfer

        def changed_earlier(path, *args, **kwargs):
            verified = actual_transfer(path, *args, **kwargs)
            if path.name == "b.gguf":
                stamp = first.stat()
                replacement = folder / "replacement"
                replacement.write_bytes(b"X" * len(self.payload))
                os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                replacement.replace(first)
            return verified

        with patch.object(weights, "SHARDS", manifest),              patch.object(weights, "transfer", side_effect=changed_earlier):
            job = weights.Download(self.home / "state")
            job.control(dict(mode="start", parent=str(self.home)))
            job.worker.join(3)
            self.assertEqual(job.snapshot()["status"], "error")
            self.assertIn("重新校验", job.snapshot()["error"])
            self.assertEqual(weights.Download(self.home / "state").snapshot()["status"], "paused")
        self.assertEqual(first.read_bytes(), b"X" * len(self.payload))
        self.assertEqual(self.requests, [])

    def test_disk_hash_detects_same_size_partial_edit_during_download(self):
        part = weights.partial(self.path)
        part.write_bytes(self.payload[:5])

        def changed_partial(phase, count):
            if phase == "正在下载" and count == len(self.payload):
                # An unrelated local process altered the retained prefix while
                # the network writer appended the rest.
                with part.open("r+b") as writer:
                    writer.write(b"XXXXX")

        with self.assertRaisesRegex(ValueError, "SHA-256"):
            weights.transfer(self.path, len(self.payload), self.digest, self.stop,
                             changed_partial, {"huggingface": self.url + "/good"})
        self.assertFalse(self.path.exists())
        self.assertEqual((self.home / "model.gguf.bad").read_bytes(), b"XXXXX" + self.payload[5:])

    def test_pause_during_disk_verification_resumes_without_network(self):
        def pause(phase, count):
            if phase == "校验本地数据":
                self.stop.set()

        stamp = weights.transfer(self.path, len(self.payload), self.digest, self.stop,
                                 pause, {"huggingface": self.url + "/good"})
        self.assertIsNone(stamp)
        self.assertFalse(self.path.exists())
        self.assertEqual(weights.partial(self.path).read_bytes(), self.payload)
        self.stop.clear()
        stamp = weights.transfer(self.path, len(self.payload), self.digest, self.stop,
                                 lambda *_: None, {"huggingface": self.url + "/good"})
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(stamp[0], len(self.payload))
        self.assertEqual(self.requests, [("/good", None)])

    def test_link_publication_interruption_does_not_block_recovery(self):
        import os
        self.path.write_bytes(self.payload)
        try:
            os.link(self.path, weights.partial(self.path))
        except OSError as exc:
            self.skipTest(f"hard links unavailable: {exc}")
        manifest = ((self.path.name, len(self.payload), self.digest),)
        with patch.object(weights, "SHARDS", manifest):
            self.assertEqual(weights.inspect(self.home)["required"], 0)
        stamp = weights.transfer(self.path, len(self.payload), self.digest, self.stop,
                                 lambda *_: None, {"huggingface": self.url + "/good"})
        self.assertEqual(stamp[0], len(self.payload))
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(weights.partial(self.path).read_bytes(), self.payload)
        self.assertEqual(self.requests, [])

    def test_unresolvable_legacy_parent_does_not_break_restore(self):
        import json
        state = self.home / "state"
        state.mkdir()
        (state / "qwen4-download.json").write_text(json.dumps({
            "parent": str(self.home / "loop"), "revision": weights.REVISION,
        }), encoding="utf-8")
        with patch.object(Path, "resolve", side_effect=RuntimeError("simulated symlink loop")):
            with self.assertRaisesRegex(ValueError, "无法解析"):
                weights.target(str(self.home / "loop"))
            job = weights.Download(state)
            self.assertNotEqual(job.snapshot()["status"], "ready")

    def test_verify_complete_bundle_local_only_and_missing_clears_ready(self):
        manifest = (("a.gguf", len(self.payload), self.digest),)
        folder = weights.target(str(self.home))
        folder.mkdir()
        file = folder / "a.gguf"
        file.write_bytes(self.payload)
        with patch.object(weights, "SHARDS", manifest):
            job = weights.Download(self.home / "state")
            job.control(dict(mode="start", parent=str(self.home), source="auto"))
            job.worker.join(3)
            self.assertEqual(job.snapshot()["status"], "ready")
            job.control(dict(mode="verify"))
            job.worker.join(3)
            self.assertEqual(job.snapshot()["status"], "ready")
            self.assertEqual(job.snapshot()["source"], "auto")
            prior = job.worker
            file.unlink()
            result = job.control(dict(mode="verify"))
            self.assertEqual(result["status"], "error")
            self.assertIn("文件缺失", result["error"])
            self.assertEqual(result["folder"], str(folder))
            self.assertTrue(result["retained_known"])
            self.assertEqual(result["done"], 0)
            self.assertIs(job.worker, prior)  # no worker, probe or network was started
        self.assertEqual(self.requests, [])

    def test_verify_preflight_race_does_not_download(self):
        manifest = (("a.gguf", len(self.payload), self.digest),)
        folder = weights.target(str(self.home))
        folder.mkdir()
        file = folder / "a.gguf"
        file.write_bytes(self.payload)
        real_inspect = weights.inspect
        removed = False

        def stale_preflight(*args):
            nonlocal removed
            info = real_inspect(*args)
            if not removed:
                file.unlink()
                removed = True
            return info

        with patch.object(weights, "SHARDS", manifest):
            job = weights.Download(self.home / "state")
            with patch.object(weights, "inspect", side_effect=stale_preflight):
                job.control(dict(mode="verify", parent=str(self.home), source="auto"))
                job.worker.join(3)
            self.assertEqual(job.snapshot()["status"], "error")
            self.assertIn("文件缺失", job.snapshot()["error"])
        self.assertEqual(self.requests, [])

    def test_verify_each_file_rechecks_before_any_network(self):
        manifest = (("a.gguf", len(self.payload), self.digest),)
        folder = weights.target(str(self.home))
        folder.mkdir()
        file = folder / "a.gguf"
        file.write_bytes(self.payload)
        real_transfer = weights.transfer

        def remove_before_transfer(path, *args, **kwargs):
            path.unlink()
            self.assertTrue(kwargs["local_only"])
            return real_transfer(path, *args, **kwargs)

        with patch.object(weights, "SHARDS", manifest),              patch.object(weights, "transfer", side_effect=remove_before_transfer):
            job = weights.Download(self.home / "state")
            job.control(dict(mode="verify", parent=str(self.home), source="auto"))
            job.worker.join(3)
            self.assertEqual(job.snapshot()["status"], "error")
            self.assertIn("文件缺失", job.snapshot()["error"])
        self.assertEqual(self.requests, [])

    def test_transfer_local_only_never_fills_incomplete_or_absent_empty_file(self):
        part = weights.partial(self.path)
        part.write_bytes(self.payload[:5])
        with self.assertRaisesRegex(ValueError, "文件缺失"):
            self.transfer({"huggingface": "/good"}, local_only=True)
        self.assertEqual(part.read_bytes(), self.payload[:5])
        with self.assertRaisesRegex(ValueError, "文件缺失"):
            weights.transfer(self.home / "empty", 0, hashlib.sha256(b"").hexdigest(), self.stop,
                             lambda *_: None, {"huggingface": self.url + "/good"}, local_only=True)
        part.write_bytes(self.payload)
        self.transfer({"huggingface": "/good"}, local_only=True)
        self.assertEqual(self.path.read_bytes(), self.payload)
        self.assertEqual(self.requests, [])

    def test_windows_style_stamp_retry_and_final_receipt(self):
        from types import SimpleNamespace
        real_path_info = weights._path_file_info

        def birth_stamp(path):
            info = real_path_info(path)
            if info is None:
                return None
            return SimpleNamespace(st_mode=info.st_mode, st_size=info.st_size,
                st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns-1234567,
                st_dev=info.st_dev, st_ino=info.st_ino, st_nlink=info.st_nlink)

        manifest = (("model.gguf", len(self.payload), self.digest),)
        folder = weights.target(str(self.home))
        folder.mkdir()
        with patch.object(weights, "_WINDOWS_FILE_STAMPS", True),              patch.object(weights, "_path_file_info", side_effect=birth_stamp),              patch.object(weights, "SHARDS", manifest),              patch.object(weights, "shard_url", return_value=self.url + "/retry"):
            job = weights.Download(self.home / "state")
            job.control(dict(mode="start", parent=str(self.home)))
            job.worker.join(4)
            self.assertFalse(job.worker.is_alive())
            self.assertEqual(job.snapshot()["status"], "ready", job.snapshot().get("error"))
            self.assertEqual(self.requests, [("/retry", None), ("/retry", "bytes=5-")])
            final = folder / "model.gguf"
            with final.open("rb") as stream:
                expected = os.fstat(stream.fileno())
                self.assertEqual(weights.Download.stamps(folder)[0],
                                 list(weights._fingerprint(expected)[:5]))
            self.assertEqual(weights.Download(self.home / "state").snapshot()["status"], "ready")
            job.control(dict(mode="verify"))
            job.worker.join(4)
            self.assertEqual(job.snapshot()["status"], "ready")
            self.assertEqual(self.requests, [("/retry", None), ("/retry", "bytes=5-")])


class ProgressTest(unittest.TestCase):
    def test_phases_retained_bytes_and_rates_on_controlled_clock(self):
        from threading import Lock
        now = 100.0
        state = {}
        with patch.object(weights, "monotonic", side_effect=lambda: now):
            tracker = weights.Progress(state, Lock(), 100, 60, 2)
            tracker.begin(1, "a.gguf", 50, 10)
            tracker.event({"phase_kind": "download", "active_source": "huggingface"})
            tracker.progress("正在下载", 10)
            self.assertEqual((state["done"], state["hashed"], state["verified"]), (60, 0, 0))
            now += 0.05
            tracker.progress("正在下载", 12)  # throttled, must not be counted twice
            self.assertEqual(state["done"], 60)
            now += 0.95
            tracker.progress("正在下载", 20)
            self.assertEqual((state["done"], state["network_bytes_s"], state["eta_seconds"]), (70, 10, 3))
            tracker.event({"phase_kind": "retry", "retry_in_seconds": 1, "retry_reason": "网络中断"})
            tracker.progress("等待重试", 20)
            self.assertEqual((state["phase_kind"], state["retry_in_seconds"]), ("retry", 1))
            self.assertIsNone(state["eta_seconds"])
            self.assertEqual(state["network_bytes_s"], 0)
            tracker.event({"phase_kind": "download", "active_source": "modelscope", "retry_in_seconds": 0})
            now += 1
            tracker.progress("正在下载", 50)
            self.assertEqual((state["done"], state["hashed"], state["verified"]), (100, 0, 0))
            tracker.event({"phase_kind": "verify"})
            tracker.progress("校验本地数据", 0)
            now += 1
            tracker.progress("校验本地数据", 25)
            self.assertEqual((state["done"], state["hashed"], state["verified"]), (100, 25, 0))
            self.assertEqual((state["verify_bytes_s"], state["network_bytes_s"]), (25, 0))
            tracker.progress("校验本地数据", 50)
            self.assertEqual((state["done"], state["hashed"], state["verified"]), (100, 50, 0))
            tracker.finish()
            self.assertEqual((state["done"], state["verified"], state["file_verified"]), (100, 50, 50))
            tracker.begin(2, "b.gguf", 50, 50)
            tracker.event({"phase_kind": "verify"})
            tracker.progress("校验本地数据", 50)
            self.assertEqual((state["done"], state["hashed"], state["verified"]), (100, 100, 50))
            self.assertEqual(state["file_verified"], 0)
            tracker.finish()
            self.assertEqual((tracker.available, tracker.verified), (100, 100))
