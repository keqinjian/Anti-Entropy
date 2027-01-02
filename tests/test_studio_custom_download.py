"""Public model downloads with synthetic files and an actual local HTTP stream."""
from copy import deepcopy
import hashlib
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

from tools import studio_catalog as catalog, studio_custom_download as custom, studio_weights as weights
from tools import studio_runtime, studio_server


REPO = "owner/model"
REV_HF, REV_MS = "a" * 40, "b" * 40
PAYLOAD = {"weights/模型.gguf": b"example weights", "config.json": b"{}", "empty": b""}


def manifest(differ=False, git_config=False):
    files = []
    for name, payload in PAYLOAD.items():
        digest = hashlib.sha256(payload).hexdigest()
        git = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
        files.append(dict(path=name, size=len(payload), sha256=digest, git_oid=None))
        if git_config and name == "config.json":
            files[-1].update(sha256=None, git_oid=git)
    ms = deepcopy(files)
    if differ:
        ms[0]["sha256"] = "c" * 64
    if git_config:
        ms[1].update(sha256=hashlib.sha256(PAYLOAD["config.json"]).hexdigest(), git_oid=None)
    return dict(repo=REPO, sources={
        "huggingface": dict(revision=REV_HF, files=files),
        "modelscope": dict(revision=REV_MS, files=ms)})


class PayloadHandler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        name = unquote(urlsplit(self.path).path).lstrip("/")
        source, name = name.split("/", 1)
        data = PAYLOAD[name]
        start, end = 0, len(data)-1
        header = self.headers.get("Range")
        if header:
            first, last = header.split("=")[1].split("-")
            start = int(first)
            end = min(int(last), end) if last else end
        self.server.calls.append((source, name, start))
        if source in self.server.fail_sources or (source, name) in self.server.fail_files:
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(206 if header else 200)
        if header:
            last = 0 if (source, name) in self.server.bad_ranges else end
            self.send_header("Content-Range", f"bytes {start}-{last}/{len(data)}")
        self.send_header("Content-Length", str(end-start+1))
        self.end_headers()
        try:
            self.wfile.write(data[start:end+1])
        except (BrokenPipeError, ConnectionResetError):
            # The client can close a rejected sample early.
            pass


class CustomDownloadTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.parent = self.root / "模型 目录"
        self.job = custom.CustomDownload(self.root / "state")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), PayloadHandler)
        self.server.calls = []
        self.server.fail_sources = set()
        self.server.fail_files = set()
        self.server.bad_ranges = set()
        Thread(target=self.server.serve_forever, args=(.02,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        # Production accepts only official HTTPS origins. Only the fixture
        # substitutes a local HTTP transport; redirects are tested separately.
        opener = patch.object(weights, "urlopen", urlopen)
        opener.start()
        self.addCleanup(opener.stop)

    def select(self, source="auto", paths=None, data=None):
        with patch.object(catalog, "lookup", return_value=data if data is not None else manifest()):
            lookup = self.job.control(dict(mode="lookup", repo=REPO))
        return dict(lookup_id=lookup["lookup_id"], paths=list(PAYLOAD) if paths is None else paths,
                    source=source, parent=str(self.parent))

    def url(self, source, repo, rev, path):
        from urllib.parse import quote
        self.assertEqual(repo, REPO)
        self.assertEqual(rev, REV_HF if source == "huggingface" else REV_MS)
        return f"http://127.0.0.1:{self.server.server_port}/{source}/{quote(path)}"

    def join(self):
        self.job.worker.join(6)
        self.assertFalse(self.job.worker.is_alive())
        return self.job.snapshot()

    def test_auto_exact_manifest_end_to_end_and_restart(self):
        selection = self.select()
        preview = self.job.control(dict(selection, mode="inspect"))
        self.assertEqual(preview["comparison"]["status"], "equal")
        self.assertEqual(preview["required"], sum(map(len, PAYLOAD.values())))
        self.assertFalse(self.parent.exists())
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        self.assertEqual(state["done"], state["verified"])
        self.assertEqual(state["required"], 0)
        for name, payload in PAYLOAD.items():
            self.assertEqual((Path(state["folder"]) / name).read_bytes(), payload)
        self.assertEqual(self.server.calls, [("huggingface", name, 0) for name in list(PAYLOAD)[:2]])
        self.assertNotIn("urls", self.job.record.read_text(encoding="utf-8"))
        self.assertEqual(custom.CustomDownload(self.job.root).snapshot()["status"], "ready")
        # Deleting a zero-length file should not leave a stale ready badge.
        (Path(state["folder"]) / "empty").unlink()
        restored = custom.CustomDownload(self.job.root)
        self.assertEqual(restored.snapshot()["status"], "paused")
        self.assertIsNotNone(restored.plan)

    def test_unknown_or_different_requires_explicit_source(self):
        for data, reason in ((manifest(differ=True), "different"), (manifest(git_config=True), "unknown")):
            with self.subTest(reason=reason):
                selection = self.select(data=data)
                info = self.job.control(dict(selection, mode="inspect"))
                self.assertEqual(info["comparison"]["status"], reason)
                with self.assertRaisesRegex(ValueError, "手动"):
                    self.job.control(dict(selection, mode="start"))
                self.assertFalse(self.parent.exists())
        selection = self.select("huggingface", data=manifest(git_config=True))
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        self.assertEqual([x[0] for x in self.server.calls], ["huggingface", "huggingface"])
        self.assertEqual(state["files"][1]["algorithm"], "git-sha1")
        self.assertNotIn("auto", state["folder"])

    def test_pause_and_resume_frozen_receipt_without_lookup(self):
        selection = self.select(paths=["weights/模型.gguf"])
        entered = Event()

        def pause_transfer(path, size, digest, stop, progress, sources, **kwargs):
            part = kwargs["partial_path"]
            part.write_bytes(PAYLOAD["weights/模型.gguf"][:4])
            progress("下载并校验", 4)
            entered.set()
            self.assertTrue(stop.wait(4))

        with patch.object(weights, "transfer", side_effect=pause_transfer), patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            self.assertTrue(entered.wait(3))
            with self.assertRaisesRegex(ValueError, "任务已改变"):
                self.job.control(dict(mode="pause", job_id="old-task"))
            self.assertFalse(self.job.stop.is_set())
            self.assertEqual(self.job.control(dict(mode="pause", job_id=self.job.snapshot()["job_id"]))["status"], "pausing")
            state = self.join()
        self.assertEqual((state["status"], state["done"]), ("paused", 4))
        self.assertFalse((Path(state["folder"]) / selection["paths"][0]).exists())
        self.job = custom.CustomDownload(self.job.root)
        restored = self.job.snapshot()
        self.assertEqual((restored["status"], restored["done"]), ("paused", 4))
        with patch.object(catalog, "lookup", side_effect=AssertionError("must not resolve mutable branch")), \
                patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(mode="resume", job_id=restored["job_id"]))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        self.assertNotEqual(state["job_id"], restored["job_id"])
        with self.assertRaisesRegex(ValueError, "任务已改变"):
            self.job.control(dict(mode="resume", job_id=restored["job_id"]))
        self.assertEqual(self.server.calls, [("huggingface", selection["paths"][0], 4)])
        self.assertEqual((Path(restored["folder"]) / selection["paths"][0]).read_bytes(), PAYLOAD[selection["paths"][0]])

    def test_receipt_ignores_client_urls_and_invalid_selection(self):
        selection = self.select(paths=["weights/模型.gguf"])
        with self.assertRaises(ValueError):
            self.job.control(dict(selection, paths=["missing.gguf"], mode="start"))
        with self.assertRaises(ValueError):
            self.job.control(dict(selection, paths=["weights/模型.gguf"]*2, mode="start"))
        with self.assertRaises(ValueError):
            self.job.control(dict(selection, lookup_id="stale", mode="start"))
        self.assertFalse(self.parent.exists())
        # API accepts only actual lookup IDs and file names, not caller-supplied manifests.
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start", urls={"huggingface": "ignored"}, files=[]))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        self.assertEqual(self.server.calls, [("huggingface", selection["paths"][0], 0)])

    def test_revisions_isolate_partial_and_same_revision_reuses_files(self):
        selection = self.select("huggingface", paths=["config.json"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            first = self.join()
        selection = self.select("huggingface", paths=["config.json", "empty"])
        second = self.job.control(dict(selection, mode="inspect"))
        self.assertEqual(second["folder"], first["folder"])
        self.assertEqual(second["done"], 2)
        data = manifest()
        data["sources"]["huggingface"]["revision"] = "d" * 40
        selection = self.select("huggingface", paths=["config.json"], data=data)
        third = self.job.control(dict(selection, mode="inspect"))
        self.assertNotEqual(third["folder"], first["folder"])
        self.assertEqual(third["done"], 0)

    def test_auto_failover_keeps_explicit_manual_source_separate(self):
        self.server.fail_sources = {"huggingface"}
        selection = self.select(paths=["config.json"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        self.assertEqual(state["active_source"], "modelscope")
        self.assertEqual((Path(state["folder"]) / "config.json").read_bytes(), b"{}")
        self.assertEqual(self.server.calls[-1], ("modelscope", "config.json", 0))
        self.server.calls.clear()
        selection = self.select(source="huggingface", paths=["config.json"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            state = self.join()
        self.assertEqual(state["status"], "error", state)
        self.assertTrue(self.server.calls)
        self.assertTrue(all(source == "huggingface" for source, _, _ in self.server.calls))
        self.assertFalse((Path(state["folder"]) / "config.json").exists())

    def test_bad_probe_excludes_only_that_file(self):
        large = "large.gguf"
        with patch.dict(PAYLOAD, {large: b"x" * (1 << 20)}):
            self.server.bad_ranges.add(("huggingface", large))
            self.server.fail_files.add(("modelscope", "config.json"))
            selection = self.select(paths=[large, "config.json"])
            with patch.object(catalog, "file_url", side_effect=self.url):
                self.job.control(dict(selection, mode="start"))
                state = self.join()
            self.assertEqual(state["status"], "ready", state)
            self.assertEqual((Path(state["folder"]) / large).read_bytes(), PAYLOAD[large])
            self.assertEqual(self.server.calls[-1], ("huggingface", "config.json", 0))
            self.assertEqual(sum(source == "huggingface" and name == large
                                 for source, name, _ in self.server.calls), 1)

    def test_custom_receipt_uses_transport_canonical_stamp(self):
        from types import SimpleNamespace
        selection = self.select(paths=["config.json"])
        _, plan = self.job.selection(selection)
        folder = custom.destination(str(self.parent), plan)
        final, _ = custom.file_paths(folder, plan["files"][0])
        # The Windows handle ctime can differ from path lstat's ctime.
        info = SimpleNamespace(st_size=2, st_mtime_ns=11, st_ctime_ns=22, st_dev=33, st_ino=44)
        with patch.object(weights, "file_stamp", return_value=info) as canonical:
            self.assertEqual(custom.stamps(folder, plan), {"config.json": [2, 11, 22, 33, 44]})
        canonical.assert_called_once_with(final)

    def test_post_save_file_identity_is_rechecked(self):
        selection = self.select(paths=["config.json"])
        original = self.job.save

        def mutate(parent, plan, folder, finished=False, expected_stamps=None):
            result = original(parent, plan, folder, finished, expected_stamps)
            if finished:
                target = folder / "config.json"
                stamp = target.stat()
                changed = target.with_name("new-config")
                changed.write_bytes(b"[]")
                os.utime(changed, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
                changed.replace(target)
            return result

        with patch.object(catalog, "file_url", side_effect=self.url), patch.object(self.job, "save", side_effect=mutate):
            self.job.control(dict(selection, mode="start"))
            state = self.join()
        self.assertEqual(state["status"], "error", state)
        self.assertEqual(state["verified"], 0)
        self.assertEqual((Path(state["folder"]) / "config.json").read_bytes(), b"[]")
        self.assertNotEqual(custom.CustomDownload(self.job.root).snapshot()["status"], "ready")

    def test_earlier_file_changed_during_later_transfer_is_not_marked_ready(self):
        selection = self.select(paths=["config.json", "weights/模型.gguf"])
        original = weights.transfer
        old = None

        def mutate_after_later_transfer(path, *args, **kwargs):
            nonlocal old
            result = original(path, *args, **kwargs)
            if path.name == "config.json":
                old = path
            else:
                before = old.stat()
                replacement = old.with_name("replacement")
                replacement.write_bytes(b"[]")
                os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
                replacement.replace(old)
            return result

        with patch.object(catalog, "file_url", side_effect=self.url), \
                patch.object(weights, "transfer", side_effect=mutate_after_later_transfer):
            self.job.control(dict(selection, mode="start"))
            state = self.join()
        self.assertEqual(state["status"], "error", state)
        self.assertEqual(state["verified"], 0)
        self.assertEqual(old.read_bytes(), b"[]")
        self.assertNotEqual(custom.CustomDownload(self.job.root).snapshot()["status"], "ready")

    def test_uninspectable_retained_bytes_not_claimed_after_restore(self):
        selection = self.select(paths=["config.json"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            state = self.join()
        (Path(state["folder"]) / "config.json").write_bytes(b"changed size")
        reopened = custom.CustomDownload(self.job.root).snapshot()
        self.assertEqual(reopened["status"], "error")
        self.assertFalse(reopened["retained_known"])
        self.assertEqual(reopened["verified"], 0)

    def test_interrupted_publication_with_final_and_partial_links(self):
        selection = self.select(paths=["config.json"])
        _, plan = self.job.selection(selection)
        folder = custom.destination(str(self.parent), plan)
        final, partial = custom.file_paths(folder, plan["files"][0])
        final.parent.mkdir(parents=True)
        partial.parent.mkdir(parents=True)
        partial.write_bytes(b"{}")
        try:
            os.link(partial, final)
        except OSError:
            self.skipTest("hard links unavailable")
        self.assertEqual(self.job.control(dict(selection, mode="inspect"))["required"], 0)
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        self.assertEqual(final.read_bytes(), b"{}")
        self.assertEqual(self.server.calls, [])
        self.assertEqual(custom.CustomDownload(self.job.root).snapshot()["status"], "ready")

    def test_saved_parent_resolution_failure_does_not_block_startup(self):
        selection = self.select(paths=["config.json"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        # Emulate a saved directory becoming unavailable, without changing files.
        record = json.loads(self.job.record.read_text(encoding="utf-8"))
        missing = self.root / "unavailable"
        try:
            missing.symlink_to(missing, target_is_directory=True)
        except OSError:
            self.skipTest("directory symbolic links unavailable")
        record["parent"] = str(missing)
        self.job.record.write_text(json.dumps(record), encoding="utf-8")
        restored = custom.CustomDownload(self.job.root)
        self.assertEqual(restored.snapshot()["status"], "error")
        self.assertFalse(restored.snapshot()["retained_known"])
        self.assertEqual(restored.snapshot()["repo"], REPO)
        with self.assertRaises(ValueError):
            restored.control(dict(mode="resume", job_id=restored.snapshot()["job_id"]))
        self.assertEqual(restored.snapshot()["status"], "error")

    def test_missing_empty_file_requires_creation(self):
        selection = self.select(paths=["empty"])
        info = self.job.control(dict(selection, mode="inspect"))
        self.assertEqual(info["required"], 0)
        self.assertTrue(info["missing_empty"])

    def test_verify_selection_missing_empty_rejects_without_replacing_existing_job(self):
        config = self.select(paths=["config.json"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(config, mode="start"))
            ready = self.join()
            self.assertEqual(ready["status"], "ready")
            saved = self.job.record.read_bytes()
            worker = self.job.worker
            empty = self.select(paths=["empty"])
            preview = self.job.control(dict(empty, mode="inspect"))
            self.assertEqual(preview["required"], 0)
            self.assertTrue(preview["missing_empty"])
            self.server.calls.clear()
            try:
                with self.assertRaisesRegex(ValueError, "改变"):
                    self.job.control(dict(empty, mode="verify_selection"))
            finally:
                self.join()
        self.assertIs(self.job.worker, worker)
        self.assertEqual(self.job.snapshot()["job_id"], ready["job_id"])
        self.assertEqual(self.job.snapshot()["status"], "ready")
        self.assertEqual(self.job.record.read_bytes(), saved)
        self.assertEqual(self.server.calls, [])

    def test_verify_existing_empty_partial_needs_no_creation_or_network(self):
        selection = self.select(paths=["empty"])
        _, plan = self.job.selection(selection)
        folder = custom.destination(str(self.parent), plan)
        final, part = custom.file_paths(folder, plan["files"][0])
        part.parent.mkdir(parents=True)
        part.write_bytes(b"")
        preview = self.job.control(dict(selection, mode="inspect"))
        self.assertEqual(preview["required"], 0)
        self.assertFalse(preview["missing_empty"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="verify_selection"))
            ready = self.join()
        self.assertEqual(ready["status"], "ready", ready)
        self.assertEqual(final.read_bytes(), b"")
        self.assertFalse(part.exists())
        self.assertEqual(self.server.calls, [])
        self.assertEqual(custom.CustomDownload(self.job.root).snapshot()["status"], "ready")
        # A complete retained file is not a published final file. Moving
        # it back to partial invalidates the saved ready confirmation.
        final.rename(part)
        restored = custom.CustomDownload(self.job.root).snapshot()
        self.assertEqual(restored["status"], "paused")
        self.assertFalse(restored["missing_empty"])

    def test_empty_partial_still_requires_matching_digest(self):
        data = manifest()
        for source in custom.SOURCES:
            for entry in data["sources"][source]["files"]:
                if entry["path"] == "empty":
                    entry["sha256"] = "c" * 64
        selection = self.select(paths=["empty"], data=data)
        _, plan = self.job.selection(selection)
        folder = custom.destination(str(self.parent), plan)
        final, part = custom.file_paths(folder, plan["files"][0])
        part.parent.mkdir(parents=True)
        part.write_bytes(b"")
        self.assertFalse(self.job.control(dict(selection, mode="inspect"))["missing_empty"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="verify_selection"))
            state = self.join()
        self.assertEqual(state["status"], "error", state)
        self.assertIn("SHA-256", state["error"])
        self.assertFalse(final.exists())
        self.assertEqual(part.with_suffix(".bad").read_bytes(), b"")
        self.assertEqual(self.server.calls, [])

    def test_reverify_missing_empty_refuses_immediately_without_replacing_receipt(self):
        selection = self.select(paths=["empty"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            ready = self.join()
            self.assertEqual(ready["status"], "ready")
            saved = self.job.record.read_bytes()
            (Path(ready["folder"]) / "empty").unlink()
            try:
                refused = self.job.control(dict(mode="verify", job_id=ready["job_id"]))
                self.assertEqual(refused["status"], "error")
                self.assertIn("缺失", refused["error"])
                self.assertTrue(refused["missing_empty"])
                self.assertEqual(refused["job_id"], ready["job_id"])
            finally:
                self.join()
        self.assertEqual(self.job.record.read_bytes(), saved)
        self.assertEqual(self.server.calls, [])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(mode="resume", job_id=ready["job_id"]))
            restored = self.join()
        self.assertEqual(restored["status"], "ready", restored)
        self.assertEqual((Path(restored["folder"]) / "empty").read_bytes(), b"")
        self.assertEqual(self.server.calls, [])

    def test_verify_empty_rechecks_under_lease_before_changing_receipt(self):
        config = self.select(paths=["config.json"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(config, mode="start"))
            ready = self.join()
            self.assertEqual(ready["status"], "ready")
            saved = self.job.record.read_bytes()
            empty = self.select(paths=["empty"])
            _, plan = self.job.selection(empty)
            folder = custom.destination(str(self.parent), plan)
            final, _ = custom.file_paths(folder, plan["files"][0])
            final.write_bytes(b"")
            inspect = custom.inspect
            calls = []

            def remove_after_preflight(parent, plan):
                result = inspect(parent, plan)
                calls.append(result[0]["missing_empty"])
                if len(calls) == 1:
                    final.unlink()
                return result

            self.server.calls.clear()
            with patch.object(custom, "inspect", side_effect=remove_after_preflight):
                self.job.control(dict(empty, mode="verify_selection"))
                refused = self.join()
        self.assertEqual(refused["status"], "error")
        self.assertTrue(refused["missing_empty"])
        self.assertEqual(calls[:2], [False, True])
        self.assertEqual(self.job.record.read_bytes(), saved)
        self.assertEqual(custom.CustomDownload(self.job.root).snapshot()["status"], "ready")
        self.assertFalse(final.exists())
        self.assertEqual(self.server.calls, [])

    def test_verify_selection_is_local_only_and_preserves_previous_job(self):
        selection = self.select(paths=["config.json"])
        _, plan = self.job.selection(selection)
        folder = custom.destination(str(self.parent), plan)
        final, _ = custom.file_paths(folder, plan["files"][0])
        final.parent.mkdir(parents=True)
        final.write_bytes(b"{}")
        self.assertEqual(self.job.control(dict(selection, mode="inspect"))["required"], 0)
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="verify_selection"))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        self.assertEqual(self.server.calls, [])
        # A new selection was complete at inspection but changed before the click.
        other = self.select(paths=["config.json"])
        other["parent"] = str(self.root / "other")
        _, other_plan = self.job.selection(other)
        other_folder = custom.destination(other["parent"], other_plan)
        other_file, _ = custom.file_paths(other_folder, other_plan["files"][0])
        other_file.parent.mkdir(parents=True)
        other_file.write_bytes(b"{}")
        self.assertEqual(self.job.control(dict(other, mode="inspect"))["required"], 0)
        other_file.unlink()
        with self.assertRaisesRegex(ValueError, "改变"):
            self.job.control(dict(other, mode="verify_selection"))
        self.assertEqual(self.job.snapshot()["job_id"], state["job_id"])
        self.assertEqual(self.job.snapshot()["status"], "ready")
        self.assertEqual(self.server.calls, [])

    def test_reverify_never_implicitly_downloads_missing_files(self):
        selection = self.select(paths=["config.json"])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(selection, mode="start"))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        self.server.calls.clear()
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(mode="verify", job_id=state["job_id"]))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        self.assertEqual(self.server.calls, [])
        path = Path(state["folder"]) / "config.json"
        path.unlink()
        refused = self.job.control(dict(mode="verify", job_id=state["job_id"]))
        self.assertEqual(refused["status"], "error")
        self.assertIn("缺失", refused["error"])
        self.assertEqual(self.server.calls, [])
        with patch.object(catalog, "file_url", side_effect=self.url):
            self.job.control(dict(mode="resume", job_id=self.job.snapshot()["job_id"]))
            state = self.join()
        self.assertEqual(state["status"], "ready", state)
        self.assertEqual(self.server.calls, [("huggingface", "config.json", 0)])

    def test_studio_http_download_entry_and_status(self):
        app = studio_server.Studio(self.root / "missing", self.root / "studio")
        server = studio_server.Server(app)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        Thread(target=server.serve_forever, args=(.02,), daemon=True).start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        self.addCleanup(conn.close)
        headers = {}
        api = studio_server.API

        def request(path, body=None):
            conn.request("GET" if body is None else "POST", path,
                         None if body is None else json.dumps(body).encode(), headers)
            response = conn.getresponse()
            raw = response.read()
            if cookie := response.getheader("Set-Cookie"):
                headers["Cookie"] = cookie.split(";")[0]
            return response.status, json.loads(raw) if raw else {}

        self.assertEqual(request(api + "/state")[0], 401)
        self.assertEqual(request("/open/" + server.ticket)[0], 303)
        code, state = request(api + "/state")
        self.assertEqual(code, 200)
        self.assertEqual(state["download"]["custom"]["status"], "idle")
        self.assertEqual(request(api + "/download", dict(kind="custom", mode="lookup", repo=REPO))[0], 403)
        headers.update({"Content-Type": "application/json", "X-Studio-CSRF": state["csrf"], "Origin": server.origin})
        with patch.object(catalog, "search", return_value=[dict(repo=REPO, sources=list(custom.SOURCES))]):
            code, result = request(api + "/download", dict(kind="custom", mode="search", query="model"))
        self.assertEqual((code, result["results"][0]["repo"]), (200, REPO))
        with patch.object(catalog, "lookup", return_value=manifest()):
            code, result = request(api + "/download", dict(kind="custom", mode="lookup", repo=REPO))
        self.assertEqual(code, 200)
        args = dict(kind="custom", lookup_id=result["lookup_id"], paths=["config.json"],
                    parent=str(self.parent), source="auto")
        code, info = request(api + "/download", dict(args, mode="inspect"))
        self.assertEqual((code, info["required"], info["comparison"]["status"]), (200, 2, "equal"))
        with patch.object(catalog, "file_url", side_effect=self.url):
            code, result = request(api + "/download", dict(args, mode="start"))
            self.assertEqual(code, 200)
            app.custom_download.worker.join(6)
        code, state = request(api + "/state")
        self.assertEqual(code, 200)
        self.assertEqual(state["download"]["custom"]["status"], "ready")
        self.assertEqual(state["download"]["status"], "idle")
        self.assertFalse(any(item.get("downloaded") for item in state["models"]["items"]))
        self.assertEqual((Path(state["download"]["custom"]["folder"]) / "config.json").read_bytes(), b"{}")

    def test_generic_and_fixed_studio_jobs_share_start_gate(self):
        with patch.object(studio_runtime, "inventory", return_value=("fixture", [], dict(physical_cores=4, available_bytes=8<<30))):
            app = studio_server.Studio(self.root / "ae", self.root / "app")
        app.download.worker = Mock()
        app.download.worker.is_alive.return_value = True
        with self.assertRaisesRegex(studio_runtime.Error, "另一项"):
            app.manage_download(dict(kind="custom", mode="start"))
        app.download.worker = None
        app.custom_download.worker = Mock()
        app.custom_download.worker.is_alive.return_value = True
        with self.assertRaisesRegex(studio_runtime.Error, "另一项"):
            app.manage_download(dict(mode="start"))
        with self.assertRaisesRegex(studio_runtime.Error, "暂停下载"):
            app.submit(dict(action="shutdown"))
        # Metadata operations remain responsive while a transfer is active.
        with patch.object(catalog, "lookup", return_value=manifest()):
            self.assertIn("lookup_id", app.manage_download(dict(kind="custom", mode="lookup", repo=REPO)))
        self.assertEqual(app.download.snapshot()["status"], "idle")
        self.assertEqual(app.custom_download.snapshot()["status"], "idle")


if __name__ == "__main__":
    unittest.main()
