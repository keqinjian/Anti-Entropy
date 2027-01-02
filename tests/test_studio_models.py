"""Model inventory fixtures have GGUF headers only. No engine or downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from tools import studio_models as models, studio_weights, studio_server
from test_gguf_qwen4 import manual_gguf, directory, tensor


GGUF = manual_gguf()
IDLE = dict(variants=[])


class LibraryTests(unittest.TestCase):
    def setUp(self):
        home = TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.root = Path(home.name).resolve()
        self.state = self.root / "state"
        self.folder = self.root / "权重"
        self.folder.mkdir()
        self.library = models.Library(self.state)

    def wait(self, download=IDLE):
        self.library.snapshot(download)
        if worker := self.library.worker:
            worker.join(3)
        view = self.library.snapshot(download)
        self.assertFalse(view["scanning"])
        self.assertNotIn("issue", view)
        return view

    def test_startup_input_does_not_register_the_parent(self):
        first = self.folder / "a.gguf"
        first.write_bytes(GGUF)
        (self.folder / "b.gguf").write_bytes(GGUF)
        self.library.open(str(first))
        view = self.wait()
        self.assertEqual(view["roots"], [])
        self.assertEqual([item["initial"] for item in view["items"]], [str(first)])

    def test_mixed_folder_and_missing_first(self):
        nested = self.folder / "nested"
        nested.mkdir()
        for name in ("q-00002-of-00002.gguf", "q.GGUF", "q-00001-of-00002.gguf.part",
                     "bad-00003-of-00002.gguf"):
            (nested / name).write_bytes(GGUF)
        (nested / "q-00002-of-00002.gguf").write_bytes(manual_gguf(1))
        (nested / "broken.gguf").write_bytes(b"GGUF")
        self.library.control(dict(mode="add", path=str(self.folder)))
        items = self.wait()["items"]
        self.assertEqual(len(items), 4)
        self.assertEqual([m["weights"] for m in items if m["ready"]], [str(nested / "q.GGUF")])
        first = nested / "q-00001-of-00002.gguf"
        part = next(m for m in items if m["weights"] == str(first))
        self.assertIn("缺少", part["issue"])
        first.write_bytes(manual_gguf(0))
        self.library.control(dict(mode="scan"))
        group = next(m for m in self.wait()["items"] if m["weights"] == str(first))
        self.assertTrue(group["ready"])
        self.assertEqual((group["parts"], group["total"], group["bytes"]), (2, 2, len(manual_gguf(0)) + len(manual_gguf(1))))

    def test_generic_rank_zero_is_not_selectable(self):
        malformed = self.folder / "malformed.gguf"
        data = directory({"general.architecture": "llama"}, [tensor("broken", 0, ())])
        malformed.write_bytes(data + bytes(32))
        self.library.control(dict(mode="add", path=str(self.folder)))
        item, = self.wait()["items"]
        self.assertFalse(item["ready"])
        self.assertIn("维数", item["issue"])

    def test_persist_relocate_remove_and_deduplicate(self):
        local = self.folder / "nested"
        local.mkdir()
        (local / "a.gguf").write_bytes(GGUF)
        for folder in (self.folder, local):
            self.library.control(dict(mode="add", path=str(folder)))
        self.assertEqual(len(self.wait()["items"]), 1)
        with self.assertRaises(ValueError):
            self.library.control(dict(mode="add", path=str(local)))
        self.library.control(dict(mode="remove", previous=str(self.folder)))
        self.wait()
        moved = local.rename(self.root / "moved")
        self.library = models.Library(self.state)
        self.library.open("")
        self.assertIn("重新定位", self.wait()["roots"][0]["issue"])
        self.library.control(dict(mode="relocate", previous=str(local), path=str(moved)))
        self.assertEqual(self.wait()["items"][0]["folder"], str(moved))
        self.library.control(dict(mode="remove", previous=str(moved)))
        self.assertEqual(self.wait()["items"], [])
        self.assertTrue((moved / "a.gguf").is_file())

    def test_only_download_receipt_files(self):
        for name, _, _ in studio_weights.SHARDS:
            (self.folder / name).write_bytes(GGUF)
        (self.folder / "other.gguf").write_bytes(GGUF)
        done = dict(variants=[dict(status="ready", variant="q6_k_xl", folder=str(self.folder))])
        with patch.object(models.doctor, "weights_check", return_value=dict(status="ok", variant="q6_k_xl")):
            item, = self.wait(done)["items"]
            self.assertTrue(item["downloaded"])
            self.assertEqual(item["variant"], "q6_k_xl")
            self.library.control(dict(mode="add", path=str(self.folder)))
            self.assertEqual(len(self.wait(done)["items"]), 2)

    def test_local_only(self):
        for path in ("relative", self.root.anchor, "//server/models", str(self.folder / "absent")):
            with self.assertRaises(ValueError):
                self.library.control(dict(mode="add", path=path))
        self.assertFalse(self.library.record.exists())

    def test_state_poll_while_walking(self):
        app = studio_server.Studio(self.root / "missing", self.state)
        self.library = app.models
        started, resume = Event(), Event()

        def blocked(*_):
            started.set()
            resume.wait(3)
            return dict(roots=[], items=[], scanning=False)

        with patch.object(models, "inventory", side_effect=blocked):
            app.submit(dict(action="models", mode="add", path=str(self.folder)))
            self.assertTrue(started.wait(2))
            app.worker.join(1)
            try:
                state = app.snapshot()
                self.assertEqual(state["task"]["status"], "done")
                self.assertTrue(state["models"]["scanning"])
                self.library.control(dict(mode="remove", previous=str(self.folder)))
            finally:
                resume.set()
            self.assertFalse(self.wait()["roots"])

    def test_superseded_scan_does_not_inspect_removed_models(self):
        old = self.folder
        for i in range(8):
            (old / f"old{i}.gguf").write_bytes(GGUF)
        new = self.root / "new"
        new.mkdir()
        first = new / "latest.gguf"
        first.write_bytes(GGUF)
        started, resume = Event(), Event()
        calls = []
        check = models.doctor.weights_check

        def record(path):
            calls.append(path)
            if path.parent == old and not started.is_set():
                started.set()
                if not resume.wait(10):
                    raise AssertionError("test did not release the blocked model check")
            return check(path)

        with patch.object(models.doctor, "weights_check", side_effect=record):
            self.library.control(dict(mode="add", path=str(old)))
            try:
                self.assertTrue(started.wait(5))
                # Two edits while the first GGUF metadata check is active.
                # The worker may finish this one check, but the other seven
                # old models are no longer part of the requested inventory.
                self.library.control(dict(mode="remove", previous=str(old)))
                self.library.control(dict(mode="add", path=str(new)))
                self.assertTrue(self.library.snapshot(IDLE)["scanning"])
            finally:
                resume.set()
            item, = self.wait()["items"]
        self.assertEqual(item["weights"], str(first))
        self.assertTrue(item["ready"])
        self.assertEqual([p.parent for p in calls], [old, new])

    def test_superseded_walk_does_not_keep_enumerating_removed_directory(self):
        old = self.folder
        for i in range(8):
            (old / f"old{i}.gguf").write_bytes(GGUF)
        new = self.root / "new"
        new.mkdir()
        first = new / "latest.gguf"
        first.write_bytes(GGUF)
        started, resume = Event(), Event()
        visited = []
        closed = Event()
        scandir = models.os.scandir

        class BlockingDirectory:
            def __init__(self):
                self.entries = scandir(old)

            def __enter__(self):
                self.entries.__enter__()
                return self.iterate()

            def __exit__(self, *args):
                try:
                    return self.entries.__exit__(*args)
                finally:
                    closed.set()

            def iterate(self):
                for entry in self.entries:
                    visited.append(entry.name)
                    if len(visited) == 1:
                        started.set()
                        if not resume.wait(10):
                            raise AssertionError("test did not release the blocked directory walk")
                    yield entry

        def blocking_scandir(path):
            return BlockingDirectory() if path == old else scandir(path)

        with patch.object(models.os, "scandir", side_effect=blocking_scandir):
            self.library.control(dict(mode="add", path=str(old)))
            try:
                self.assertTrue(started.wait(5))
                self.library.control(dict(mode="remove", previous=str(old)))
                self.library.control(dict(mode="add", path=str(new)))
                self.assertTrue(self.library.snapshot(IDLE)["scanning"])
            finally:
                resume.set()
            item, = self.wait()["items"]
        self.assertEqual(item["weights"], str(first))
        self.assertTrue(item["ready"])
        self.assertEqual(len(visited), 1)
        self.assertTrue(closed.is_set())

    def test_clearing_initial_input_during_final_check_clears_inventory(self):
        first = self.folder / "initial.gguf"
        first.write_bytes(GGUF)
        started, resume = Event(), Event()
        check = models.doctor.weights_check

        def blocked(path):
            started.set()
            if not resume.wait(10):
                raise AssertionError("test did not release the final model check")
            return check(path)

        with patch.object(models.doctor, "weights_check", side_effect=blocked):
            self.library.open(str(first))
            try:
                self.assertTrue(started.wait(5))
                self.library.open(None)
                self.assertTrue(self.library.snapshot(IDLE)["scanning"])
            finally:
                resume.set()
            self.assertEqual(self.wait()["items"], [])

    def test_new_revision_cannot_publish_old_already_computed_view(self):
        first = self.folder / "old.gguf"
        first.write_bytes(GGUF)
        ready, resume, second_started, second_resume = (Event() for _ in range(4))
        scan = models.inventory

        def gate(paths, *args):
            if paths:
                result = scan(paths, *args)
                ready.set()
                if not resume.wait(10):
                    raise AssertionError("test did not release old publication")
                return result
            second_started.set()
            if not second_resume.wait(10):
                raise AssertionError("test did not release new scan")
            return scan(paths, *args)

        with patch.object(models, "inventory", side_effect=gate):
            self.library.control(dict(mode="add", path=str(self.folder)))
            try:
                self.assertTrue(ready.wait(5))
                self.library.control(dict(mode="remove", previous=str(self.folder)))
                resume.set()
                self.assertTrue(second_started.wait(5))
                view = self.library.snapshot(IDLE)
                self.assertTrue(view["scanning"])
                self.assertEqual((view["roots"], view["items"]), ([], []))
            finally:
                resume.set()
                second_resume.set()
            self.assertEqual(self.wait()["items"], [])
        self.assertIsNone(self.library.worker)

    def test_failed_current_scan_publishes_error_and_next_scan_recovers(self):
        first = self.folder / "model.gguf"
        first.write_bytes(GGUF)
        with patch.object(models, "inventory", side_effect=RuntimeError("fixture")):
            self.library.control(dict(mode="add", path=str(self.folder)))
            if worker := self.library.worker:
                worker.join(3)
            view = self.library.snapshot(IDLE)
            self.assertFalse(view["scanning"])
            self.assertIn("扫描未完成", view["issue"])
            self.assertIsNone(self.library.worker)
        self.library.control(dict(mode="scan"))
        item, = self.wait()["items"]
        self.assertEqual(item["weights"], str(first))
        self.assertTrue(item["ready"])
