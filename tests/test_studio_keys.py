"""The inference key is available only through an authenticated, explicit copy."""
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import secrets
import tempfile
import threading
from types import SimpleNamespace
import unittest

from tools import studio_server as studio


class StudioKeys(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.app = studio.Studio(self.root / "missing", self.root)
        self.addCleanup(self.app.close)

    def test_http_lifecycle(self):
        server = studio.Server(self.app)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(.03,), daemon=True).start()
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
        self.addCleanup(conn.close)
        headers = {"Content-Type": "application/json"}

        def request(action=None, path=studio.API + "/api-key", status=200):
            body = json.dumps(dict(action=action)) if action else None
            conn.request("POST" if body else "GET", path, body, headers)
            response = conn.getresponse()
            raw = response.read()
            self.assertEqual(status, response.status)
            self.assertEqual(response.getheader("Cache-Control"), "no-store")
            if cookie := response.getheader("Set-Cookie"):
                headers["Cookie"] = cookie.split(";")[0]
            return json.loads(raw) if raw else None

        request("create", status=401)
        request(path="/open/" + server.ticket, status=303)
        request("create", status=403)
        headers["X-Studio-CSRF"] = self.app.csrf
        request(status=404)
        request("copy", status=400)
        self.assertEqual(request("create"), {"mode": "managed"})
        key = request("copy")["key"]
        self.assertRegex(key, r"^[0-9a-f]{64}$")
        state = request(path=studio.API + "/state")
        self.assertNotIn(key, json.dumps(state))
        self.assertEqual(state["capabilities"]["api_key"], "managed")
        file = self.app.inference_key.path
        if os.name == "nt":
            self.assertNotIn(key.encode(), file.read_bytes())
        else:
            self.assertFalse(file.stat().st_mode & 0o077)
        restored = studio.Studio(self.root / "missing", self.root)
        self.addCleanup(restored.close)
        self.assertEqual(restored.inference_key.load(), key)
        self.assertEqual(request("rotate"), {"mode": "managed"})
        self.assertNotEqual(key, request("copy")["key"])
        self.assertEqual(request("revoke"), {"mode": "temporary"})
        self.assertFalse(file.exists())

    def test_live_promotion_recovery_and_external(self):
        app = self.app
        def manage(action):
            return app.manage_key(dict(action=action))

        key = secrets.token_hex(32)
        app.service = SimpleNamespace(api_key=key)
        try:
            app.task = dict(status="running")
            with self.assertRaises(studio.Error):
                manage("create")
            app.task = None
            manage("create")
            self.assertEqual(manage("copy")["key"], key)
            for action in ("rotate", "revoke"):
                with self.assertRaises(studio.Error):
                    manage(action)
        finally:
            app.service = None
        external = studio.Studio(self.root / "missing", self.root, api_key="external-fixture")
        self.addCleanup(external.close)
        for action in ("create", "copy", "rotate", "revoke"):
            with self.assertRaises(studio.Error):
                external.manage_key(dict(action=action))
        self.assertEqual(manage("copy")["key"], key)
        app.inference_key.path.write_bytes(b"invalid")
        with self.assertRaises(studio.Error):
            manage("copy")
        self.assertEqual(app.snapshot()["capabilities"]["api_key"], "unavailable")
        manage("rotate")
        self.assertNotEqual(manage("copy")["key"], key)

    def test_revoked_key_cannot_be_promoted_by_another_live_studio(self):
        app = self.app
        app.manage_key(dict(action="create"))
        other = studio.Studio(self.root / "missing", self.root)
        self.addCleanup(other.close)
        active = SimpleNamespace(api_key=app.inference_key.load())
        other.manage_key(dict(action="revoke"))
        for action in ("copy", "create"):
            with self.assertRaises(studio.Error):
                app.inference_key.control(action, active)
        self.assertFalse(app.inference_key.path.exists())
