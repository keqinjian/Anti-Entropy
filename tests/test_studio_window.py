from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.studio_server import Server, main


class StartupTest(unittest.TestCase):
    def test_port_conflict_or_invalid_port_fails_before_engine_discovery(self):
        with Server(None) as first, patch("tools.studio_server.Studio") as discover:
            for port in (first.server_port, -1, 65536):
                with self.subTest(port=port), redirect_stderr(io.StringIO()) as error, \
                        patch("sys.argv", ["studio_server.py", "--port", str(port)]):
                    with self.assertRaises(SystemExit) as failure:
                        main()
                    self.assertEqual(failure.exception.code, 2)
                    self.assertIn("端口", error.getvalue())
            discover.assert_not_called()

    def test_slow_browser_does_not_get_two_copies_of_one_ticket(self):
        with Server(None) as server, patch("tools.studio_server.webbrowser.open", return_value=True) as show:
            url = server.entry()
            server.open_browser()
            server.open_browser()
            show.assert_called_once_with(url)
            server.ticket = None
            server.open_browser()
            self.assertEqual(show.call_count, 2)
            self.assertNotEqual(url, show.call_args.args[0])

    def test_missing_browser_prints_a_usable_url_and_allows_retry(self):
        with Server(None) as server, redirect_stdout(io.StringIO()) as output, \
                patch("tools.studio_server.webbrowser.open", side_effect=[OSError(), False, True]) as show:
            for _ in range(3):
                server.open_browser()
            self.assertEqual(show.call_count, 3)
            self.assertEqual(output.getvalue().count(server.entry()), 2)


@unittest.skipUnless(os.name == "nt", "Windows shortcut")
class WindowTest(unittest.TestCase):
    def test_notifier_cannot_consume_or_keep_an_old_window_alive(self):
        from tools.studio_window import StudioWindow
        with tempfile.TemporaryDirectory() as folder, ExitStack() as owner:
            root = Path(folder)
            first = owner.enter_context(StudioWindow(root / "ae.exe", root))
            with StudioWindow(root / "AE.EXE", root) as again:
                self.assertFalse(again.owner)
                self.assertFalse(again.requested())
                self.assertTrue(first.requested())
                owner.close()
                with StudioWindow(root / "ae.exe", root) as fresh:
                    self.assertTrue(fresh.owner)

    def test_double_click_during_discovery_only_opens_the_first_tab(self):
        from tools.studio_window import StudioWindow
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ae = root / 'ae.exe'
            argv = ['studio_server.py', '--ae', str(ae), '--state', str(root), '--open']

            def discover(*args, desktop):
                self.assertFalse(desktop)
                with StudioWindow(ae, root) as again:
                    self.assertFalse(again.owner)
                return app.return_value

            def poll(server):
                self.assertFalse(server.window.requested())
                server.service_actions()

            with patch("sys.argv", argv), patch("tools.studio_server.Studio", side_effect=discover) as app, \
                    patch.object(Server, "serve_forever", poll), patch("tools.studio_server.webbrowser.open") as show, \
                    redirect_stdout(io.StringIO()):
                main()
                show.assert_called_once()
                app.return_value.close.assert_called_once()

    def test_second_click_reopens_only_the_same_instance(self):
        from tools.studio_window import StudioWindow
        with tempfile.TemporaryDirectory() as folder, Server(None) as server:
            root = Path(folder)
            ae = root / 'ae.exe'
            with StudioWindow(ae, root) as first, StudioWindow(ae, root/'alternate') as other:
                self.assertTrue(first.owner and other.owner)
                server.window = first
                used = server.entry()
                server.ticket = None
                with StudioWindow(ae, root) as again:
                    self.assertFalse(again.owner)
                self.assertFalse(other.requested())
                with patch('tools.studio_server.webbrowser.open') as show:
                    server.service_actions()
                    server.service_actions()
                    show.assert_called_once_with(server.entry())
                    self.assertNotEqual(used, server.entry())
            with StudioWindow(ae, root) as fresh:
                self.assertTrue(fresh.owner)
