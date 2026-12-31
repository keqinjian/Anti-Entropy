"""Process-only recovery contract. No GPU, service or driver is interrupted."""
import json
import sys
import threading
import unittest

from tools.serve_guard import supervise


def worker(code, port=0):
    marker = json.dumps(dict(listening='127.0.0.1', port=port))
    return [sys.executable, '-c', f'import sys; print({marker!r},file=sys.stderr); sys.exit({code})']


class GuardTests(unittest.TestCase):
    def exercise(self, primary, standby):
        events = []
        builds = [('candidate', primary), ('fallback', standby)]
        code = supervise(builds, 8019, threading.Event(), lambda e, **data: events.append((e, data)))
        return code, [data['role'] for e, data in events if e == 'starting']

    def test_one_recovery(self):
        self.assertEqual(self.exercise(worker(17, 8019), worker(0, 8019)), (0, ['candidate', 'fallback']))
        self.assertEqual(self.exercise(worker(17, 8019), worker(17, 8019)), (1, ['candidate', 'fallback']))

    def test_unready_and_normal_exit(self):
        self.assertEqual(self.exercise(worker(2), worker(0)), (1, ['candidate']))
        self.assertEqual(self.exercise(worker(0, 8019), worker(0)), (0, ['candidate']))
