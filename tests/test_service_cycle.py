"""Exercise http.client framing without a listener, model or GPU."""
from io import BytesIO
import json
import unittest
from unittest.mock import Mock, patch

from tools.local_service import LocalService


def response(data, status=200, connection='keep-alive'):
    head = (f'HTTP/1.1 {status} Reply\r\nConnection: {connection}\r\n'
            f'Content-Length: {len(data)}\r\n\r\n')
    return BytesIO(head.encode() + data)


class ServiceCycle(unittest.TestCase):
    def setUp(self):
        with patch.object(LocalService, 'call', return_value={'data': [{'id': 'model'}]}):
            self.api = LocalService(0, 'fixture', 0, {})

    def test_interrupted_reply_reconnects_without_replaying_post(self):
        for status in (200, 503):
            broken, fresh = Mock(), Mock()
            broken.makefile.return_value = response(b'x' * 500, status)
            fresh.makefile.side_effect = [response(b'{}'), response(b'{}')]
            with (self.subTest(status=status),
                  patch('socket.create_connection', side_effect=[broken, fresh]) as connect,
                  self.api.serial(keep_alive=True) as client):
                with self.assertRaises(RuntimeError):
                    with client.response('responses', {'input': 'hello', 'stream': True}) as stream:
                        stream.read(1)
                        raise RuntimeError('reader interrupted')
                self.assertEqual(client.call('stats'), {})
                self.assertFalse(client.last_http['reused'])
                self.assertEqual(client.call('stats'), {})
                self.assertTrue(client.last_http['reused'])
                self.assertEqual(connect.call_count, 2)
                self.assertTrue(broken.makefile.return_value.closed)
                self.assertEqual(sum(c.args[0].startswith(b'POST ') for sock in (broken, fresh)
                                     for c in sock.sendall.call_args_list), 1)

    def test_early_exit_closes_detached_response(self):
        sock = Mock()
        sock.makefile.return_value = response(b'abc', connection='close')
        with patch('socket.create_connection', return_value=sock):
            with self.api.response('stats') as stream:
                self.assertEqual(stream.read(1), b'a')
            self.assertTrue(stream.closed)

    def test_call_stream_uses_sse_line_endings(self):
        for ending in (b'\n', b'\r\n', b'\r'):
            for content in ('first line', '第一行\u2028第二行\u2029第三行\u0085第四行'):
                with self.subTest(ending=ending, content=content):
                    events = [
                        {'choices': [{'delta': {'content': content}}]},
                        {'choices': [{'delta': {}, 'finish_reason': 'stop'}]},
                    ]
                    frames = [b': comment',
                              *(b'data: ' + json.dumps(event, ensure_ascii=False).encode() for event in events),
                              b'data: [DONE]']
                    data = (ending * 2).join(frames) + ending * 2
                    sock = Mock()
                    sock.makefile.return_value = response(data)
                    with patch('socket.create_connection', return_value=sock):
                        self.assertEqual(self.api.call('chat/completions', {'stream': True}), events)
                        self.assertTrue(self.api.timings[None]['stream'])
