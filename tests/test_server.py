from contextlib import closing
from http.client import HTTPConnection
import json
from socket import create_connection
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import app


class ServerTests(unittest.TestCase):
    def setUp(self):
        self.server = app.ReaderServer(('127.0.0.1', 0))
        self.server.neural = SimpleNamespace(status='Test detector')
        self.addCleanup(self.server.server_close)
        thread = Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)

    def connection(self):
        return closing(HTTPConnection(*self.server.server_address, timeout=2))

    def status(self):
        with self.connection() as client:
            client.request('GET', '/api/status', headers={'Host': '127.0.0.1:8765'})
            with client.getresponse() as response:
                return response.status

    def test_status_responds_while_a_connection_waits_for_headers(self):
        with create_connection(self.server.server_address, timeout=3) as slow:
            slow.sendall(b'GET /api/status HTTP/1.1\r\nHost: ')
            self.assertEqual(self.status(), 200)

    def test_status_and_second_upload_respond_while_extraction_runs(self):
        started = Event()
        release = Event()
        headers = {'Host': '127.0.0.1:8765', 'Content-Type': 'application/pdf'}

        def slow_extract(*args, **kwargs):
            started.set()
            if not release.wait(10):
                raise RuntimeError('Test extraction was not released')
            return {'status': 'not_found'}

        with patch.object(app, 'extract', side_effect=slow_extract) as extract, self.connection() as first:
            first.request('POST', '/api/extract', b'an upload', headers)
            try:
                self.assertTrue(started.wait(3))
                self.assertEqual(self.status(), 200)
                with self.connection() as second:
                    second.request('POST', '/api/extract', b'another upload', headers)
                    with second.getresponse() as response:
                        self.assertEqual(response.status, 409)
                extract.assert_called_once()
            finally:
                release.set()
            with first.getresponse() as response:
                self.assertEqual(response.status, 200)

    def test_deeper_search_starts_with_the_fast_reader(self):
        self.server.fast = object()
        headers = {'Host': '127.0.0.1:8765', 'Content-Type': 'application/pdf'}
        with patch.object(app, 'extract', return_value={'status': 'review'}) as extract:
            for path in ('/api/extract', '/api/extract/deep'):
                with self.connection() as client:
                    client.request('POST', path, b'a test upload', headers)
                    with client.getresponse() as response:
                        self.assertEqual(response.status, 200)
            ordinary, deep = extract.call_args_list
            self.assertTrue(ordinary.kwargs['quick'])
            self.assertLessEqual(ordinary.args[2].max_seconds, 3)
            self.assertFalse(deep.kwargs['quick'])
            self.assertIs(deep.kwargs['fast'], self.server.fast)

    def test_upload_validation_distinguishes_input_errors(self):
        cases = (
            ('image/jpeg', '0', 400, 'empty_upload'),
            ('image/jpeg', str(app.CFG.max_bytes + 1), 413, 'upload_too_large'),
            ('text/plain', '12', 415, 'unsupported_type'),
        )
        for content_type, length, status, reason in cases:
            with self.subTest(reason=reason), self.connection() as client:
                client.request('POST', '/api/extract', headers={
                    'Host': '127.0.0.1:8765', 'Content-Type': content_type, 'Content-Length': length,
                })
                with client.getresponse() as response:
                    self.assertEqual(response.status, status)
                    self.assertEqual(json.load(response)['reason'], reason)
