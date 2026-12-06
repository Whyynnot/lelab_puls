"""Offline checks for a lost update response and management-tunnel recovery."""
from email.message import Message
from http.client import RemoteDisconnected
from io import BytesIO
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch
from urllib.error import HTTPError
from uuid import uuid4

import archive_client
from console_control import Runtime
import rollout


class UpdateConnectionTests(unittest.TestCase):
    def setUp(self):
        self.runtime = Runtime('http://127.0.0.1:17455', '.', 'hardware')
        self.body = dict(update_id=str(uuid4()), groups=[str(uuid4())], source='hardware',
                         policy_version='before', train_minibatch_size=8, train_epochs=3)
        self.ensure = Mock()
        self.enterContext(patch.dict(sys.modules, {'management_transport': SimpleNamespace(ensure=self.ensure)}))
        self.enterContext(patch.object(rollout.time, 'sleep'))

    def test_committed_update_replies_after_transport_recovery(self):
        requests = []
        ledger = {}

        def exchange(req, timeout):
            self.assertEqual(req.full_url, self.runtime.url + '/update')
            body = json.loads(req.data)
            self.assertEqual(body, self.body)
            requests.append(req.data)
            if body['update_id'] not in ledger:
                ledger[body['update_id']] = dict(update_id=body['update_id'], policy_version='after')
            if self.ensure.call_count == 1:
                raise RemoteDisconnected('response lost after commit')
            response = BytesIO(json.dumps(ledger[body['update_id']]).encode())
            response.headers = Message()
            response.headers['Content-Type'] = 'application/json'
            return response

        with patch.object(rollout.request, 'urlopen', side_effect=exchange):
            result = self.runtime.update(self.body)
        self.assertEqual(result, ledger[self.body['update_id']])
        self.assertEqual(len(ledger), 1)
        self.assertEqual(requests, [requests[0]] * 4)
        self.assertEqual(self.ensure.call_args_list, [call(), call()])

    def test_business_errors_do_not_recover_or_resend(self):
        for status in (409, 500):
            with self.subTest(status=status):
                self.ensure.reset_mock()
                err = HTTPError(self.runtime.url, status, 'update rejected', {}, BytesIO(b'{"error":"rejected"}'))
                with patch.object(rollout.request, 'urlopen', side_effect=err) as send:
                    with self.assertRaisesRegex(rollout.TransportError, f'HTTP {status}') as error:
                        self.runtime.update(self.body)
                self.assertNotIsInstance(error.exception, rollout.TransportUnavailable)
                send.assert_called_once()
                self.ensure.assert_called_once_with()

    def test_exhausted_gateway_failures_report_transport_unavailable(self):
        def unavailable(req, timeout):
            raise HTTPError(req.full_url, 504, 'gateway timeout', {}, BytesIO(b''))

        with patch.object(rollout.request, 'urlopen', side_effect=unavailable) as send:
            with self.assertRaisesRegex(rollout.TransportUnavailable, 'HTTP 504'):
                self.runtime.update(self.body)
        self.assertEqual(self.ensure.call_args_list, [call(), call()])
        self.assertEqual(send.call_count, 6)

    def test_archive_retries_same_committed_id(self):
        uid = self.body['update_id']
        success = dict(update_id=uid, episodes=32)
        with patch.object(archive_client, 'request', side_effect=[RemoteDisconnected(), success]) as send:
            self.assertEqual(self.runtime.archive_update(uid), success)
        archive = call(self.runtime.url, 'POST', '/archive_update', payload={'update_id': uid})
        self.assertEqual(send.call_args_list, [archive, archive])
        self.assertEqual(self.ensure.call_args_list, [call(), call()])


if __name__ == '__main__':
    unittest.main()
