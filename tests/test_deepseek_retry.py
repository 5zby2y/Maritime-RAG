"""Retry behaviour for rate limits and transient errors; requests are stubbed."""
import pytest
import requests

import deepseek_client
from deepseek_client import DeepSeekClient, DeepSeekConfig

SUCCESS = {'choices': [{'finish_reason': 'stop',
                        'message': {'content': '{"answer":"ok"}'}}],
           'model': 'deepseek-test', 'usage': {}}


class FakeResponse:
    def __init__(self, status_code, headers=None, body=SUCCESS):
        self.status_code = status_code
        self.headers = headers or {}
        self._body = body

    def json(self):
        return self._body


@pytest.fixture
def stub(monkeypatch):
    """Capture outgoing calls and the delays between them."""
    calls, sleeps = [], []

    def register(statuses, headers=None):
        per_status = headers or {}

        def fake_post(url, json=None, headers=None, timeout=None):
            calls.append(len(calls))
            status = statuses[min(len(calls) - 1, len(statuses) - 1)]
            if isinstance(status, Exception):
                raise status
            return FakeResponse(status, per_status.get(status))
        monkeypatch.setattr(requests, 'post', fake_post)
        return calls, sleeps

    monkeypatch.setattr(deepseek_client.time, 'sleep', sleeps.append)
    return register


@pytest.fixture
def client():
    return DeepSeekClient(DeepSeekConfig('test-key', 'deepseek-test'))


def test_rate_limit_is_retried_and_honours_retry_after(client, stub):
    calls, sleeps = stub([429, 200], {429: {'Retry-After': '0'}})
    assert client.complete_json('sys', {})['data'] == {'answer': 'ok'}
    assert len(calls) == 2
    assert sleeps == [0.0]


def test_transient_server_errors_are_retried_with_backoff(client, stub):
    calls, sleeps = stub([503, 500, 200])
    assert client.complete_json('sys', {})['data'] == {'answer': 'ok'}
    assert len(calls) == 3
    assert sleeps == [deepseek_client.RETRY_BASE_DELAY,
                      deepseek_client.RETRY_BASE_DELAY * 2]


def test_exhausted_retries_raise_the_http_error(client, stub):
    calls, _ = stub([429])
    with pytest.raises(RuntimeError, match='DeepSeek HTTP 429'):
        client.complete_json('sys', {})
    assert len(calls) == deepseek_client.RETRY_ATTEMPTS + 1


def test_authentication_failures_are_not_retried(client, stub):
    calls, sleeps = stub([401])
    with pytest.raises(RuntimeError, match='DeepSeek HTTP 401'):
        client.complete_json('sys', {})
    assert len(calls) == 1
    assert sleeps == []


def test_network_errors_are_retried_then_reported(client, stub):
    calls, _ = stub([requests.ConnectionError('down')])
    with pytest.raises(RuntimeError, match='DeepSeek 请求失败或超时'):
        client.complete_json('sys', {})
    assert len(calls) == deepseek_client.RETRY_ATTEMPTS + 1


def test_non_numeric_retry_after_falls_back_to_backoff(client, stub):
    _, sleeps = stub([429, 200], {429: {'Retry-After': 'Wed, 21 Oct 2026 07:28:00 GMT'}})
    client.complete_json('sys', {})
    assert sleeps == [deepseek_client.RETRY_BASE_DELAY]
