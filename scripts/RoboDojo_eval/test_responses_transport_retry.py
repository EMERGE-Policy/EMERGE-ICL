"""Exercise the installed SDK with observed gateway failures and truncated SSE."""
import asyncio
import copy
import json
from dataclasses import asdict

import httpx
import pytest

from Emerge.providers.base import GenerationSettings
from scripts.RoboDojo_eval.test_responses_stream import provider, response, wire


MESSAGES = [
    'Upstream service is unavailable.',
    'The upstream WebSocket closed before the response completed (code 1012).',
]
CALL = {'type': 'function_call', 'id': 'fc_final', 'call_id': 'call_final',
        'name': 'record_probe', 'arguments': '{"complete":true}', 'status': 'completed'}


def sse(events):
    return httpx.Response(200, headers={'content-type': 'text/event-stream'}, text=wire(events))


def setup_provider(handler):
    p = provider(handler)
    p.api_mode = 'responses'
    p._client_queue_ms = 0
    p.generation = GenerationSettings(max_tokens=32000, reasoning_effort='xhigh')
    return p


@pytest.fixture
def delays(monkeypatch):
    observed = []
    async def sleep(delay):
        observed.append(delay)
    monkeypatch.setattr('Emerge.providers.base.asyncio.sleep', sleep)
    monkeypatch.delenv('EMERGE_LLM_REQUEST_GATE', raising=False)
    return observed


@pytest.mark.parametrize('message', MESSAGES)
@pytest.mark.parametrize('shape', ['sdk_error', 'error_event', 'failed_response'])
def test_gateway_failure_retries_identical_request_and_keeps_usage(message, shape, delays):
    requests = []
    error = {'code': 'upstream_error', 'message': message}
    def handler(req):
        requests.append(json.loads(req.content))
        if len(requests) == 1:
            events = {
                'sdk_error': [{'type': 'error', 'error': error}],
                'error_event': [{'type': 'error', **error, 'param': None, 'sequence_number': 0}],
                'failed_response': [{'type': 'response.failed',
                    'response': response(status='failed', error=error), 'sequence_number': 0}],
            }
            return sse(events[shape])
        return sse([{'type': 'response.completed', 'response': response([CALL]), 'sequence_number': 0}])
    async def exercise():
        p = setup_provider(handler)
        messages = [{'role': 'user', 'content': 'Inspect the candidate.'}]
        original = copy.deepcopy(messages)
        try:
            out = await p.chat_with_retry(messages, model='gpt-6-astra')
            assert out.finish_reason == 'tool_calls' and len(out.tool_calls) == 1
            assert requests[0] == requests[1] and messages == original
            assert requests[0]['model'] == 'gpt-6-astra'
            assert requests[0]['max_output_tokens'] == 32000
            assert requests[0]['reasoning'] == {'effort': 'xhigh'}
            assert delays == [1]
            assert out.request_attempts[0]['error'].endswith(message)
            assert len(asdict(out)['request_attempts']) == 2
            multiplier = 2 if shape == 'failed_response' else 1
            assert out.usage == {'prompt_tokens': 100*multiplier, 'completion_tokens': 30*multiplier,
                                 'total_tokens': 130*multiplier, 'cached_tokens': 40*multiplier}
            if shape != 'failed_response':
                assert out.request_attempts[0]['usage'] == {}
        finally:
            await p.aclose()
    asyncio.run(exercise())


def test_truncated_stream_discards_uncommitted_action_and_retries(delays):
    requests = []
    def handler(req):
        requests.append(req.content)
        if len(requests) == 1:
            partial = {**CALL, 'call_id': 'call_uncommitted'}
            return sse([{'type': 'response.output_item.done', 'item': partial,
                         'output_index': 0, 'sequence_number': 0}])
        return sse([{'type': 'response.completed', 'response': response([CALL]), 'sequence_number': 0}])
    async def exercise():
        p = setup_provider(handler)
        try:
            out = await p.chat_with_retry([], model='gpt-6-astra')
            assert len(out.tool_calls) == 1 and out.tool_calls[0].id.startswith('call_final|')
            assert requests[0] == requests[1] and delays == [1]
            assert out.request_attempts[0]['usage'] == {}
        finally:
            await p.aclose()
    asyncio.run(exercise())


def test_retry_exhaustion_uses_original_four_requests_and_delays(delays):
    requests = []
    def handler(req):
        requests.append(req.content)
        return sse([{'type': 'error', 'error': {'code': 'upstream_error', 'message': MESSAGES[0]}}])
    async def exercise():
        p = setup_provider(handler)
        try:
            out = await p.chat_with_retry([])
            assert out.finish_reason == 'error' and not out.tool_calls
            assert delays == [1, 2, 4] and len(requests) == 4
            assert all(body == requests[0] for body in requests)
            assert len(out.request_attempts) == 4 and out.usage == {}
        finally:
            await p.aclose()
    asyncio.run(exercise())


@pytest.mark.parametrize('status,code,message', [
    (401, 'invalid_api_key', 'Invalid key'),
    (403, 'content_policy_violation', 'Request blocked by content policy'),
    (400, 'invalid_request_error', 'Unsupported request'),
])
def test_permanent_http_error_is_not_retried(status, code, message, delays):
    requests = []
    def handler(req):
        requests.append(req.content)
        return httpx.Response(status, json={'error': {'code': code, 'message': message}})
    async def exercise():
        p = setup_provider(handler)
        try:
            out = await p.chat_with_retry([])
            assert out.finish_reason == 'invalid_request'
            assert len(requests) == 1 and delays == [] and not out.tool_calls
        finally:
            await p.aclose()
    asyncio.run(exercise())


def test_completed_response_is_accepted_before_socket_close(delays):
    class CompletedThenBroken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield wire([{'type': 'response.completed', 'response': response([CALL]), 'sequence_number': 0}]).encode()
            raise httpx.RemoteProtocolError('peer closed connection')
    requests = []
    def handler(req):
        requests.append(req.content)
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, stream=CompletedThenBroken())
    async def exercise():
        p = setup_provider(handler)
        try:
            out = await p.chat_with_retry([])
            assert out.finish_reason == 'tool_calls' and len(out.tool_calls) == 1
            assert len(requests) == 1 and delays == []
        finally:
            await p.aclose()
    asyncio.run(exercise())
