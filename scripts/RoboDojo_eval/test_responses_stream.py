"""Regressions for the observed SSE return and repeated queue dispatch failure."""
import asyncio
import json

import httpx
from openai import AsyncOpenAI

from Emerge.providers.custom_provider import CustomProvider


def wire(events):
    return ''.join('event: '+e['type']+'\ndata: '+json.dumps(e)+'\n\n' for e in events)


def response(output=(), status='completed', error=None):
    return {'id':'resp_test','object':'response','created_at':0,'model':'gpt-6-astra',
            'status':status,'output':list(output),'error':error,
            'usage':{'input_tokens':100,'output_tokens':30,'total_tokens':130,
                     'input_tokens_details':{'cached_tokens':40},'output_tokens_details':{'reasoning_tokens':10}}}


def provider(handler):
    p=object.__new__(CustomProvider);p.default_model='gpt-6-astra';p._session_key='test';p.request_observer=None
    p._client=AsyncOpenAI(api_key='test-only',base_url='https://fixture.invalid/v1',
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),max_retries=0)
    return p


def test_sse_terminal_preserves_tool_reasoning_usage_and_pair_replay():
    requests=[]
    reason={'type':'reasoning','id':'rs_test','summary':[],'encrypted_content':'opaque-test'}
    call={'type':'function_call','id':'fc_test','call_id':'call_test','name':'record_probe',
          'arguments':'{"seen":true}','status':'completed'}
    def handler(req):
        data=json.loads(req.content);requests.append(data)
        assert data['stream'] is True and data['reasoning']['effort']=='xhigh'
        if len(requests)==1:
            # Some gateways put the encrypted value on item.done; retain it once.
            final=response([{k:v for k,v in reason.items() if k!='encrypted_content'},call])
            events=[{'type':'response.output_item.done','output_index':0,'item':reason,'sequence_number':0},
                    {'type':'response.completed','response':final,'sequence_number':1}]
        else:
            assert any(x.get('encrypted_content')=='opaque-test' for x in data['input'])
            assert any(x.get('type')=='function_call_output' and x['call_id']=='call_test' for x in data['input'])
            final=response([{'type':'message','id':'msg_test','role':'assistant','status':'completed',
                'content':[{'type':'output_text','text':'OK','annotations':[]}]}])
            events=[{'type':'response.completed','response':final,'sequence_number':0}]
        return httpx.Response(200,headers={'content-type':'text/event-stream'},text=wire(events))
    async def exercise():
        p=provider(handler)
        try:
            messages=[{'role':'user','content':'Inspect and record.'}]
            first=await p._respond(messages,None,None,32000,'xhigh',None)
            assert len(first.tool_calls)==1 and first.thinking_blocks[0]['encrypted_content']=='opaque-test'
            assert first.usage=={'prompt_tokens':100,'completion_tokens':30,'total_tokens':130,'cached_tokens':40}
            messages.extend([{'role':'assistant','content':first.content,'thinking_blocks':first.thinking_blocks,
                'tool_calls':[x.to_openai_tool_call() for x in first.tool_calls]},
                {'role':'tool','tool_call_id':first.tool_calls[0].id,'name':'record_probe','content':'Recorded'}])
            second=await p._respond(messages,None,None,32000,'xhigh',None)
            assert second.content=='OK' and len(requests)==2
        finally:await p.aclose()
    asyncio.run(exercise())


def test_stream_without_terminal_uses_transport_recovery():
    def handler(req):return httpx.Response(200,headers={'content-type':'text/event-stream'},text=': keepalive\n\n')
    async def exercise():
        p=provider(handler)
        try:
            result=await p._respond([],None,None,32000,'xhigh',None)
            assert result.finish_reason=='error' and p._is_transient_error(result.content) and not result.tool_calls
        finally:await p.aclose()
    asyncio.run(exercise())


def test_failed_terminal_retains_usage_and_nonretryable_error():
    event={'type':'response.failed','response':response(status='failed',error={'code':'invalid_prompt','message':'Unsupported request'}),'sequence_number':0}
    async def exercise():
        p=provider(lambda req:httpx.Response(200,headers={'content-type':'text/event-stream'},text=wire([event])))
        try:
            result=await p._respond([],None,None,32000,'xhigh',None)
            assert result.finish_reason=='invalid_request' and result.usage['prompt_tokens']==100
        finally:await p.aclose()
    asyncio.run(exercise())


def test_dispatch_stops_on_protocol_error_but_keeps_native_failures():
    from scripts.RoboDojo_eval.eval_robodojo_agent import _case_results
    calls=[]
    def broken(i):
        calls.append(i)
        return {'case_id':i,'termination_reason':'infrastructure_error:agent:invalid_response'}
    results=list(_case_results(list(range(50)),broken,2))
    assert sorted(calls)==[0,1] and len(results)==2
    native=list(_case_results(list(range(50)),lambda i:{'case_id':i,'termination_reason':'native_terminated'},2))
    assert len(native)==50


def test_observed_upstream_stream_read_error_uses_existing_transport_recovery():
    """Replay the exact gateway error through both supported SSE failure shapes."""
    error = {'code': 'upstream_stream_read_error',
             'message': 'Upstream response stream was interrupted'}
    events = [
        {'type': 'error', **error, 'param': None, 'sequence_number': 0},
        {'type': 'response.failed', 'response': response(status='failed', error=error),
         'sequence_number': 0},
    ]

    async def exercise():
        for event in events:
            p = provider(lambda req: httpx.Response(
                200, headers={'content-type': 'text/event-stream'}, text=wire([event])))
            try:
                result = await p._respond([], None, None, 32000, 'xhigh', None)
                assert result.finish_reason == 'error'
                assert 'upstream_stream_read_error' in result.content
                assert not result.tool_calls
                assert result.usage == ({} if event['type'] == 'error' else {
                    'prompt_tokens': 100, 'completion_tokens': 30,
                    'total_tokens': 130, 'cached_tokens': 40})
            finally:
                await p.aclose()
    asyncio.run(exercise())


def test_observed_upstream_request_failure_uses_existing_transport_recovery():
    """Replay the observed gateway request failure without extending retry budgets."""
    error = {'code': 'upstream_error', 'message': 'Upstream request failed'}
    events = [
        {'type': 'error', **error, 'param': None, 'sequence_number': 0},
        {'type': 'response.failed', 'response': response(status='failed', error=error),
         'sequence_number': 0},
    ]

    async def exercise():
        for event in events:
            p = provider(lambda req: httpx.Response(
                200, headers={'content-type': 'text/event-stream'}, text=wire([event])))
            try:
                result = await p._respond([], None, None, 32000, 'xhigh', None)
                assert result.finish_reason == 'error'
                assert 'upstream_error: Upstream request failed' in result.content
                assert p._is_transient_error(result.content)
                assert not result.tool_calls
                assert result.usage == ({} if event['type'] == 'error' else {
                    'prompt_tokens': 100, 'completion_tokens': 30,
                    'total_tokens': 130, 'cached_tokens': 40})
            finally:
                await p.aclose()
    asyncio.run(exercise())

def test_observed_account_concurrency_limit_uses_existing_recovery():
    """Replay the observed account-capacity error through both SSE shapes."""
    error = {'code': 'gateway_concurrency_limit',
             'message': 'Concurrency limit exceeded for account, please retry later'}
    events = [
        {'type': 'error', **error, 'param': None, 'sequence_number': 0},
        {'type': 'response.failed', 'response': response(status='failed', error=error),
         'sequence_number': 0},
    ]

    async def exercise():
        for event in events:
            p = provider(lambda req: httpx.Response(
                200, headers={'content-type': 'text/event-stream'}, text=wire([event])))
            try:
                result = await p._respond([], None, None, 32000, 'xhigh', None)
                assert result.finish_reason == 'error'
                assert 'gateway_concurrency_limit' in result.content
                assert p._is_transient_error(result.content)
                assert not result.tool_calls
                assert result.usage == ({} if event['type'] == 'error' else {
                    'prompt_tokens': 100, 'completion_tokens': 30,
                    'total_tokens': 130, 'cached_tokens': 40})
            finally:
                await p.aclose()
    asyncio.run(exercise())
