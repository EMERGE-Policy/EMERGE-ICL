"""Exercise the shared request slot used by the four-suite campaign."""
import asyncio
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from Emerge.providers.base import LLMResponse
from Emerge.providers.custom_provider import CustomProvider


def test_workers_share_one_request_slot(tmp_path,monkeypatch):
    monkeypatch.setenv("EMERGE_LLM_REQUEST_GATE",str(tmp_path/"request.gate"))
    state={"active":0,"peak":0,"calls":0}
    class Provider(CustomProvider):
        def __init__(self):self._client_queue_ms=0
        async def _respond(self,*args):
            state["active"]+=1
            state["peak"]=max(state["peak"],state["active"])
            await asyncio.sleep(.02)
            state["calls"]+=1
            state["active"]-=1
            return LLMResponse(content="ok")
    async def run():
        return await asyncio.gather(Provider()._respond_queued(),Provider()._respond_queued())
    responses=asyncio.run(run())
    assert state["peak"]==1 and state["calls"]==2
    assert all(response.content=="ok" for response in responses)


@pytest.mark.parametrize("error_code", ["rate_limit_exceeded", "gateway_concurrency_limit"])
def test_rate_limit_sets_shared_cooldown(tmp_path,monkeypatch,error_code):
    path=tmp_path/"request.gate"
    monkeypatch.setenv("EMERGE_LLM_REQUEST_GATE",str(path))
    class Provider(CustomProvider):
        def __init__(self):self._client_queue_ms=0
        async def _respond(self,*args):
            return LLMResponse(content="Error: "+error_code,finish_reason="error")
    started=time.time()
    response=asyncio.run(Provider()._respond_queued())
    assert response.finish_reason=="error"
    assert started+59<=float(path.read_text())<=time.time()+61
