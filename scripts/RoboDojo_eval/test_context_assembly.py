"""Cycle metadata describes the actual selected messages without changing them."""
from copy import deepcopy

from Emerge.agent.context import ContextBuilder
from emerge_icl.context.snapshot import input_content
from scripts.RoboDojo_eval.test_bounded_context import exchange, execute, observation, prepare


def test_stage_view_uses_only_received_messages(tmp_path):
    builder=ContextBuilder(tmp_path,context_view={'enabled':True})
    messages=[{'role':'system','content':'rules'},{'role':'user','content':'task'}]
    exchange(messages,'observe',{},observation(0),images=True)
    prepare(messages,0);execute(messages,0);prepare(messages,15)
    request=builder.build_model_input(messages,tools=[]);before=deepcopy(request)
    view=input_content(request,builder.last_view_stats)
    assert request==before
    assert view['history_cycles'][0]['execution']
    assert view['current_cycle']['proposal'] and view['current_cycle']['preview']
    assert not view['current_cycle']['review'] and not view['current_cycle']['execution']
    assert set(view['observations'])=={'o0','o15'}
