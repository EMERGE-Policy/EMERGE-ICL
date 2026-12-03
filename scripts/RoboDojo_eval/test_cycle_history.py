"""Whole-interaction retention, open-tail phases and checkpoint consistency."""
import json

from scripts.RoboDojo_eval.test_bounded_context import execute, observation


def test_observe_after_execution_in_same_response_preserves_start_boundary():
    from emerge_icl.context.cycles import index_control_cycles
    messages=[]
    execute(messages,0)
    # One assistant response invokes execute, then observe.
    messages[0]['tool_calls'].append({'id':'observe-after','type':'function','function':{
        'name':'execute_robot_action','arguments':json.dumps({'action_type':'observe','parameters':{}})}})
    messages[1]['_context']={'operation':'execute','executed_steps':15}
    messages.append({'role':'tool','name':'execute_robot_action','tool_call_id':'observe-after',
        'content':json.dumps(observation(15))})
    _,units,_=index_control_cycles(messages,{})
    assert [(u.start_id,u.end_id) for u in units]==[('o0','o15')]




def test_section_observation_catalog_reads_original_definition():
    from emerge_icl.context.archive import shared_observations
    original=observation(246)
    messages=[{'role':'tool','content':'[Control context]\n'+json.dumps({'observation':original})},
        {'role':'user','content':'[Current control cycle]\n'+json.dumps({'observation_id':'o246'})}]
    assert shared_observations(messages)=={'o246':original}
