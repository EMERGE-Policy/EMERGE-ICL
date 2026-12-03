"""Saved semantic content is readable without changing the captured model input."""
import json
from copy import deepcopy

from Emerge.agent.context import ContextBuilder
from emerge_icl.context.archive import ModelInputArchive, load_model_input
from emerge_icl.context.schema import ControlContent
from emerge_icl.records.store import EpisodeStore
from scripts.RoboDojo_eval.test_bounded_context import exchange, execute, observation, prepare, view
from scripts.RoboDojo_eval.test_episode_archive import operation


def test_saved_review_input_has_history_and_only_current_observation_candidate_preview(tmp_path):
    builder=ContextBuilder(tmp_path,context_view={'enabled':True})
    messages=[{'role':'system','content':'rules'},{'role':'user','content':'task'}]
    exchange(messages,'observe',{},observation(0),images=True)
    prepare(messages,0);execute(messages,0);prepare(messages,15)
    actual=view(builder,messages);original=deepcopy(actual)
    path=ModelInputArchive(tmp_path).save(run_id='run',iteration=1,model='test',messages=actual,
        tools=[],selection=builder.last_view_stats)
    call=json.loads(path.read_text());context=call['input']['context']
    assert set(('task_and_rules','reference_cycles','history_cycles','current_cycle'))<=context.keys()
    assert len(context['history_cycles'])==1 and len(context['history_cycles'][0]['execution'])==1
    current=context['current_cycle']
    assert current['observation']['observation_id']=='o15'
    assert len(current['proposal'])==len(current['preview'])==1
    assert len(current['preview'][0]['kinematics']['rows'])==50
    assert current['review']==current['decision']==current['execution']==[]
    assert load_model_input(path)['messages']==original and actual==original


def test_saved_reference_uses_same_named_stages_without_invented_agent_judgments(tmp_path):
    record=dict(record_id='demo',source={'kind':'official_training_hdf5','episode_id':'demo'},
        observation={'observation_id':'before','step':0},next_observation={'observation_id':'after','step':15},
        execution={'recorded_steps':15,'executed_steps':None})
    reference=ControlContent().reference(record)
    messages=[{'role':'user','content':[{'type':'text','text':'[Recorded reference]\n'+json.dumps(reference)}]}]
    path=ModelInputArchive(tmp_path).save(run_id='run',iteration=1,model='test',messages=messages,tools=[],
        selection={'phase':'proposal','message_sections':[{'name':'reference','start':0,'end':1}]})
    cycle=json.loads(path.read_text())['input']['context']['reference_cycles'][0]
    assert cycle['source']['kind']=='official_training_hdf5'
    assert cycle['observation']['step']==0
    assert cycle['proposal']==cycle['preview']==cycle['review']==cycle['decision']==[]
    assert cycle['execution'][0]['recorded_steps']==15


def test_cycle_file_exposes_stages_and_preserves_original_operations(tmp_path):
    store=EpisodeStore(tmp_path);before={'observation_id':'o0','step':0};after={'observation_id':'o5','step':5}
    candidate={'action_type':'vla_execute','preview':{'kind':'path'}}
    store.append(operation('p','prepare',before,before,proposal=candidate))
    store.append(operation('e','execute',before,after,proposal=candidate,
        review={'last_chunk':'not_started','action_fit':'on_track'}))
    cycle=json.loads(next(store.root.glob('cycles/*/cycle.json')).read_text())
    assert set(('observation','proposal','preview','review','decision','execution'))<=cycle.keys()
    assert cycle['observation']==before
    assert cycle['proposal'][0]['candidate']['action_type']=='vla_execute'
    assert cycle['review'][0]['data']['action_fit']=='on_track'
    assert cycle['execution'][0]['data']['executed_steps']==5
    assert [op['action_id'] for op in cycle['raw_operations']]==['p','e']


def test_review_and_decision_are_readable_without_losing_full_provider_output(tmp_path):
    from dataclasses import asdict

    from Emerge.providers.base import LLMResponse, ToolCallRequest
    from emerge_icl.context.archive import load_model_output
    archive=ModelInputArchive(tmp_path)
    path=archive.save(run_id='run',iteration=1,model='test',messages=[],tools=[],selection={'observation_id':'o0','phase':'review'})
    response=LLMResponse(content='Keep holding.',tool_calls=[ToolCallRequest(id='chosen',name='execute_robot_action',
        arguments={'action_type':'vla_execute','parameters':{'step':5,'review':{'last_chunk':'progressing'}},'reasoning':'Continue briefly.'})],
        thinking_blocks=[{'type':'reasoning','encrypted_content':'opaque'}])
    archive.save_output(path,response)
    call=json.loads(path.read_text())
    assert call['output']['review'][0]['data']=={'last_chunk':'progressing'}
    assert call['output']['decision'][0]['parameters']=={'step':5}
    assert call['output']['review'][0]['tool_call_id']==call['output']['decision'][0]['tool_call_id']
    assert load_model_output(path)==asdict(response)
