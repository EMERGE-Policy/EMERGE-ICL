"""Cycle links, legacy reads and exact selected-input persistence."""
import base64
import json
from copy import deepcopy
from pathlib import Path

from emerge_icl.context.archive import ModelInputArchive, load_model_input
from emerge_icl.records.operation import action_request, link_reviews, operation_kind
from emerge_icl.records.store import EpisodeStore, read_cycles, read_operations


def operation(action_id, kind, before, after, *, proposal=None, review=None, rejected=False):
    return dict(action_id=action_id, operation=kind, source={'kind':'live','episode_id':'one'},
        observation=before, proposal=proposal, assessment=review,
        review_observation_id=before['observation_id'], rejected=rejected,
        decision={'action_type':'vla_execute','parameters':{},'reasoning':'test'},
        execution=dict(status='failed' if rejected else 'completed',
            executed_steps=after['step']-before['step'], step_interval=[before['step'],after['step']],
            record=None, feedback=None, duration_ms=1, detail='recorded'), next_observation=after)


def test_cycle_keeps_candidate_rejections_and_explicit_previous_result(tmp_path):
    store = EpisodeStore(tmp_path)
    o0={'observation_id':'o0','step':0};o5={'observation_id':'o5','step':5}
    proposal={'observation_id':'o0','action_type':'vla_execute','parameters':{}}
    store.append(operation('p0','prepare',o0,o0,proposal=proposal))
    store.append(operation('bad','execute',o0,o0,proposal=proposal,rejected=True))
    store.append(operation('e0','execute',o0,o5,proposal=proposal))
    proposal5={**proposal,'observation_id':'o5'}
    review={'last_chunk':'failed','last_chunk_evidence':'empty fingers'}
    store.append(operation('p5','prepare',o5,o5,proposal=proposal5))
    store.append(operation('e5','execute',o5,{'observation_id':'o10','step':10},
                           proposal=proposal5,review=review))
    cycles=sorted((json.loads(p.read_text()) for p in store.root.glob('cycles/*/cycle.json')),key=lambda c:c['step_interval'][0])
    events=[op for cycle in cycles for op in cycle['raw_operations']]
    assert events[-1]['review']['previous_execution_id']=='e0'
    assert events[0]['execution'] is None and events[0]['decision'] is None
    assert events[0]['candidate_ref']==events[1]['candidate_ref']==events[2]['candidate_ref']
    assert events[0]['observation_ref']==events[1]['observation_ref']
    assert not (tmp_path/'artifacts/interactions.jsonl').exists()
    cycles=read_cycles(tmp_path/'artifacts')
    assert [r['action_id'] for r in cycles[0]['operations']]==['p0','bad','e0']
    records=link_reviews(read_operations(tmp_path/'artifacts'))
    assert records[0]['request']['action_type']=='vla_execute'
    assert records[0]['decision'] is None
    assert 'result_assessment' not in records[2]
    assert records[-1]['reviewed_execution_id']=='e0'
    assert records[-1]['assessment']['last_chunk_evidence']=='empty fingers'


def test_new_operations_follow_legacy_episode_without_rewriting_it(tmp_path):
    artifacts=tmp_path/'artifacts';artifacts.mkdir()
    o0={'observation_id':'o0','step':0};o5={'observation_id':'o5','step':5}
    old=operation('old','execute',o0,o5)
    legacy=artifacts/'interactions.jsonl';legacy.write_text(json.dumps(old)+'\n')
    original=legacy.read_bytes()
    EpisodeStore(tmp_path).append(operation('new','execute',o5,{'observation_id':'o6','step':6},
        review={'last_chunk':'progressing','last_chunk_evidence':'retained'}))
    records=link_reviews(read_operations(artifacts))
    assert [r['action_id'] for r in records]==['old','new']
    assert 'result_assessment' not in records[0]
    assert records[1]['reviewed_execution_id']=='old'
    assert records[1]['assessment']['last_chunk_evidence']=='retained'
    assert legacy.read_bytes()==original


def test_selected_input_round_trip_preserves_tools_images_and_message_order(tmp_path):
    image='data:image/png;base64,'+base64.b64encode(b'original image bytes').decode()
    messages=[{'role':'system','content':'fixed rules'},
              {'role':'user','content':[{'type':'text','text':'current candidate'},
                  {'type':'image_url','image_url':{'url':image,'detail':'auto'}}]}]
    tools=[{'type':'function','function':{'name':'act','parameters':{'type':'object'}}}]
    original=deepcopy(messages)
    archive=ModelInputArchive(tmp_path)
    first=archive.save(run_id='one',iteration=1,model='test',messages=messages,tools=tools,
                       selection={'phase':'review','observation_id':'o5'})
    archive.save(run_id='one',iteration=2,model='test',messages=messages,tools=tools,
                 selection={'phase':'review','observation_id':'o5'})
    assert load_model_input(first)==dict(model='test',messages=messages,tools=tools)
    assert messages==original
    assert len(list((archive.root/'images').iterdir()))==1
    assert not (archive.root/'objects').exists()
    inspected=load_model_input(first,inline_images=False)
    image_path=Path(inspected['messages'][1]['content'][1]['image_url']['url']['path'])
    assert image_path.read_bytes()==b'original image bytes'


def test_agent_archives_the_messages_it_passes_to_the_provider(tmp_path):
    import asyncio
    from types import SimpleNamespace

    from Emerge.agent.context import ContextBuilder
    from Emerge.agent.loop import AgentLoop
    from Emerge.providers.base import LLMResponse
    class Provider:
        async def chat_with_retry(self, **kwargs):
            self.received = deepcopy(kwargs)
            return LLMResponse(content='finished')
    loop=AgentLoop.__new__(AgentLoop)
    loop.workspace=tmp_path;loop.run_id='one';loop.context=ContextBuilder(tmp_path,context_view={'enabled':True})
    loop.provider=Provider();loop.tools=SimpleNamespace(get_definitions=lambda:[])
    loop.model='test';loop.stream_output=False;loop.max_iterations=1
    loop.max_image_turns=None;loop.full_action_results=None
    loop.history_token_budget=None;loop.history_image_budget=None
    loop.last_run_info={'usage':{}};events=[];loop._emit=lambda kind,data:events.append((kind,data))
    asyncio.run(loop._run_agent_loop([{'role':'system','content':'rules'},
                                    {'role':'user','content':'Fold the clothes neatly.'}]))
    selected=next(data for kind,data in events if kind=='context.selected')
    assert load_model_input(selected['input_file'])==loop.provider.received
    manifest=json.loads(Path(selected['input_file']).read_text())
    assert manifest['input']['selection']['message_sections'][0]['name']=='fixed'
    completed=next(data for kind,data in events if kind=='llm.completed')
    output=json.loads(Path(completed['output_file']).read_text())
    assert completed['output_file']==selected['input_file']
    assert output['output']['text']=='finished'
    assert output['output']['other_tool_calls']==[]


def test_legacy_prepare_and_execute_have_distinct_request_semantics(tmp_path):
    artifacts=tmp_path/'artifacts';artifacts.mkdir()
    state={'observation_id':'o0','step':0}
    prepare=operation('p','prepare',state,state,proposal={'preview':{'kind':'geometric_targets'}})
    executed=operation('e','execute',state,{'observation_id':'o5','step':5})
    path=artifacts/'interactions.jsonl';path.write_text('\n'.join(json.dumps(x) for x in [prepare,executed]))
    original=path.read_bytes();records=read_operations(artifacts)
    assert records[0]['decision'] is None
    assert records[0]['request']==prepare['decision']
    assert records[1]['decision']==executed['decision']
    assert path.read_bytes()==original
    params={'observation_id':'o0','prepare_only':True,'step':3,'review':{'last_chunk':'failed'}}
    assert operation_kind('vla_execute',params)=='prepare'
    assert action_request('vla_execute',params,'inspect')['parameters']=={'step':3}


def test_multiple_proposals_share_one_observation_interaction(tmp_path):
    store=EpisodeStore(tmp_path)
    before={'observation_id':'o0','step':0}
    after={'observation_id':'o5','step':5}
    first={'action_type':'vla_execute','parameters':{'version':1}}
    second={'action_type':'vla_execute','parameters':{'version':2}}
    store.append(operation('p1','prepare',before,before,proposal=first))
    store.append(operation('p2','prepare',before,before,proposal=second))
    store.append(operation('e','execute',before,after,proposal=second))
    cycles=read_cycles(tmp_path/'artifacts')
    assert len(cycles)==1
    assert [r['action_id'] for r in cycles[0]['operations']]==['p1','p2','e']


def test_old_operation_cycle_key_reads_as_control_cycle(tmp_path):
    store=EpisodeStore(tmp_path)
    before={'observation_id':'o0','step':0};after={'observation_id':'o5','step':5}
    store.append(operation('e','execute',before,after))
    path=next(store.root.glob('cycles/*/cycle.json'))
    cycle=json.loads(path.read_text())
    event=cycle['raw_operations'][0]
    assert event['schema_version']=='Emerge.episode_operation.v3'
    event['schema_version']='Emerge.episode_operation.v2'
    event['interaction_id']=event.pop('control_cycle_id')
    path.write_text(json.dumps(cycle)+'\n')
    restored=read_operations(tmp_path/'artifacts')[0]
    assert restored['control_cycle_id']=='o0'
    assert 'interaction_id' not in restored
