"""Model-facing stages preserve recorded facts and native call/result pairing."""
import json
from copy import deepcopy

import pytest

from Emerge.agent.context import ContextBuilder
from emerge_icl.context.history import packet
from emerge_icl.records.store import EpisodeStore, read_operations
from scripts.RoboDojo_eval.test_bounded_context import (
    exchange,
    execute,
    observation,
    paired,
    prepare,
    view,
)
from scripts.RoboDojo_eval.test_episode_archive import operation


def test_review_decision_and_execution_are_distinct_and_observations_are_not_repeated(tmp_path):
    c=ContextBuilder(tmp_path,context_view={'enabled':True})
    archive=[{'role':'system','content':'rules'},{'role':'user','content':'task'}]
    exchange(archive,'observe',{},observation(0),images=True)
    prepare(archive,0);execute(archive,0);prepare(archive,15);execute(archive,15)
    original=deepcopy(archive);request=view(c,archive)
    assert archive==original and paired(request)
    stages={s for item in c.last_view_stats['message_stages'] for s in item['stages']}
    assert {'Observation','Proposal','Preview','Review','Decision','Execution'} <= stages
    assert not any(isinstance(m.get('content'),str) and m['content'].startswith('[Recorded Agent Review]') for m in request)
    original_calls={call['id']:call for message in original for call in message.get('tool_calls',[])}
    calls=[json.loads(call['function']['arguments']) for message in request for call in message.get('tool_calls',[])]
    assert sum('review' in args.get('parameters',{}) for args in calls)==2
    for message in request:
        for call in message.get('tool_calls',[]):assert call==original_calls[call['id']]
    assert [m.get('thinking_blocks') for m in request if m['role']=='assistant']==[m.get('thinking_blocks') for m in original if m['role']=='assistant']
    from emerge_icl.context.archive import ModelInputArchive, load_model_input
    from emerge_icl.context.snapshot import input_content
    stage_view=input_content(request,c.last_view_stats)
    assert set(stage_view['observations'])=={'o0','o15','o30'}
    cycles=stage_view['history_cycles']
    assert sum(len(x['execution']) for x in cycles)==2
    assert sum(len(x['review']) for x in cycles)==2
    assert sum(len(x['decision']) for x in cycles)==2
    assert all(x['proposal'] and x['preview'] for x in cycles)
    saved=ModelInputArchive(tmp_path).save(run_id='native',iteration=1,model='test',
        messages=request,tools=[],selection=c.last_view_stats)
    assert load_model_input(saved)['messages']==request



@pytest.mark.parametrize('start_step',[0,241])
def test_pending_proposal_does_not_create_review_decision_or_execution(tmp_path,start_step):
    c=ContextBuilder(tmp_path,context_view={'enabled':True})
    archive=[{'role':'system','content':'rules'},{'role':'user','content':'task'}]
    exchange(archive,'observe',{},observation(start_step),images=True);prepare(archive,start_step)
    request=view(c,archive)
    stages={s for item in c.last_view_stats['message_stages'] for s in item['stages']}
    assert {'Proposal','Preview'} <= stages
    assert not {'Review','Decision','Execution'} & stages
    payloads=[packet(m.get('content')) for m in request if m.get('role')=='tool']
    assert not any('execution' in p for p in payloads if p)
    assert c.last_view_stats['counts']['physical_blocks']==0
    assert c.last_view_stats['counts']['executed_steps']==0


def test_archive_stores_preview_separately_and_reuses_observation_body(tmp_path):
    o0={'observation_id':'o0','step':0};o5={'observation_id':'o5','step':5}
    candidate={'action_type':'vla_execute','preview':{'kind':'kinematic_vla','rows':[1,2]}}
    store=EpisodeStore(tmp_path)
    store.append(operation('p','prepare',o0,o0,proposal=candidate))
    store.append(operation('e','execute',o0,o5,proposal=candidate))
    events=json.loads(next(store.root.glob('cycles/*/cycle.json')).read_text())['raw_operations']
    assert events[0]['candidate_ref']==events[1]['candidate_ref']
    assert events[0]['observation_ref']==events[0]['result_observation_ref']==events[1]['observation_ref']
    assert 'preview' not in json.loads((store.root/events[0]['candidate_ref']).read_text())
    preview=json.loads((store.root/events[0]['preview_ref']).read_text())
    assert preview['candidate_ref']==events[0]['candidate_ref']
    records=read_operations(tmp_path/'artifacts')
    assert records[0]['preview']==candidate['preview']
    assert records[0]['proposal']=={'action_type':'vla_execute'}


def test_reference_keeps_separate_preview_and_omits_legacy_derived_analysis(tmp_path):
    from emerge_icl.context.experience import reference_view
    from emerge_icl.context.schema import ControlContent
    record=dict(record_id='old',source={'kind':'historical_agent','episode_id':'old-episode'},
        observation={'observation_id':'old0','step':0,'images':[]},
        proposal={'action_type':'vla_execute','candidate_file':'candidate.npz',
                  'preview':{'kind':'kinematic_vla','file':'poses.json'}},
        decision={'action_type':'vla_execute','parameters':{'step':5}},execution={'executed_steps':5},
        next_observation={'observation_id':'old5','step':5,'images':[]},
        result_assessment={'outcome':'progressing','evidence':'old derived field'})
    shown,_=reference_view(record,tmp_path/'old.json',tmp_path)
    assert shown['proposal']=={'origin':None}
    projected=ControlContent().reference(record)
    assert projected['cycles'][0]['operations'][0]['preview']['geometry']['kind']=='kinematic_vla'
    assert 'result_assessment' not in json.dumps(projected)


def test_episode_export_has_one_observation_catalog_and_no_expanded_next_state():
    from emerge_icl.records.export import episode_context
    o0={'observation_id':'o0','step':0};o5={'observation_id':'o5','step':5}
    prepare=operation('p','prepare',o0,o0,proposal={'preview':{'kind':'geometric_targets'}})
    execute=operation('e','execute',o0,o5,proposal=prepare['proposal'])
    result=episode_context([prepare,execute])
    assert set(result['observations'])=={'o0','o5'}
    assert len(result['cycles'])==1
    assert result['cycles'][0]['operations'][0]['execution'] is None
    assert result['cycles'][0]['result_observation_id']=='o5'
    assert [op['action_id'] for op in result['cycles'][0]['operations']]==['p','e']
    assert all('next_observation' not in r and 'observations' not in r for r in result['cycles'])


def test_episode_export_preserves_rejections_and_shared_boundary():
    from emerge_icl.records.export import episode_context
    o0={'observation_id':'o0','step':0};o5={'observation_id':'o5','step':5}
    o10={'observation_id':'o10','step':10}
    records=[operation('p1','prepare',o0,o0,proposal={'version':1}),
        operation('bad','execute',o0,o0,rejected=True),
        operation('p2','prepare',o0,o0,proposal={'version':2}),
        operation('e1','execute',o0,o5),operation('e2','execute',o5,o10)]
    result=episode_context(records)
    first,second=result['cycles']
    assert [r['action_id'] for r in first['operations']]==['p1','bad','p2','e1']
    assert first['result_observation_id']==second['observation_id']=='o5'
    assert set(result['observations'])=={'o0','o5','o10'}


@pytest.mark.parametrize('detail',['summary','transition'])
def test_reference_display_preserves_observation_identity(tmp_path,detail):
    from emerge_icl.context.experience import reference_view
    from emerge_icl.context.schema import ControlContent
    record=dict(record_id='r',source={'kind':'historical_agent','episode_id':'e'},
        observation={'observation_id':'before','step':5},
        next_observation={'observation_id':'after','step':5})
    shown,_=reference_view(record,tmp_path/'record.json',tmp_path,detail=detail)
    assert shown['observation']=={'step':5}
    result=ControlContent().reference(record)
    assert result['cycles'][0]['observation_id']=='reference:e:before'
    assert result['cycles'][0]['operations'][0]['result_observation_id']=='reference:e:after'


def test_episode_export_links_recorded_demonstration_endpoint():
    from emerge_icl.records.export import episode_context
    record=dict(record_id='demo',source={'kind':'official_training_hdf5','episode_id':'e'},
        observation={'observation_id':'before','step':0},
        next_observation={'observation_id':'after','step':15},
        execution={'executed_steps':None,'recorded_steps':15})
    result=episode_context([record])
    assert result['cycles'][0]['result_observation_id']=='reference:e:after'
