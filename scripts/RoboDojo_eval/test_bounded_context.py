"""Behavioral checks for bounded views; no provider or simulator connection."""
import asyncio
import base64
import json
from copy import deepcopy
from io import BytesIO

from PIL import Image

from Emerge.agent.context import ContextBuilder
from Emerge.agent.context_records import packet, reference_view
from Emerge.agent.tools.read_context import ReadContextTool
from Emerge.providers.custom_provider import _responses_input


def picture():
    buffer=BytesIO();Image.new('RGB',(480,360),'gray').save(buffer,format='JPEG')
    return buffer.getvalue()


JPEG=picture()
PART={'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(JPEG).decode()}}
CAMERAS=['cam_left_wrist','cam_high','cam_right_wrist']


def observation(step, before=None):
    return {'task':'build_tower','instruction':'Build a tower using wooden blocks and boards.',
            'task_context':{'requires_arm_return':True},'observation_id':f'o{step}',
            'step':step,'step_limit':1000,'episode':{'done':False,'success':False,'score':None},
            'arms':{},'joints':[0]*14,'vla_preview':None,
            'previous_observation':{'observation_id':f'o{before}'} if before is not None else None,
            'last_action':{'executed_steps':step-before,'proposal':{'unneeded':'metadata'}} if before is not None else None,
            'images':[{'camera':c,'path':f'/unused/{step}/{c}.jpg','preview_size':[480,360]} for c in CAMERAS]}


def exchange(messages, kind, params, value, images=False):
    call=f'c{len(messages)}'
    messages.extend([{'role':'assistant','content':'brief intent','thinking_blocks':[
        {'type':'reasoning','id':'r'+call,'encrypted_content':'opaque'}],
        'tool_calls':[{'id':call,'type':'function','function':{'name':'execute_robot_action',
                    'arguments':json.dumps({'action_type':kind,'parameters':params})}}]},
        {'role':'tool','name':'execute_robot_action','tool_call_id':call,
         'content':value if isinstance(value,str) else 'Result\n'+json.dumps(value)}])
    if images:messages.append({'role':'user','content':[{'type':'text','text':ContextBuilder.OBSERVATION_TAG},
                                                      *deepcopy([PART]*3)]})


def prepare(messages, step):
    exchange(messages,'vla_execute',{'observation_id':f'o{step}','prepare_only':True},
             {'observation_id':f'o{step}','step':step,'prepared_action':{'action_type':'vla_execute'},
              'vla_preview':{'rows':[{'left':[0.123]*11,'right':[0.456]*11} for _ in range(50)],'file':'candidate.json'}})


def execute(messages, step):
    exchange(messages,'vla_execute',{'observation_id':f'o{step}','step':15,
        'review':{'progress':{'current':'grasp white block','done':[],'todo':['stack blocks','return home']},
                  'needed_next':'grasp white block','last_chunk':'progressing','last_chunk_evidence':'visible approach'}},
        observation(step+15,step),images=True)


def image_count(messages):
    return sum(p.get('type')=='image_url' for m in messages if isinstance(m.get('content'),list) for p in m['content'])


def paired(messages):
    calls={c['id'] for m in messages for c in m.get('tool_calls',[])}
    results={m['tool_call_id'] for m in messages if m.get('role')=='tool'}
    return calls==results


def library(path):
    path.mkdir();(path/'records').mkdir();(path/'assets').mkdir()
    images=[]
    for c in CAMERAS:
        n='assets/'+c+'.jpg';(path/n).write_bytes(JPEG);images.append({'camera':c,'path':n,'step':0})
    r={'record_id':'ref-one','source':{'kind':'official_training_hdf5','episode_id':'train-0','task':'build_tower'},
       'observation':{'step':0,'images':images},'proposal':None,'assessment':None,
       'decision':{'representation':'joint_targets','sample':[0]*14},
       'execution':{'recorded_steps':15,'executed_steps':None,'status':None},
       'next_observation':{'step':15,'images':images},'result_assessment':None,'files':[im['path'] for im in images]}
    (path/'records/ref-one.json').write_text(json.dumps(r))
    (path/'index.json').write_text(json.dumps({'records':[{'record_id':'ref-one','record_file':'records/ref-one.json',
        'task':'build_tower','start_step':0,'query_text':'build tower grasp white block'}],'task_aliases':{}}))
    return path


def view(context,messages):
    return context.request_view(messages,tools=[],max_image_turns=None,full_action_results=None,
                                token_budget=220000,image_budget=45)


def test_failure_pair_survives_compaction_and_resume_without_mutating_archive(tmp_path):
    opts={'enabled':True,'compact_at':5000,'token_target':3500}
    c=ContextBuilder(tmp_path,context_view=opts)
    m=[{'role':'system','content':'system'},{'role':'user','content':'original task'}]
    exchange(m,'observe',{},observation(0),images=True);view(c,m)
    execute(m,0);view(c,m)
    assessment={'progress':{'current':'regrasp white block','done':[],'todo':['place block']},
                'last_chunk':'failed','last_chunk_evidence':'The block stayed on the table as fingers lifted.',
                'needed_next':'Change grasp alignment'}
    exchange(m,'vla_execute',{'observation_id':'o15','step':15,'review':assessment},observation(30,15),images=True)
    view(c,m)
    assert c._outcome_evidence['before_observation_id']=='o0'
    assert c._outcome_evidence['after_observation_id']=='o15'
    for step in range(30,180,15):
        execute(m,step);view(c,m)
    original=deepcopy(m);request=view(c,m)
    assert m==original and len(c._working)<len(m)
    assert 'The block stayed on the table' in json.dumps(request)
    keys=c.last_view_stats['image_keys']
    assert any('live:o0:cam_high' in k for k in keys) and any('live:o15:cam_high' in k for k in keys)
    saved=c.save_view(m,len(m)-1);restored=ContextBuilder(tmp_path,context_view=opts)
    restored.resume_view(saved,len(m)-1)
    continued=view(restored,deepcopy(m)+[{'role':'user','content':'continue'}])
    assert restored._outcome_evidence==c._outcome_evidence and paired(continued)
    assert image_count(continued)<=12 and restored.last_view_stats['visual_tokens']<=4000


def test_completion_claim_and_retraction_replace_one_evidence_pair(tmp_path):
    c=ContextBuilder(tmp_path,context_view={'enabled':True})
    m=[{'role':'system','content':'system'},{'role':'user','content':'task'}]
    exchange(m,'observe',{},observation(0),images=True);view(c,m)
    execute(m,0);view(c,m)
    def assessed(step,done,outcome):
        exchange(m,'move_linear',{'observation_id':f'o{step}','steps':5,'left':{'delta_m':[0,0,.01]},
            'review':{'progress':{'current':'phone','done':done,'todo':[]},'last_chunk':outcome,
                      'last_chunk_evidence':'visible phone result','needed_next':'inspect placement'}},
            observation(step+5,step),images=True)
        return view(c,m)
    assessed(15,['phone placed'],'progressing')
    assert c._outcome_evidence['reported_done_after']==['phone placed']
    assert c._outcome_evidence['after_observation_id']=='o15'
    assessed(20,['Phone inside basket'],'progressing')
    assert c._outcome_evidence['after_observation_id']=='o15'
    request=assessed(25,[],'failed')
    assert c._outcome_evidence['reported_done_before']==['Phone inside basket']
    assert c._outcome_evidence['reported_done_after']==[]
    assert c._outcome_evidence['before_observation_id']=='o20'
    assert c._outcome_evidence['after_observation_id']=='o25'
    assert len(c._outcome_evidence['images'])==2 and image_count(request)<=12
    assert json.dumps(request).count('[Recorded physical-action evidence;')==1
    assert not any('Recorded physical-action evidence' in str(x.get('content')) for x in m)


def test_failed_grasp_retains_active_wrist_pair_but_completion_uses_overview(tmp_path):
    c=ContextBuilder(tmp_path,context_view={'enabled':True})
    m=[{'role':'system','content':'system'},{'role':'user','content':'task'}]
    def arms(step):
        return {'left':{'position_m':[step*.001,0,1],'gripper':.4},
                'right':{'position_m':[0,0,1],'gripper':1}}
    def obs(step,before=None):
        value=observation(step,before);value['arms']=arms(step)
        if before is not None:value['previous_observation'].update(arms=arms(before),step=before)
        return value
    exchange(m,'observe',{},obs(0),images=True);view(c,m)
    exchange(m,'vla_execute',{'observation_id':'o0','step':15},obs(15,0),images=True);view(c,m)
    for step,done,outcome,camera in [(15,[],'failed','cam_left_wrist'),(30,['block placed'],'progressing','cam_high')]:
        exchange(m,'vla_execute',{'observation_id':f'o{step}','step':15,'review':{
            'progress':{'current':'block','done':done,'todo':[]},'last_chunk':outcome,
            'last_chunk_evidence':'observed block motion','needed_next':'inspect release'}},obs(step+15,step),images=True)
        view(c,m)
        assert {p['_context_image']['camera'] for p in c._outcome_evidence['images']}=={camera}
        assert c._outcome_evidence['step_interval']==[step-15,step]


def test_reference_precedes_first_proposal_and_remains_for_review(tmp_path):
    c=ContextBuilder(tmp_path/'workspace',context_view={'enabled':True,'reference_root':str(library(tmp_path/'lib'))})
    m=[{'role':'system','content':'system'},{'role':'user','content':'original task'}]
    exchange(m,'observe',{},observation(0),images=True)
    first=view(c,m)
    assert c.last_view_stats['phase']=='proposal' and c.last_view_stats['references']==['ref-one']
    assert '[Recorded reference]' in json.dumps(first)
    prepare(m,0);snapshot=deepcopy(m);second=view(c,m)
    assert c.last_view_stats['phase']=='review' and c.last_view_stats['references']==['ref-one']
    assert image_count(first)==image_count(second)==5 and m==snapshot
    previews=[packet(x.get('content')) for x in second if x.get('role')=='tool']
    assert any(len(((x or {}).get('vla_preview') or {}).get('rows',[]))==50 for x in previews)
    assert paired(second)


def test_read_context_preserves_unknown_outcomes_and_image_limit(tmp_path):
    c=ContextBuilder(tmp_path/'workspace',context_view={'enabled':True,'reference_root':str(library(tmp_path/'lib'))})
    c._task_info={'task':'build_tower'};c._current={'step':0}
    tool=ReadContextTool(c)
    result=asyncio.run(tool.execute(record_id='ref-one',detail='contact',limit=2))
    payload=json.loads(result[0]['text']);r=payload['records'][0]
    assert r['proposal'] is None and r['assessment'] is None and r['result_assessment'] is None
    assert r['execution']['executed_steps'] is None
    assert len([x for x in result if x['type']=='image_url'])<=4
    assert not (tmp_path/'workspace/ACTION.md').exists()
    empty=asyncio.run(tool.execute(query='unrelated coffee cup',detail='summary'))
    assert json.loads(empty[0]['text'])['records']==[]


def test_long_trace_is_bounded_without_destroying_archive(tmp_path):
    c=ContextBuilder(tmp_path,context_view={'enabled':True})
    m=[{'role':'system','content':'system'},{'role':'user','content':'original task'}]
    exchange(m,'observe',{},observation(0),images=True)
    for step in range(0,1500,15):
        view(c,m);prepare(m,step);request=view(c,m)
        assert paired(request) and c.last_view_stats['visual_tokens']<=4000
        assert image_count(request)<=12 and c.last_view_stats['estimated_input_tokens']<=48000
        execute(m,step)
    request=view(c,m)
    assert len(c._working)<len(m) and image_count(m)==303
    assert 'original task' in json.dumps(request)
    assert 'o0' in c.last_view_stats['image_keys'][0] or any('o0:' in k for k in c.last_view_stats['image_keys'])
    assert sum(bool(((packet(x.get('content')) or {}).get('vla_preview') or {}).get('rows')) for x in m if x['role']=='tool')==100
    assert not any('_context' in x for x in request)


def test_zero_step_rejections_keep_pending_candidate_and_pairs(tmp_path):
    c=ContextBuilder(tmp_path,context_view={'enabled':True})
    m=[{'role':'system','content':'system'},{'role':'user','content':'task'}]
    exchange(m,'observe',{},observation(0),images=True);view(c,m);prepare(m,0)
    for _ in range(80):
        exchange(m,'vla_execute',{'step':100},'Error: action rejected, nothing executed')
        request=view(c,m)
    assert paired(request) and c.last_view_stats['phase']=='review'
    assert len(c._working)<20
    assert any(len(((packet(x.get('content')) or {}).get('vla_preview') or {}).get('rows',[]))==50 for x in request if x['role']=='tool')


def test_legacy_working_history_preserves_compaction_cadence_and_resume(tmp_path):
    c=ContextBuilder(tmp_path)
    m=[{'role':'system','content':'system'},{'role':'user','content':'task'}]
    counts=[]
    for i in range(1,18):
        exchange(m,'observe',{},observation(i),images=True);counts.append(image_count(view(c,m)))
    assert counts[14:]==[45,21,24] and image_count(m)==51
    saved=c.save_view(m,len(m)-1)
    restored=ContextBuilder(tmp_path);restored.resume_view(saved,len(m)-1)
    continued=deepcopy(m)+[{'role':'user','content':'continue'}]
    assert image_count(view(restored,continued))==24
    exchange(continued,'observe',{},observation(18),images=True)
    assert image_count(view(restored,continued))==27
    _,wire=_responses_input(view(restored,continued))
    assert sum(x.get('type')=='reasoning' for x in wire)==18


def test_bounded_resume_keeps_candidate_and_selected_reference(tmp_path):
    opts={'enabled':True,'reference_root':str(library(tmp_path/'lib'))}
    c=ContextBuilder(tmp_path/'workspace',context_view=opts)
    m=[{'role':'system','content':'system'},{'role':'user','content':'task'}]
    exchange(m,'observe',{},observation(0),images=True);view(c,m);prepare(m,0);view(c,m)
    saved=c.save_view(m,len(m)-1)
    restored=ContextBuilder(tmp_path/'workspace',context_view=opts);restored.resume_view(saved,len(m)-1)
    request=view(restored,m+[{'role':'user','content':'continue review'}])
    assert restored.last_view_stats['phase']=='review' and restored.last_view_stats['references']==['ref-one']
    assert image_count(request)==5 and paired(request)


def context_exchange(context, messages, **args):
    call=f'read{len(messages)}'
    result=context.read_context(**args)
    content,images=context.split_tool_result(result,call)
    messages.extend([{'role':'assistant','content':None,'tool_calls':[{'id':call,'type':'function',
        'function':{'name':'read_context','arguments':json.dumps(args)}}]},
        {'role':'tool','name':'read_context','tool_call_id':call,'content':content}])
    if images:context.add_observation_images(messages,images)


def test_explicit_summary_and_contact_are_not_repeated_in_overlay(tmp_path):
    c=ContextBuilder(tmp_path/'workspace',context_view={'enabled':True,'reference_root':str(library(tmp_path/'lib'))})
    m=[{'role':'system','content':'system'},{'role':'user','content':'task'}]
    exchange(m,'observe',{},observation(0),images=True);view(c,m)
    context_exchange(c,m,record_id='ref-one',detail='summary')
    request=view(c,m)
    assert image_count(request)==3 and '[Recorded reference]' not in json.dumps(request)
    context_exchange(c,m,record_id='ref-one',detail='contact')
    request=view(c,m)
    assert image_count(request)==7 and paired(request)
    readers=[packet(x['content']) for x in request if x.get('name')=='read_context']
    assert sum(not r.get('archived') for x in readers for r in x['records'])==1
    prepare(m,0);again=view(c,m)
    assert image_count(again)==7 and paired(again)


def test_reference_replacement_limits_active_blocks(tmp_path):
    root=library(tmp_path/'lib');index=json.loads((root/'index.json').read_text())
    original=json.loads((root/'records/ref-one.json').read_text())
    for n in ['two','three']:
        record=deepcopy(original);record['record_id']='ref-'+n
        (root/f'records/ref-{n}.json').write_text(json.dumps(record))
        index['records'].append({**index['records'][0],'record_id':'ref-'+n,'record_file':f'records/ref-{n}.json'})
    (root/'index.json').write_text(json.dumps(index))
    c=ContextBuilder(tmp_path/'workspace',context_view={'enabled':True,'reference_root':str(root)})
    m=[{'role':'system','content':'system'},{'role':'user','content':'task'}]
    exchange(m,'observe',{},observation(0),images=True);view(c,m)
    for rid in ['ref-one','ref-two','ref-three']:
        context_exchange(c,m,record_id=rid);request=view(c,m)
    readers=[packet(x['content']) for x in request if x.get('name')=='read_context']
    assert sum(not r.get('archived') for x in readers for r in x['records'])==2
    assert len(c.last_view_stats['references'])==2 and paired(request)


def test_live_record_uses_later_assessment_and_deduplicates_images(tmp_path):
    c=ContextBuilder(tmp_path,context_view={'enabled':True})
    before,after=observation(0),observation(15,0)
    for obs in [before,after]:
        for im in obs['images']:
            path=tmp_path/f"{obs['step']}-{im['camera']}.jpg";path.write_bytes(JPEG);im['path']=str(path)
    rows=[{'action_id':'executed','operation':'execute','observation':before,'next_observation':after,
           'execution':{'executed_steps':15},'assessment':None,'result_assessment':None},
          {'action_id':'next','operation':'prepare','observation':after,
           'assessment':{'last_chunk':'progressing','last_chunk_evidence':'block lifted'}}]
    (tmp_path/'artifacts').mkdir();(tmp_path/'artifacts/interactions.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
    m=[{'role':'system','content':'system'},{'role':'user','content':'task'}]
    exchange(m,'observe',{},before,images=True);view(c,m)
    exchange(m,'vla_execute',{'step':15},after,images=True);view(c,m)
    context_exchange(c,m,record_id='live:executed');request=view(c,m)
    record=next(packet(x['content'])['records'][0] for x in request if x.get('name')=='read_context')
    assert record['result_assessment']['observation_id']=='o15'
    assert record['result_assessment']['outcome']=='progressing' and image_count(request)==6
    assert len(c.last_view_stats['image_keys'])==len(set(c.last_view_stats['image_keys']))
    assert rows[0]['result_assessment'] is None


def test_usage_keeps_missing_cache_unknown_and_reasoning_in_output():
    from types import SimpleNamespace

    from Emerge.providers.custom_provider import CustomProvider
    class Usage:
        def __init__(self, data):self.data=data
        def model_dump(self, **kwargs):return self.data
    class Replies:
        async def create(self, **kwargs):
            class Stream:
                async def __aiter__(self):
                    yield SimpleNamespace(type='response.completed',response=SimpleNamespace(output=[],status='completed',usage=Usage(data)))
                async def close(self):pass
            return Stream()
    provider=object.__new__(CustomProvider)
    provider.default_model='gpt-6-astra';provider._session_key='test'
    provider.request_observer=None;provider._client=SimpleNamespace(responses=Replies())
    data={'input_tokens':100,'output_tokens':20,'total_tokens':120,
          'output_tokens_details':{'reasoning_tokens':15}}
    response=asyncio.run(provider._respond([],None,None,32000,'xhigh',None))
    assert response.usage=={'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}
    assert response.usage_details['output_tokens_details']['reasoning_tokens']==15
    data={**data,'input_tokens_details':{'cached_tokens':50}}
    response=asyncio.run(provider._respond([],None,None,32000,'xhigh',None))
    assert response.usage['cached_tokens']==50 and response.usage['total_tokens']==120


def test_supervision_reference_exposes_judgment_and_local_result(tmp_path):
    root=library(tmp_path/'lib');record=json.loads((root/'records/ref-one.json').read_text())
    record.update(source={'kind':'historical_agent','episode_id':'failed-episode','task':'build_tower',
        'native_episode':{'success':False}},analysis={'text':'The block slipped while lifting.'},
        assessment={'last_chunk':'failed','last_chunk_evidence':'Block remained on table.',
                    'needed_next':'Center fingers before closing.','action_next':'Transport without the block.',
                    'action_fit':'off_track','action_fit_evidence':'No grasp was established.'},
        decision={'action_type':'move_linear','parameters':{'steps':5,'left':{'delta_m':[0.02,0,0],'gripper':'open'}},
                  'reasoning':'Align open fingers with the visible block.'},
        result_assessment={'reported_by':'source_agent','outcome':'recovered','evidence':'Fingers now straddle block; grasp is pending.'})
    # Materialize fixture assets like the normal reader.
    import shutil
    workspace=tmp_path/'workspace';shutil.copytree(root,workspace/'references')
    shown,images=reference_view(record,workspace/'references/records/ref-one.json',workspace)
    assert shown['analysis']=='The block slipped while lifting.'
    assert shown['assessment']['action_fit']=='off_track'
    assert shown['decision']['reasoning']=='Align open fingers with the visible block.'
    assert shown['source']['native_episode']['success'] is False
    assert shown['result_assessment']['outcome']=='recovered' and len(images)==2
    assert 'joints' not in shown['observation']


def test_failed_episode_can_supply_the_best_local_supervision_example():
    from Emerge.agent.context_records import select_records
    index={'records':[
        {'record_id':'a-success','task':'build_tower','query_text':'align fingers after slip',
         'episode_success':True,'has_assessment':True,'outcome':None},
        {'record_id':'b-recovery','task':'build_tower','query_text':'align fingers after slip',
         'episode_success':False,'has_assessment':True,'outcome':'recovered'},
        {'record_id':'c-unrelated','task':'build_tower','query_text':'place board on tower',
         'episode_success':True,'has_assessment':True,'outcome':'progressing'},
    ]}
    selected=select_records(index,'build_tower','align fingers after slip')
    assert selected[0]['record_id']=='b-recovery'


def test_generic_query_does_not_force_an_example():
    from Emerge.agent.context_records import select_records
    index = {'records': [
        {'record_id': 'a', 'task': 'build_tower', 'query_text': 'block slipped during lift'},
        {'record_id': 'b', 'task': 'build_tower', 'query_text': 'block supported on board'},
        {'record_id': 'c', 'task': 'build_tower', 'query_text': 'block released near target'},
    ]}
    assert select_records(index, 'build_tower', 'continue current block task') == []
    assert select_records(index, 'build_tower', 'block slipped')[0]['record_id'] == 'a'


def test_reference_is_selected_once_per_observation_and_appended_after_history(tmp_path):
    c = ContextBuilder(tmp_path/'workspace', context_view={'enabled': True, 'reference_root': str(library(tmp_path/'lib'))})
    messages = [{'role': 'system', 'content': 'system'}, {'role': 'user', 'content': 'task'}]
    exchange(messages, 'observe', {}, observation(0), images=True)
    first = view(c, messages)
    selected = c.last_view_stats['references'][:]
    c._review = {'progress': {'current': 'unrelated coffee cup'}}
    prepare(messages, 0)
    second = view(c, messages)
    assert c.last_view_stats['references'] == selected == ['ref-one']
    assert '[Recorded reference]' in json.dumps(second[-1])
    assert '[Current task state' not in json.dumps(second)
    assert first[:3] == second[:3]


def test_empty_image_region_reads_the_whole_image(tmp_path):
    from Emerge.agent.tools.filesystem import ReadFileTool
    path = tmp_path/'view.jpg'; path.write_bytes(JPEG)
    result = asyncio.run(ReadFileTool(workspace=tmp_path).execute('view.jpg', region=[]))
    assert isinstance(result, list) and result[1]['type'] == 'image_url'


def test_reference_index_can_reuse_immutable_records_without_writable_directory_links(tmp_path):
    old = library(tmp_path/'old')
    new = tmp_path/'new'; new.mkdir()
    index = json.loads((old/'index.json').read_text())
    index['records'][0]['record_file'] = str(old/'records/ref-one.json')
    (new/'index.json').write_text(json.dumps(index))
    c = ContextBuilder(tmp_path/'workspace', context_view={'enabled':True,'reference_root':str(new)})
    c._task_info = {'task':'build_tower'}
    result = c.read_context(record_id='ref-one')
    assert len(result) == 3
    assert (tmp_path/'workspace/references/records/ref-one.json').is_file()
    assert not (new/'records').exists()


def test_candidate_overlay_replaces_head_only_and_restores_raw_after_execution(tmp_path):
    builder = ContextBuilder(tmp_path, context_view={'enabled': True})
    messages = [{'role':'system','content':'system'}, {'role':'user','content':'task'}]
    exchange(messages,'observe',{},observation(0),images=True)
    builder.request_view(messages)
    prepare(messages,0)
    overlay = deepcopy(PART)
    overlay['_context_image'] = dict(kind='candidate',observation_id='o0',camera='cam_high',
                                    key='candidate:o0:one',path='one.jpg',size=[480,360])
    messages.append({'role':'user','content':[{'type':'text','text':ContextBuilder.OBSERVATION_TAG},overlay]})
    archive = deepcopy(messages)
    view = builder.request_view(messages)
    keys = [k.removesuffix(':480x360:auto') for k in builder.last_view_stats['image_keys']]
    assert 'candidate:o0:one' in keys and 'live:o0:cam_high' not in keys
    assert 'live:o0:cam_left_wrist' in keys and 'live:o0:cam_right_wrist' in keys
    assert image_count(view) == 3 and messages == archive and paired(view)
    # Persist the bounded working view while supervision is pending.
    saved = builder.save_view(messages, len(messages)-1)
    resumed = ContextBuilder(tmp_path, context_view={'enabled':True})
    resumed.resume_view(saved, len(messages)-1)
    resumed.request_view(messages)
    assert [k.removesuffix(':480x360:auto') for k in resumed.last_view_stats['image_keys']] == keys
    execute(messages,0)
    resumed.request_view(messages)
    keys = [k.removesuffix(':480x360:auto') for k in resumed.last_view_stats['image_keys']]
    assert 'candidate:o0:one' not in keys and 'live:o0:cam_high' in keys
    assert 'live:o15:cam_high' in keys and resumed.last_view_stats['phase']=='proposal'

    # After two physical blocks the first frame becomes a long-lived scene anchor.
    # That anchor must retain RGB, never the first prepared trajectory overlay.
    prepare(messages,15)
    second = deepcopy(overlay)
    second['_context_image'].update(observation_id='o15',key='candidate:o15:two',path='two.jpg')
    messages.append({'role':'user','content':[{'type':'text','text':ContextBuilder.OBSERVATION_TAG},second]})
    resumed.request_view(messages)
    execute(messages,15)
    view = resumed.request_view(messages)
    keys = resumed.last_view_stats['image_keys']
    assert not any(k.startswith('candidate:') for k in keys)
    assert any(k.startswith('live:o0:cam_high:') for k in keys)
    assert any(k.startswith('live:o30:cam_high:') for k in keys) and paired(view)
    saved = resumed.save_view(messages,len(messages)-1)
    restored = ContextBuilder(tmp_path,context_view={'enabled':True})
    restored.resume_view(saved,len(messages)-1)
    restored.request_view(messages)
    assert restored.last_view_stats['image_keys'] == keys


def test_reference_keeps_later_drop_without_adding_images(tmp_path):
    from Emerge.utils.interactions import link_result_assessments
    records=[]
    for i in range(5):
        frames=[]
        for n in (i,i+1):
            name=f'assets/f{n}.jpg';p=tmp_path/'references'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(JPEG)
            frames.append({'observation_id':f'o{n}','step':n*5,'images':[{'camera':'cam_high','path':name}]})
        records.append({'record_id':f'r{i}','action_id':f'a{i}','source':{'kind':'historical_agent','episode_id':'dev-one'},
            'operation':'execute','observation':frames[0],'next_observation':frames[1],
            'execution':{'executed_steps':5},'assessment':{'last_chunk':'failed' if i==4 else 'progressing',
            'last_chunk_evidence':'Object dropped during transfer' if i==4 else 'Object briefly lifted'},'decision':{}})
    linked=link_result_assessments(records)
    first=linked[0];later=first['result_assessment']['follow_up']
    assert first['result_assessment']['outcome']=='progressing'
    assert later['outcome']=='failed' and later['observation']['step']==20
    view,images=reference_view(first,tmp_path/'references/records/r0.json',tmp_path)
    assert len(images)==2 and [p['_context_image']['frame_step'] for p in images]==[0,20]
    assert view['displayed_observation_steps']==[0,20]
    assert 'images' not in view['result_assessment']['follow_up']['observation']
    assert records[0].get('result_assessment') is None
