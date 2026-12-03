"""A saved control cycle joins real operations and the corresponding Agent calls."""
import json

from Emerge.providers.base import LLMResponse
from emerge_icl.context.archive import ModelInputArchive, load_model_input, load_model_output
from emerge_icl.records.export import saved_episode
from emerge_icl.records.store import EpisodeStore, cycle_directory
from scripts.RoboDojo_eval.test_episode_archive import operation


def test_cycle_opens_proposal_review_and_execution_together(tmp_path,monkeypatch):
    before={'observation_id':'o241','step':241};after={'observation_id':'o246','step':246}
    store=EpisodeStore(tmp_path);archive=ModelInputArchive(tmp_path)
    store.append(operation('observe','observe',before,before))
    first=[{'role':'user','content':'current O241'}]
    selection={'observation_id':'o241','phase':'proposal','retained_cycles':[],'references':['source-one']}
    proposal=archive.save(run_id='z-first',iteration=1,model='test',messages=first,tools=[],selection=selection)
    assert load_model_output(proposal) is None
    archive.save_output(proposal,LLMResponse(content='prepare candidate'))
    store.append(operation('prepare','prepare',before,before,proposal={'origin':'vla','preview':{'kind':'path'}}))
    second=first+[{'role':'tool','content':'candidate and preview'}]
    review=archive.save(run_id='a-continuation',iteration=1,model='test',messages=second,tools=[],selection={**selection,'phase':'review'})
    archive.save_output(review,LLMResponse(content='execute 5 steps'))
    store.append(operation('execute','execute',before,after))
    directory=cycle_directory(store.root,'o241')
    index=json.loads((directory/'cycle.json').read_text())
    assert [op['action_id'] for op in index['raw_operations']]==['observe','prepare','execute']
    assert index['step_interval']==[241,246] and index['state']=='executed'
    assert proposal.parent==directory/'agent_calls/z-first'
    assert review.parent==directory/'agent_calls/a-continuation'
    assert not (tmp_path/'artifacts/model_inputs').exists()
    assert not (tmp_path/'artifacts/episode').exists()
    assert not list(store.root.rglob('*.output.json'))
    cycle=saved_episode(tmp_path,step=241)['cycles'][0]
    assert [op['action_id'] for op in cycle['raw_operations']]==['observe','prepare','execute']
    assert [call['phase'] for call in cycle['agent_calls']]==['proposal','review']
    assert cycle['agent_calls'][0]['raw_messages']==first
    assert cycle['agent_calls'][1]['raw_messages']==second
    assert cycle['agent_calls'][1]['output']['text']=='execute 5 steps'
    assert cycle['agent_calls'][0]['input']['selection']['references']==['source-one']
    store.append(operation('prepare-next','prepare',after,after,proposal={'origin':'vla'}))
    following=json.loads((cycle_directory(store.root,'o246')/'cycle.json').read_text())
    assert index['result_observation_ref']==following['observation_ref']
    from scripts.inspect_episode import main
    output=tmp_path/'cycle.json'
    monkeypatch.setattr('sys.argv',['inspect_episode','--raw','--workspace',str(tmp_path),'--step','241','--output',str(output)])
    main()
    assert json.loads(output.read_text())['cycles'][0]['agent_calls'][1]['output']['text']=='execute 5 steps'


def test_first_call_is_not_assigned_a_fictional_observation(tmp_path):
    archive=ModelInputArchive(tmp_path)
    path=archive.save(run_id='run',iteration=1,model='test',messages=[],tools=[],selection={'phase':'proposal'})
    call=json.loads(path.read_text())
    assert call['control_cycle_id'] is None
    assert path==archive.root/'initial_calls/run/0001.json'
    assert saved_episode(tmp_path)['initial_calls'][0]['file']==str(path)


def test_legacy_input_and_output_stay_readable_and_unchanged(tmp_path):
    root=tmp_path/'artifacts/model_inputs';directory=root/'requests/old';directory.mkdir(parents=True)
    (root/'objects').mkdir()
    (root/'objects/message.json').write_text(json.dumps({'role':'user','content':'old request'}))
    (root/'objects/tools.json').write_text('[]')
    path=directory/'0001.json'
    path.write_text(json.dumps({'schema_version':'Emerge.model_input.v1','model':'old',
        'messages':['objects/message.json'],'tools_ref':'objects/tools.json','selection':{}}))
    output=path.with_suffix('.output.json');output.write_text(json.dumps({'response':{'content':'old output'}}))
    original=(path.read_bytes(),output.read_bytes())
    assert load_model_input(path)['messages'][0]['content']=='old request'
    assert load_model_output(path)['content']=='old output'
    archive=ModelInputArchive(tmp_path)
    current=archive.save(run_id='new',iteration=1,model='test',messages=[],tools=[],selection={'observation_id':'o0'})
    archive.save_output(current,LLMResponse(content='new output'))
    assert original==(path.read_bytes(),output.read_bytes())


def test_existing_episode_ledger_can_be_read_before_new_cycle_files(tmp_path):
    import shutil

    from emerge_icl.records.store import read_operations
    staging=EpisodeStore(tmp_path/'staging')
    before={'observation_id':'o0','step':0};after={'observation_id':'o5','step':5}
    staging.append(operation('old','execute',before,after))
    event=json.loads(next(staging.root.glob('cycles/*/cycle.json')).read_text())['raw_operations'][0]
    workspace=tmp_path/'workspace';legacy=workspace/'artifacts/episode';legacy.mkdir(parents=True)
    for folder in ('observations','candidates','previews'):
        if (staging.root/folder).exists():shutil.copytree(staging.root/folder,legacy/folder)
    ledger=legacy/'operations.jsonl';ledger.write_text(json.dumps(event)+'\n')
    original=ledger.read_bytes()
    EpisodeStore(workspace).append(operation('new','execute',after,{'observation_id':'o10','step':10}))
    assert [row['action_id'] for row in read_operations(workspace/'artifacts')]==['old','new']
    assert ledger.read_bytes()==original
