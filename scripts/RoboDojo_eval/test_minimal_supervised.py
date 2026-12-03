"""Behavioral parity and two-decision protocol tests; no model or simulator service."""
import asyncio
import json
import types
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from Emerge.agent.context import ContextBuilder
from Emerge.agent.loop import AgentLoop
from Emerge.agent.skills import SkillsLoader
from Emerge.agent.tools.embodied import EmbodiedActionTool
from Emerge.providers.base import LLMResponse, ToolCallRequest
from Emerge.providers.custom_provider import _responses_input
from Emerge.session.manager import SessionManager
from emerge_icl.control.robodojo import RoboDojoActionController as IsaacActionController
from emerge_icl.policies.robodojo import RoboDojoVLAExecutor as IsaacVLAExecutor
from emerge_icl.records.store import read_operations
from robot.controller import _append_operation
from scripts.RoboDojo_eval.test_robodojo_isaac import FakeEnv, review

ROOT = Path(__file__).resolve().parents[2]
BASELINE_ACTIONS = ROOT / 'tests/fixtures/evaluated_robodojo/isaac_actions.py'


def setup(path, supervision=True):
    path.mkdir(exist_ok=True)
    env = FakeEnv(path, step_limit=200)
    c = IsaacActionController(env, vla_executor=IsaacVLAExecutor(env), supervision=supervision)
    c.start()
    return env, c


def prepare(c, kind='vla_execute', **params):
    return c.execute(kind, dict(params, prepare_only=True, observation_id=c.observation_id))


def execute(c, kind='vla_execute', **params):
    params.setdefault('review', review('not_started' if c._environment.step_id == 0 else 'progressing'))
    if type(c).__module__ == 'baseline_actions':
        params['review']={({'action_next':'vla_next','action_fit':'vla_fit','action_fit_evidence':'vla_fit_evidence'}.get(k,k)):v for k,v in params['review'].items()}
    return c.execute(kind, dict(params, observation_id=c.observation_id))


def test_prepare_has_no_motion_or_repeat_inference(tmp_path):
    env, c = setup(tmp_path)
    assert env.policy_client.inferences == 0
    assert 'Prepare a candidate' in execute(c, step=15)
    oid = c.observation_id
    result = prepare(c, step=1)
    assert len(EmbodiedActionTool._attach_images(result)) == 2  # one derived head view
    assert len(json.loads(result.split('\n', 1)[1])['vla_preview']['rows']) == 50
    assert json.loads(result.split('\n', 1)[1])['vla_preview']['gripper_events']['right'] == ['close@1']
    prepare(c)
    assert env.step_id == 0 and c.observation_id == oid and env.policy_client.inferences == 1
    execute(c, step=12)  # the proposed step=1 never limits the supervisor
    assert env.step_id == 12 and env.policy_client.inferences == 1
    assert c.observation()['prepared_action'] is None
    last = deepcopy(c.observation()['last_action'])
    prepare(c)
    assert env.policy_client.inferences == 2 and c.observation()['last_action'] == last


def test_supervisor_directly_changes_to_geometry_or_adjust(tmp_path):
    env, c = setup(tmp_path)
    prepare(c)
    execute(c, step=2)
    prepare(c)
    result = execute(c, 'move_linear', steps=3, left={'delta_m':[0,0,.02]}, review=review(fit='off_track'))
    assert result.startswith('Arms moved') and env.sources[-3:] == ['correction']*3
    prepare(c)
    execute(c, step=2, adjust={'left':{'delta_m':[.01,0,0]}}, review=review('failed'))
    assert env.sources[-2:] == ['vla_adjust']*2


def test_supervision_off_uses_the_same_executors_in_one_decision(tmp_path):
    env, c = setup(tmp_path/'off', False)
    c.execute('vla_execute', {'observation_id':c.observation_id,'step':3})
    c.execute('move_linear', {'observation_id':c.observation_id,'steps':2,'left':{'delta_m':[0,0,.01]}})
    assert env.sources == ['vla']*3+['correction']*2


@pytest.mark.parametrize('kind,params',[
    ('vla_execute',{'step':5}),
    ('vla_execute',{'step':3,'adjust':{'left':{'delta_m':[.01,0,.02]}}}),
    ('move_linear',{'steps':3,'left':{'delta_m':[.01,.01,0]}}),
    ('move_to_pose',{'steps':2,'right':{'position_m':[.1,.2,.93]}}),
    ('set_gripper',{'steps':2,'left':'close'}),
])
def test_commands_match_completed_robodojo_evaluation(tmp_path, kind, params):
    text = BASELINE_ACTIONS.read_text(encoding='utf-8')
    module = types.ModuleType('baseline_actions');exec(compile(text,'baseline_actions.py','exec'),module.__dict__)
    old_env = FakeEnv(tmp_path/'old',step_limit=200);old_env.workspace.mkdir()
    old = module.IsaacActionController(old_env,vla_executor=IsaacVLAExecutor(old_env));old.start()
    new_env,new = setup(tmp_path/'new')
    for ctl in (old,new):
        prepare(ctl)
        execute(ctl,step=1)
    for ctl in (old,new):prepare(ctl)
    for ctl in (old,new):execute(ctl,kind,**params,review=review('failed'))
    assert old_env.sources == new_env.sources
    assert np.array_equal(np.load(old_env.observation_dir/'executed.npz')['actions'],np.load(new_env.observation_dir/'executed.npz')['actions'])
    def values(env):return [{a:{k:np.asarray(v).tolist() for k,v in p.items()} for a,p in target.items()} for target in env.targets]
    assert values(old_env) == values(new_env)


def test_cancel_and_ready(tmp_path):
    env,c=setup(tmp_path)
    assert env._ready
    prepare(c)
    result=c.execute('vla_execute',dict(observation_id=c.observation_id,step=15,review=review('not_started')),cancel_check=lambda:'test stop')
    assert result.startswith('Interrupted:') and env.step_id == 1
    assert c.observation()['prepared_action'] is None


def test_archive_distinguishes_prepare_reject_execute(tmp_path):
    env,c=setup(tmp_path)
    def call(kind,params):
        before=c.observation();result=c.execute(kind,params)
        _append_operation(tmp_path,{'id':str(len(list(tmp_path.glob('obs*'))))+str(params),'action_type':kind,'parameters':params},before,c.observation(),result,1)
    call('vla_execute',dict(observation_id=c.observation_id,prepare_only=True))
    call('vla_execute',dict(observation_id='stale',step=1,review=review('not_started')))
    call('vla_execute',dict(observation_id=c.observation_id,step=3,review=review('not_started')))
    rows=read_operations(tmp_path/'artifacts')
    assert [x['execution']['executed_steps'] for x in rows] == [0,0,3]
    assert rows[-1]['proposal']['action_type']=='vla_execute'
    assert rows[-1]['next_observation']['step']==3
    assert rows[-1]['assessment']['last_chunk']=='not_started'


def dialogue(n=12):
    messages=[{'role':'system','content':'system'},{'role':'user','content':'original task'}]
    for i in range(n):
        messages += [{'role':'assistant','content':'x'*2200,'thinking_blocks':[{'type':'reasoning','id':f'rs{i}','encrypted_content':'opaque'}],
                      'tool_calls':[{'id':f'c{i}','type':'function','function':{'name':'execute_robot_action','arguments':'{}'}}]},
                     {'role':'tool','tool_call_id':f'c{i}','name':'execute_robot_action','content':'done\n{}'},
                     {'role':'user','content':[{'type':'text','text':ContextBuilder.OBSERVATION_TAG},{'type':'image_url','image_url':{'url':f'data:image/jpeg;base64,frame{i}'}}]}]
    return messages


def test_bounded_request_keeps_task_and_complete_recent_pairs():
    archive=dialogue();request=deepcopy(archive)
    ContextBuilder.compact_history(request,max_image_turns=None,full_action_results=None,token_budget=8000,image_budget=45)
    assert request[:2]==archive[:2] and len(archive)==38
    assistants=[m for m in request if m['role']=='assistant'];outputs={m['tool_call_id'] for m in request if m['role']=='tool'}
    assert len(assistants)>=4 and {m['tool_calls'][0]['id'] for m in assistants}==outputs
    assert {f'c{i}' for i in range(8,12)} <= outputs
    assert ContextBuilder.estimate_tokens(request)<=8000


def test_responses_resume_preserves_images_reasoning_and_full_tool_result(tmp_path):
    manager=SessionManager(tmp_path);session=manager.get_or_create('cli:test')
    loop=AgentLoop.__new__(AgentLoop);loop.context=ContextBuilder(tmp_path);loop.history_token_budget=220000;loop.run_id=None
    messages=dialogue(2);messages[3]['content']='x'*20000
    loop._save_turn(session,messages,0);manager.save(session)
    loaded=SessionManager(tmp_path).get_or_create('cli:test').get_history(max_messages=0)
    assert next(m for m in loaded if m['role']=='assistant')['thinking_blocks']==messages[2]['thinking_blocks']
    assert next(m for m in loaded if m['role']=='tool')['content']==messages[3]['content']
    assert next(m for m in loaded if isinstance(m.get('content'),list))['content']==messages[4]['content']
    _,wire=_responses_input(loaded)
    assert sum(x.get('type')=='reasoning' for x in wire)==2
    assert sum(p.get('type')=='input_image' for x in wire for p in x.get('content',[]) if isinstance(p,dict))==2


def test_request_compaction_never_mutates_archive_and_preparation_requires_next_decision(tmp_path):
    class Provider:
        async def chat_with_retry(self,**kwargs):
            self.request=deepcopy(kwargs['messages'])
            return LLMResponse(content=None,tool_calls=[ToolCallRequest(id='p',name='execute_robot_action',arguments={'action_type':'vla_execute','parameters':{'prepare_only':True}}),ToolCallRequest(id='e',name='execute_robot_action',arguments={'action_type':'vla_execute','parameters':{'step':3}})])
    class Tools:
        def __init__(self):self.calls=[]
        def get_definitions(self):return []
        def get(self,name):return None
        async def execute(self,name,args):self.calls.append(args);return 'Candidate prepared; no physical step.'
    loop=AgentLoop.__new__(AgentLoop);loop.context=ContextBuilder(tmp_path);loop.provider=Provider();loop.tools=Tools();loop.max_iterations=1;loop.model='test';loop.stream_output=False
    loop.max_image_turns=None;loop.full_action_results=None;loop.history_token_budget=8000;loop.history_image_budget=45;loop.last_run_info={'usage':{}};loop._emit=lambda *args:None;loop.run_id='test'
    history=dialogue();original=deepcopy(history);asyncio.run(loop._run_agent_loop(history))
    assert history[:len(original)]==original and len(loop.provider.request)<len(original)
    assert len(loop.tools.calls)==1 and loop.tools.calls[0]['parameters']['prepare_only']
    assert any(m.get('role')=='tool' and 'new model decision' in m.get('content','') for m in history)


def test_skill_order_is_configured(tmp_path):
    loader=SkillsLoader(tmp_path,allowed=['vla-correction','vla-supervision'])
    assert loader.get_always_skills()==['vla-correction','vla-supervision']


def test_partial_error_does_not_reuse_previous_feedback(tmp_path):
    env,c=setup(tmp_path);prepare(c);execute(c,step=1)
    before=c.observation();env.step(None,source='correction');after=c.observation()
    _append_operation(tmp_path,{'id':'partial','action_type':'move_linear','parameters':{}},before,after,'Error: stopped during execution',1)
    record=read_operations(tmp_path/'artifacts')[-1]
    assert record['execution']['executed_steps']==1
    assert record['execution']['record'] is None and record['execution']['feedback'] is None
    assert record['next_observation'] is None


def test_cancelled_queue_operation_is_archived_without_motion(tmp_path, monkeypatch):
    import robot.controller as controller
    from Emerge.utils.action_queue import update_action_document
    env,c=setup(tmp_path)
    path=tmp_path/'ACTION.md'
    _,ident=EmbodiedActionTool._accept_action('vla_execute',{'observation_id':c.observation_id,'prepare_only':True},path)
    update_action_document(path,lambda doc:doc['actions'][0].update(cancel_requested=True))
    monkeypatch.setattr(controller,'_publish_runtime_state',lambda *a:None)
    driver=SimpleNamespace(get_observation_snapshot=c.observation)
    controller._poll_once(driver,path,tmp_path/'ROBOT_STATE.md')
    row=read_operations(tmp_path/'artifacts')[0]
    assert row['action_id']==ident and row['execution']['status']=='cancelled'
    assert row['execution']['executed_steps']==0 and env.policy_client.inferences==0


def test_runtime_factory_keeps_auxiliary_tools_without_generated_memory(tmp_path):
    from Emerge.config.schema import Config
    from Emerge.runtime.service import build_agent
    profile=json.loads((ROOT/'configs/robodojo/agent.json').read_text())
    profile['agents']['defaults']['workspace']=str(tmp_path)
    profile['providers']['custom'].update(apiKey='unused',apiBase='http://127.0.0.1:1/v1')
    agent=build_agent(Config.model_validate(profile))
    assert agent.memory_consolidation is False
    assert all(agent.tools.get(n) is not None for n in ['execute_robot_action','read_file','write_file','exec'])
    asyncio.run(agent.aclose())


@pytest.mark.parametrize('outcome', ['failed', 'progressing'])
@pytest.mark.parametrize('legacy_vla_fields', [False, True])
def test_geometry_candidate_is_reviewed_without_requesting_vla(tmp_path, outcome, legacy_vla_fields):
    env, c = setup(tmp_path)
    prepare(c); execute(c, step=1)
    params = {'steps': 5, 'right': {'delta_m': [-0.002, 0.025, -0.02], 'gripper': 'close'}}
    prepare(c, 'move_linear', **params)
    assessment = review(outcome, fit='off_track')
    if not legacy_vla_fields:
        for key in ['action_next', 'action_fit', 'action_fit_evidence']:
            assessment.pop(key)
    result = execute(c, 'move_linear', **params, review=assessment)
    assert result.startswith('Failed:') == (not legacy_vla_fields)
    assert env.step_id == (6 if legacy_vla_fields else 1)
    assert env.policy_client.inferences == 1


def test_cached_vla_survives_a_geometric_proposal_for_the_same_observation(tmp_path):
    env, c = setup(tmp_path)
    prepare(c)
    chunk = c._vla.chunk.copy()
    prepare(c, 'move_linear', left={'delta_m': [0.01, 0, 0]})
    execute(c, step=3)
    assert env.policy_client.inferences == 1
    assert np.array_equal(np.load(env.observation_dir/'executed.npz')['actions'], chunk[:3])


def test_action_rationale_survives_queue_normalization_and_archive(tmp_path):
    from Emerge.utils.action_queue import normalize_action_document, parse_action_markdown
    env, c = setup(tmp_path)
    params = dict(observation_id=c.observation_id, prepare_only=True)
    EmbodiedActionTool._accept_action('vla_execute', params, tmp_path/'ACTION.md', 'Inspect the grasp before moving.')
    action = normalize_action_document(parse_action_markdown((tmp_path/'ACTION.md').read_text()))['actions'][0]
    before = c.observation()
    result = c.execute(action['action_type'], action['parameters'])
    _append_operation(tmp_path, action, before, c.observation(), result, 1)
    row = read_operations(tmp_path/'artifacts')[0]
    assert row['request']['reasoning'] == 'Inspect the grasp before moving.'
    assert row['decision'] is None
    assert row['execution']['executed_steps'] == 0


def test_native_invalid_result_is_separate_from_policy_failure(tmp_path):
    from scripts.RoboDojo_eval.eval_robodojo_agent import _summarize
    rows = {'ok': dict(task='task', complete=True, success=True, score=1),
            'failed': dict(task='task', complete=True, success=False, score=.25),
            'invalid': dict(task='task', complete=False, unstable=True, success=False, score=0),
            'infra': dict(task='task', complete=False, success=False, score=None)}
    result = _summarize(tmp_path, rows)
    assert result['episodes'] == 2 and result['invalid'] == result['incomplete'] == 1
    assert result['success_rate'] == .5 and result['mean_score'] == 62.5


def test_native_invalid_state_stops_before_starting_the_agent(tmp_path, monkeypatch):
    from scripts.RoboDojo_eval import eval_robodojo_agent as evaluation
    args = evaluation._build_parser().parse_args(['--output-dir', str(tmp_path)])
    args.pi05_per_episode = False
    args.robodojo_commit = 'test-native'
    status = dict(ready=True, done=False, unstable=True, success=False, score=None,
                  action_steps=423, max_action_steps=1600, instruction='imitate', steps_by_source={})
    monkeypatch.setattr(evaluation, '_read_status', lambda _: status)
    monkeypatch.setattr(evaluation, '_prepare_workspace', lambda *a: None)
    monkeypatch.setattr(evaluation, '_track_process', lambda *a: None)
    monkeypatch.setattr(evaluation, '_terminate_tracked_process', lambda *a: None)
    monkeypatch.setattr(evaluation.subprocess, 'Popen', lambda *a, **kw: SimpleNamespace(pid=0))
    monkeypatch.setattr(evaluation.subprocess, 'run', lambda *a, **kw: SimpleNamespace(stdout='test-revision'))
    def no_agent(**kwargs):
        raise AssertionError('An invalid native sample must not start model work')
    monkeypatch.setattr(evaluation, '_start_agent', no_agent)
    case = dict(case_id='invalid', task='imitate_sorting_sequence', runtime_task='imitate_sorting_sequence',
                layout_id=8, eval_seed=0, layout_sha256='layout')
    result = evaluation._run_case(case, args=args, sim_gpu='0', agent_config={}, driver_config={})
    assert result['unstable'] and not result['complete']
    assert result['termination_reason'] == 'invalid_native_sample'


def test_episode_usage_includes_interrupted_calls_once(tmp_path):
    from scripts.RoboDojo_eval.eval_robodojo_agent import _episode_usage
    for name, value in [('first', 10), ('resumed', 20)]:
        folder = tmp_path/'agent_runs'/name; folder.mkdir(parents=True)
        (folder/'events.jsonl').write_text(json.dumps({'type':'llm.completed', 'data':{
            'usage':{'prompt_tokens':value, 'completion_tokens':2, 'cached_tokens':5}}})+'\n')
    assert _episode_usage(tmp_path) == {'prompt_tokens':30, 'completion_tokens':4, 'cached_tokens':10}


class MovingEnv(FakeEnv):
    """Measured pose follows each fixed target at a finite control-step rate."""
    def step_toward(self, targets, *, source):
        from scipy.spatial.transform import Rotation
        before = deepcopy(self.obs['arms'])
        self.targets.append(deepcopy(targets))
        self.step(np.r_[np.zeros(6), targets["left"]["gripper"], np.zeros(6), targets["right"]["gripper"]], source=source)
        for arm, target in targets.items():
            pose = before[arm]
            delta = np.asarray(target['position_m']) - pose['position_m']
            pose['position_m'] += delta * min(1, .003 / max(np.linalg.norm(delta), 1e-12))
            current = Rotation.from_quat(pose['orientation_quat'])
            rotation = (Rotation.from_quat(target['orientation_quat']) * current.inv()).as_rotvec()
            rotation *= min(1, .02 / max(np.linalg.norm(rotation), 1e-12))
            pose['orientation_quat'] = (Rotation.from_rotvec(rotation) * current).as_quat()
            pose['gripper'] = target['gripper']
        self.obs['arms'] = before
        return {}


def moving_controller(path):
    path.mkdir(exist_ok=True)
    env = MovingEnv(path, step_limit=200)
    ctl = IsaacActionController(env, vla_executor=IsaacVLAExecutor(env))
    ctl.start()
    return env, ctl


def test_pose_move_stops_at_measured_target_and_archives_actual_steps(tmp_path):
    env, ctl = moving_controller(tmp_path)
    params = dict(steps=5, left={'delta_m':[.006,0,0]})
    prepare(ctl, 'move_linear', **params)
    before = ctl.observation()
    result = execute(ctl, 'move_linear', **params)
    after = ctl.observation()
    assert env.step_id == 2 and env.max_steps == 200
    assert after['last_action']['requested_steps'] == 5
    assert after['last_action']['executed_steps'] == 2
    assert after['last_action']['reason'] == 'target_reached'
    assert after['last_action']['residual_after']['left']['position_m'] == 0
    _append_operation(tmp_path, {'id':'early','action_type':'move_linear','parameters':params},before,after,result,1)
    record = read_operations(tmp_path/'artifacts')[0]
    assert record['execution']['executed_steps'] == 2
    assert record['execution']['feedback']['target'] == after['last_action']['target']
    assert np.load(after['last_action']['record'])['actions'].shape == (2,14)


def test_fixed_absolute_target_can_continue_across_two_decisions(tmp_path):
    env, ctl = moving_controller(tmp_path)
    params = dict(steps=5, left={'delta_m':[.03,0,0]})
    prepare(ctl, 'move_linear', **params); execute(ctl, 'move_linear', **params)
    target = deepcopy(ctl.observation()['last_action']['target'])
    assert np.allclose(target['left']['position_m'], [.13,.2,.9])
    assert ctl.observation()['last_action']['residual_after']['left']['position_m'] == .015
    prepare(ctl, 'move_to_pose', **target)
    execute(ctl, 'move_to_pose', steps=5, **target)
    assert ctl.observation()['last_action']['target'] == target
    assert np.allclose(env.obs['arms']['left']['position_m'], [.13,.2,.9])
    assert env.step_id == 10 and env.policy_client.inferences == 0


def test_independent_arm_targets_share_control_steps(tmp_path):
    joined, c = moving_controller(tmp_path/'joined')
    split, s = moving_controller(tmp_path/'split')
    targets = dict(left={'delta_m':[.006,0,0]},right={'delta_m':[-.006,0,0]})
    prepare(c, 'move_linear', **targets); execute(c, 'move_linear', steps=5, **targets)
    for arm, target in targets.items():
        prepare(s, 'move_linear', **{arm:target}); execute(s, 'move_linear', steps=5, **{arm:target})
    assert joined.step_id == 2 and split.step_id == 4
    for arm in targets:
        assert np.allclose(joined.obs['arms'][arm]['position_m'],split.obs['arms'][arm]['position_m'])
    assert set(c.observation()['last_action']['target']) == {'left','right'}


def test_open_close_duration_is_preserved_and_rotation_must_arrive(tmp_path):
    env,c = moving_controller(tmp_path)
    params = dict(steps=5,left={'delta_m':[.006,0,0],'gripper':'close'})
    prepare(c,'move_linear',**params);execute(c,'move_linear',**params)
    assert env.step_id == 5 and c.observation()['last_action']['reason'] == 'step_completed'
    prepare(c,'set_gripper',left='open');execute(c,'set_gripper',steps=5,left='open')
    assert env.step_id == 10
    prepare(c,'move_linear',left={'delta_axis_angle':[.1,0,0]})
    execute(c,'move_linear',steps=5,left={'delta_axis_angle':[.1,0,0]})
    assert env.step_id == 15  # position alone would have stopped at step1


def test_keep_retains_requested_close_despite_processed_feedback(tmp_path):
    env, c = setup(tmp_path)
    prepare(c, 'set_gripper', right='close')
    execute(c, 'set_gripper', steps=5, right='close')
    assert c.observation()['last_action']['gripper_targets']['right'] == 0
    # Native feedback can be an intermediate, slew-limited setpoint.
    for arm in ('right', 'left'):
        env.obs['arms']['right']['gripper'] = .449
        prepare(c, 'move_linear', **{arm:{'delta_m':[0,0,.02]}})
        execute(c, 'move_linear', steps=3, **{arm:{'delta_m':[0,0,.02]}})
        assert env.targets[-1]['right']['gripper'] == 0
        assert c.observation()['last_action']['gripper_targets']['right'] == 0
    prepare(c, 'set_gripper', right='open')
    execute(c, 'set_gripper', steps=2, right='open')
    assert c.observation()['last_action']['gripper_targets']['right'] == 1


def test_gripper_only_adjust_preserves_candidate_arm_commands(tmp_path):
    env, c = setup(tmp_path)
    prepare(c)
    # Nonzero joints make a switch to the fake IK branch detectable.
    c._vla.chunk[:,0] = np.linspace(.1,.5,50)
    candidate = c._vla.chunk.copy()
    shown_chunk = c._vla.chunk
    execute(c, step=5, adjust={'left':{'gripper':'close'}}, review=review('not_started','off_track'))
    actual = np.load(env.observation_dir/'executed.npz')['actions']
    columns = [0,1,2,3,4,5,7,8,9,10,11,12,13]
    assert np.array_equal(actual[:,columns],candidate[:5,columns])
    assert np.all(actual[:,6] == 0) and not env.targets
    assert env.sources == ['vla_adjust']*5
    assert np.array_equal(shown_chunk,candidate)
