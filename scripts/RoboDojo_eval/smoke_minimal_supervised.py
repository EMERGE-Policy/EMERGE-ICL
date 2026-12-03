"""Three real candidate/review cycles; this is not a native task evaluation."""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from emerge_icl.records.store import read_operations


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-id',default=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    args=parser.parse_args()
    manifest=json.loads((ROOT/'runtime.json').read_text())
    version=manifest['artifact_version']
    # The smoke uses one idle GPU; SIM_GPUS can select the eligible devices.
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
    gpu={int(x.split(',')[0]):(x.split(',')[1].strip(),int(x.split(',')[2])) for x in rows.splitlines()}
    used={n:item[1] for n,item in gpu.items()}
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    occupied={line.split(',')[0].strip() for line in processes.splitlines() if ',' in line}
    eligible=[int(n) for n in os.environ.get('SIM_GPUS', ','.join(map(str, sorted(gpu)))).split(',')]
    idle=[n for n in eligible if used[n]<512 and gpu[n][0] not in occupied]
    run=ROOT/'artifacts'/version/'short-tests'/args.run_id
    run.mkdir(parents=True,exist_ok=True)
    if not idle:
        (run/'report.json').write_text(json.dumps({'status':'blocked_gpu','gpu_memory_mib':{n:used[n] for n in eligible},'physical_blocks':0,'evaluation_started':False},indent=2))
        print('No idle eligible GPU; real smoke not started.')
        return 2
    if (run/'eval.pid').exists():
        raise RuntimeError('This smoke attempt already has a process record; inspect it before another attempt')
    profile=json.loads((ROOT/'configs/robodojo/agent.json').read_text())
    profile['agents']['defaults']['maxToolIterations']=20
    (run/'agent-overrides.json').write_text(json.dumps(profile,indent=2))
    gateway_config=str(Path(os.environ.get('GATEWAY_CONFIG', Path.home()/'.Emerge/config.json')).expanduser())
    manifest.update(run_id=args.run_id,
        code_revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip())
    (run/'runtime.json').write_text(json.dumps(manifest,indent=2))
    scratch=ROOT/'tmp'/f'icl-{version}'/args.run_id;scratch.mkdir(parents=True,exist_ok=True)
    hooks=scratch/'hooks';hooks.mkdir(exist_ok=True)
    (hooks/'sitecustomize.py').write_text('import json, os\nif os.environ.get("EMERGE_SMOKE_BOUNDED_BLOCKS") == "1":\n' + ''.join('    '+line+'\n' for line in '''try:
    from Emerge.agent.loop import AgentLoop
except ImportError:
    AgentLoop = None
if AgentLoop is not None:
    _original_emit=AgentLoop._emit
    def _bounded_emit(self,event,data):
        _original_emit(self,event,data)
        if event=="tool.completed" and data.get("tool")=="execute_robot_action":
            p=self.workspace.parent/"status.json"
            if p.exists():
                step=json.loads(p.read_text()).get("action_steps",0)
                previous=getattr(self,"_smoke_last_step",0)
                if step>previous:
                    self._smoke_last_step=step
                    self._smoke_blocks=getattr(self,"_smoke_blocks",0)+1
                    if self._smoke_blocks>=3:self.max_iterations=self.last_run_info["iterations"]
    AgentLoop._emit=_bounded_emit
'''.splitlines()))
    env=dict(os.environ,GATEWAY_CONFIG=gateway_config,SIM_GPUS=str(idle[0]),
        EMERGE_SMOKE_BOUNDED_BLOCKS='1',EMERGE_TEST_HOOKS=str(hooks),
        EMERGE_ICL_MANIFEST=str(run/'runtime.json'),
        TMPDIR=str(scratch),TMP=str(scratch),TEMP=str(scratch))
    command=['bash',str(ROOT/'scripts/RoboDojo_eval/run_emerge_icl.sh'),str(run/'evaluation'),
             '--agent-overrides',str(run/'agent-overrides.json'),'--only','build_tower__standard__g0__l0',
             '--max-agent-feedback-rounds','0','--max-network-continuations','0','--episode-timeout-s','1200']
    started=time.monotonic();timed_out=False
    with (run/'evaluation.log').open('w') as log:
        process=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
        (run/'eval.pid').write_text(str(process.pid))
        try:code=process.wait(timeout=1200)
        except subprocess.TimeoutExpired:
            timed_out=True;process.terminate();code=process.wait(timeout=30)
    attempts=list((run/'evaluation').glob('*/attempt_*'))
    interactions=[];requests=[];usage={};calls=[];views=[]
    for attempt in attempts:
        interactions.extend(read_operations(attempt/'workspace/artifacts'))
        for path in (attempt/'agent_runs').glob('*/events.jsonl'):
            for line in path.read_text().splitlines():
                e=json.loads(line);d=e.get('data',{})
                if e['type']=='context.selected':views.append(d)
                if e['type']=='llm.request_prepared':requests.append(d)
                if e['type']=='llm.completed':
                    calls.append(d)
                    for k,v in d.get('usage',{}).items():usage[k]=usage.get(k,0)+v
    physical=[x for x in interactions if x['operation']=='execute' and (x['execution'].get('executed_steps') or 0)>0]
    report={'status':'passed' if len(physical)==3 and len(calls)<=20 and all(x['execution']['status']=='completed' for x in physical) else 'incomplete',
        'artifact_version':version,'run_id':args.run_id,'code_revision':manifest['code_revision'],'case_id':'build_tower__standard__g0__l0','gpu':idle[0],
        'model':'gpt-6-astra','reasoning_effort':'xhigh',
        'physical_blocks':len(physical),'control_steps':sum(x['execution']['executed_steps'] for x in physical),
        'llm_calls':len(calls),'usage':usage,'requests':requests,'physical_interactions':physical,
        'context_views':views,'llm_results':calls,
        'cached_fraction':usage.get('cached_tokens',0)/usage['prompt_tokens'] if 'cached_tokens' in usage and usage.get('prompt_tokens') else None,
        'actual_gateway_cost':None,
        'native_task_completion_required':False,'evaluator_exit_code':code,
        'duration_s':round(time.monotonic()-started,2),'timed_out':timed_out}
    report['preparation_interactions']=[x for x in interactions if x['operation']=='prepare']
    report['request_metrics']=[{**v,**next((r for r in requests if r['iteration']==v['iteration']),{}),
        **next((r for r in calls if r['iteration']==v['iteration']),{})} for v in views]
    (run/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in {'requests','physical_interactions','context_views','llm_results','preparation_interactions','request_metrics'}},ensure_ascii=False))
    return 0 if report['status']=='passed' else 1


if __name__=='__main__':raise SystemExit(main())
