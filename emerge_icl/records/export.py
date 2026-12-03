"""Export recorded operations using the shared control-cycle structure."""
from emerge_icl.context.schema import ControlContent
from emerge_icl.records.operation import cycle_content


def episode_context(records):
    content=ControlContent().recorded_cycles(records)
    return dict(schema_version='Emerge.control_context.v1',
        observations={o['observation_id']:o for o in content['observations']},
        cycles=content['cycles'])


def saved_episode(workspace, *, step=None):
    """Open the saved cycle and its actual Agent calls, without rebuilding input."""
    import json
    from pathlib import Path

    from emerge_icl.context.archive import load_model_input, load_model_output
    from emerge_icl.context.snapshot import input_content, output_content
    from emerge_icl.records.store import cycle_directory, read_operations

    workspace=Path(workspace)
    records=read_operations(workspace/'artifacts')
    if step is not None:
        records=[r for r in records if (r.get('observation') or {}).get('step')==step]
    result=episode_context(records)
    root=workspace/'artifacts/control_context'

    def calls(directory, full=False):
        items=[]
        for path in sorted(directory.glob('*/*.json')):
            call=json.loads(path.read_text())
            item={k:call.get(k) for k in ('control_cycle_id','phase','run_id','iteration','created_at','completed_at')}
            item['file']=str(path)
            if full:
                captured=load_model_input(path,inline_images=False);selection=call['input']['selection']
                response=load_model_output(path)
                item.update(input=dict(model=captured['model'],tools=captured['tools'],selection=selection,
                    context=input_content(captured['messages'],selection)),
                    raw_messages=captured['messages'],
                    output=output_content(response) if response is not None else None,raw_output=response)
            items.append(item)
        return sorted(items,key=lambda item:item['created_at'])

    for cycle in result['cycles']:
        directory=cycle_directory(root,cycle['control_cycle_id'])
        cycle.update(cycle_content([r for r in records if (r.get('observation') or {}).get('observation_id')==cycle['observation_id']]))
        cycle['raw_operations']=cycle.pop('operations')
        cycle['agent_calls']=calls(directory/'agent_calls',full=step is not None)
    result['initial_calls']=calls(root/'initial_calls')
    return result


def cycle_overview(workspace, *, step=None):
    """Stage contents and source paths, without duplicating raw API messages."""
    from pathlib import Path

    from emerge_icl.records.store import cycle_directory, read_operations
    workspace=Path(workspace)
    records=read_operations(workspace/'artifacts')
    groups={}
    for record in records:
        observation=record.get('observation') or {}
        if step is None or observation.get('step')==step:
            groups.setdefault(observation.get('observation_id'),[]).append(record)
    cycles=[]
    for oid,rows in groups.items():
        directory=cycle_directory(workspace/'artifacts/control_context',oid)
        cycles.append(dict(control_cycle_id=oid,**cycle_content(rows),
            source_file=str(directory/'cycle.json'),
            agent_call_files=[str(p) for p in sorted((directory/'agent_calls').glob('*/*.json'))]))
    return dict(cycles=cycles)
