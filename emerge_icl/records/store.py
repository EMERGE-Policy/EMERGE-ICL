"""Episode archive: immutable observations/candidates and linked queue operations."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from urllib.parse import quote

from emerge_icl.records.operation import cycle_content, normalize_operation


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def operation_source(artifacts):
    artifacts = Path(artifacts)
    if (artifacts/'control_context/cycles').exists():return artifacts/'control_context'
    for name in ('episode/operations.jsonl',):
        current=artifacts/name
        if current.exists():return current
    return artifacts/'interactions.jsonl'


def cycle_directory(root, observation_id):
    return Path(root)/'cycles'/quote(str(observation_id),safe='-_.')


class EpisodeStore:
    def __init__(self, workspace):
        self.root = Path(workspace) / "artifacts/control_context"

    def _put(self, kind, value):
        if value is None:
            return None
        text = _json(value)
        ref = f"{kind}/{hashlib.sha256(text.encode()).hexdigest()}.json"
        path = self.root / ref
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        return ref

    def append(self, record):
        """Commit one observe/prepare/execute operation without repeating payloads."""
        record = normalize_operation(record)
        self.root.mkdir(parents=True, exist_ok=True)
        state_file = self.root / "cursor.json"
        state = json.loads(state_file.read_text()) if state_file.exists() else {}
        if not state:
            older = read_operations(self.root.parent)
            previous = next((r for r in reversed(older)
                             if (r.get('execution') or {}).get('executed_steps')), None)
            if previous:
                state['last_execution'] = dict(action_id=previous['action_id'],
                    observation_id=(previous.get('next_observation') or {}).get('observation_id'))
        operation = record['operation']
        proposal = self._put('candidates', record.get('proposal'))
        preview = self._put('previews', dict(candidate_ref=proposal,geometry=record['preview'])) if record.get('preview') is not None else None
        observation = record.get('observation') or {}
        review = record.get('assessment')
        if operation == 'prepare' and proposal:
            state['pending'] = dict(cycle_id=record['action_id'], candidate_ref=proposal)
        pending = state.get('pending') or {}
        cycle_id = pending.get('cycle_id') if proposal == pending.get('candidate_ref') else None
        previous = state.get('last_execution') or {}
        target = record.get('review_observation_id')
        reviewed = previous.get('action_id') if (review and target == observation.get('observation_id')
                    and target == previous.get('observation_id')
                    and not record.get('rejected')) else None
        receipt = record['execution']
        event = dict(schema_version='Emerge.episode_operation.v3',
            action_id=record['action_id'], operation=operation,
            control_cycle_id=observation.get('observation_id'),
            cycle_id=cycle_id or record['action_id'], source=record['source'],
            observation_ref=self._put('observations', record.get('observation')),
            candidate_ref=proposal,
            preview_ref=preview,
            review=dict(observation_id=target, previous_execution_id=reviewed,
                        assessment=review) if review else None,
            request=record.get('request') if operation != 'execute' else None,
            decision=record['decision'] if operation == 'execute' else None,
            operation_result={k:receipt[k] for k in ('status', 'duration_ms', 'detail')},
            execution={k:v for k,v in receipt.items() if k not in ('status', 'duration_ms', 'detail')}
                      if operation == 'execute' else None,
            result_observation_ref=self._put('observations', record.get('next_observation')))
        self._index_cycle(record,event)
        if (receipt.get('executed_steps') or 0) > 0:
            after = record.get('next_observation') or {}
            state['last_execution'] = dict(action_id=record['action_id'],
                                          observation_id=after.get('observation_id'))
            state.pop('pending', None)
        state_file.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')

    def _index_cycle(self, record, event):
        """Only the controller updates the cycle index; Agent calls have own files."""
        oid=event['control_cycle_id']
        if oid is None:return
        directory=cycle_directory(self.root,oid);directory.mkdir(parents=True,exist_ok=True)
        path=directory/'cycle.json'
        before=record.get('observation') or {}
        cycle=json.loads(path.read_text()) if path.exists() else dict(
            schema_version='Emerge.saved_control_cycle.v2',control_cycle_id=oid,
            observation_ref=event['observation_ref'],source=record['source'],
            step_interval=[before.get('step'),None],raw_operations=[],
            result_observation_ref=None,agent_calls='agent_calls',state='open')
        operations=cycle.pop('operations',cycle.get('raw_operations',[]))
        operations.append(event)
        cycle['raw_operations']=operations
        cycle['schema_version']='Emerge.saved_control_cycle.v2'
        cycle.update(cycle_content([restore_operation(self.root,op) for op in operations]))
        if ((event.get('execution') or {}).get('executed_steps') or 0)>0:
            cycle.update(result_observation_ref=event['result_observation_ref'],state='executed')
            cycle['step_interval'][1]=(record.get('next_observation') or {}).get('step')
        path.write_text(json.dumps(cycle,ensure_ascii=False,indent=2)+'\n')


def read_operations(source):
    """Return the shared control-context layout from new archives or old JSONL files."""
    source = Path(source)
    if source.is_dir() and source.name!='control_context':
        source=operation_source(source)
    if not source.exists():
        return []
    if source.is_dir():
        root=source
        cycles=[json.loads(p.read_text()) for p in root.glob('cycles/*/cycle.json')]
        cycles.sort(key=lambda c:c['step_interval'][0] if c['step_interval'][0] is not None else -1)
        events=[event for cycle in cycles for event in cycle.get('raw_operations',cycle.get('operations',[]))]
    elif source.name=='operations.jsonl':
        root=source.parent
        events=[json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    else:
        return [normalize_operation(json.loads(line)) for line in source.read_text().splitlines() if line.strip()]
    legacy = root.parent / ('episode/operations.jsonl' if root.name=='control_context' and (root.parent/'episode/operations.jsonl').exists() else 'interactions.jsonl')
    records = read_operations(legacy)
    return records+[restore_operation(root,event) for event in events]


def restore_operation(root, event):
    def resolve(ref):
        return json.loads((root/ref).read_text()) if ref else None
    execution = {**event.get('operation_result',event.get('receipt',{})),
                 **(event.get('execution') or {})}
    if event['operation'] != 'execute':
        before, after = resolve(event['observation_ref']), resolve(event.get('result_observation_ref',event.get('next_observation_ref')))
        execution.update(executed_steps=0, step_interval=[before['step'], after['step']],
                         record=None, feedback=None)
    review = event.get('review') or {}
    preview = resolve(event.get('preview_ref'))
    if preview and 'candidate_ref' in preview and 'geometry' in preview:
        preview = preview['geometry']
    return normalize_operation(dict(action_id=event['action_id'], operation=event['operation'],
        cycle_id=event['cycle_id'], source=deepcopy(event['source']),
        control_cycle_id=event.get('control_cycle_id') or event.get('interaction_id') or (resolve(event['observation_ref']) or {}).get('observation_id'),
        observation=resolve(event['observation_ref']), proposal=resolve(event['candidate_ref']),
        preview=preview,
        assessment=review.get('assessment'), reviewed_execution_id=review.get('previous_execution_id'),
        request=event['request'], decision=event['decision'], execution=execution,
        next_observation=resolve(event.get('result_observation_ref',event.get('next_observation_ref')))))


def read_cycles(source):
    """Group prepare/review/execute operations without dropping rejected attempts."""
    cycles = {}
    pending = None
    for record in read_operations(source):
        if record['operation'] == 'observe':
            continue
        if record['operation'] == 'prepare' and record.get('proposal'):
            pending = record
        cycle_id = record.get('control_cycle_id') or record.get('cycle_id')
        if not cycle_id:
            same_candidate = pending and record.get('proposal') == pending.get('proposal')
            cycle_id = pending['action_id'] if same_candidate else record['action_id']
        cycle = cycles.setdefault(cycle_id, dict(cycle_id=cycle_id,
            observation=record.get('observation'), operations=[], next_observation=None))
        cycle['operations'].append(record)
        if (record.get('execution') or {}).get('executed_steps'):
            cycle['next_observation'] = record.get('next_observation')
            pending = None
    return list(cycles.values())
