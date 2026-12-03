"""Plain operation records shared by live execution and offline references."""
from copy import deepcopy


def operation_kind(action_type, parameters):
    """Queue operations share one meaning in recording and context updates."""
    return 'observe' if action_type == 'observe' else 'prepare' if parameters.get('prepare_only') is True else 'execute'


def action_request(action_type, parameters, reasoning=None):
    """Separate the Agent's action choice from its review and transport fields."""
    return dict(action_type=action_type,
        parameters={k:deepcopy(v) for k,v in parameters.items()
                    if k not in {'review','prepare_only','observation_id'}}, reasoning=reasoning)


def normalize_operation(record):
    """Normalize old records without calling a prepare request a final action."""
    record = deepcopy(record)
    if isinstance(record.get('assessment'), dict):
        review=record['assessment']
        for old,new in [('vla_next','action_next'),('vla_fit','action_fit'),('vla_fit_evidence','action_fit_evidence')]:
            if old in review:
                review.setdefault(new,review.pop(old))
    if 'interaction_id' in record:
        record.setdefault('control_cycle_id',record.pop('interaction_id'))
    if isinstance(record.get('proposal'), dict):
        preview = record['proposal'].pop('preview', None)
        if preview is not None and record.get('preview') is None:
            record['preview'] = preview
        if isinstance(record.get('preview'),dict):
            for key in ('action_file','action_format','gripper_mode','candidate_steps','execution_budget_limit'):
                if key in record['preview']:
                    record['proposal'][key]=record['preview'].pop(key)
    if record.get('operation') in {'observe','prepare'}:
        if record.get('request') is None and record.get('decision') is not None:
            record['request'] = record['decision']
        record['decision'] = None
    return record


def observation_view(packet):
    if packet is None:
        return None
    return {key: deepcopy(packet.get(key)) for key in
            ('observation_id', 'step', 'instruction', 'arms', 'joints', 'images', 'episode')}


def operation_record(*, source, observation=None, proposal=None, assessment=None,
                       decision=None, execution=None, next_observation=None,
                       **metadata):
    record = dict(metadata, source=source, observation=observation, proposal=proposal,
                  assessment=assessment, decision=decision, execution=execution,
                  next_observation=next_observation)
    if record.get('result_assessment') is None:
        record.pop('result_assessment', None)  # Do not propagate empty legacy fields.
    return normalize_operation(record)


def query_text(record):
    review = normalize_operation(record).get('assessment') or {}
    progress = review.get('progress') or {}
    decision = record.get('decision') or {}
    return ' '.join(str(value or '') for value in (
        progress.get('current'), review.get('needed_next'), review.get('last_chunk_evidence'),
        review.get('action_next'), review.get('action_fit_evidence'),
        (record.get('analysis') or {}).get('text'), decision.get('reasoning'),
        decision.get('action_type'),
        'adjust' if (decision.get('parameters') or {}).get('adjust') else ''))


def link_reviews(records):
    """Link actual review messages to prior executions; never create evaluations."""
    records = deepcopy(records)
    previous = None
    for record in records:
        review = record.get('assessment')
        oid = (record.get('observation') or {}).get('observation_id')
        if (review and 'reviewed_execution_id' not in record and previous
                and oid == (previous.get('next_observation') or {}).get('observation_id')):
            record['reviewed_execution_id'] = previous['action_id']
        if record.get('operation') == 'execute' and ((record.get('execution') or {}).get('executed_steps') or 0) > 0:
            previous = record
    return records

def cycle_content(records):
    """The primary saved document follows the control cycle, not queue operations."""
    content=dict(observation=deepcopy(records[0].get('observation')) if records else None,
        proposal=[],preview=[],review=[],decision=[],execution=[])
    prepared=any(r.get('operation')=='prepare' and r.get('proposal') for r in records)
    for row in records:
        source=dict(operation_id=row['action_id'])
        if row.get('proposal') and (row.get('operation')=='prepare' or not prepared):
            content['proposal'].append(dict(**source,request=deepcopy(row.get('request')),
                candidate=deepcopy(row['proposal'])))
        if row.get('preview') is not None and (row.get('operation')=='prepare' or not prepared):
            content['preview'].append(dict(**source,data=deepcopy(row['preview'])))
        if row.get('assessment') is not None:
            content['review'].append(dict(**source,previous_execution_id=row.get('reviewed_execution_id'),
                data=deepcopy(row['assessment'])))
        if row.get('operation')=='execute':
            content['decision'].append(dict(**source,data=deepcopy(row.get('decision'))))
            content['execution'].append(dict(**source,data=deepcopy(row.get('execution'))))
    return content
