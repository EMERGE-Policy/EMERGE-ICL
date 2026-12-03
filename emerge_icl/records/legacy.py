"""Read-only links from historical executions to subsequent recorded Agent reviews."""
from copy import deepcopy


def link_result_assessments(records):
    records = deepcopy(records)
    previous = None
    for record in records:
        review = record.get('assessment')
        oid = (record.get('observation') or {}).get('observation_id')
        target_matches = (record['reviewed_execution_id'] == previous.get('action_id')
                          if previous and 'reviewed_execution_id' in record else
                          previous and oid == (previous.get('next_observation') or {}).get('observation_id'))
        if previous and review and target_matches:
            previous['result_assessment'] = {
                'reported_by': 'source_agent', 'observation_id': oid,
                'outcome': review.get('last_chunk'), 'evidence': review.get('last_chunk_evidence')}
        if record.get('operation') == 'execute' and ((record.get('execution') or {}).get('executed_steps') or 0) > 0:
            previous = record
    return link_follow_up(records)


def link_follow_up(records):
    """For one episode, attach a recorded outcome at most three physical blocks ahead."""
    physical = [r for r in records if r.get('operation') == 'execute'
                and ((r.get('execution') or {}).get('executed_steps') or 0) > 0]
    for i, record in enumerate(physical):
        immediate = record.get('result_assessment')
        if not immediate:
            continue
        following = [(j, physical[j]) for j in range(i+1, min(i+4, len(physical)))
                     if physical[j].get('result_assessment')]
        if not following:
            continue
        j, later = following[-1]
        state, result = later.get('next_observation') or {}, later['result_assessment']
        immediate['follow_up'] = dict(
            physical_blocks_later=j-i, source_action_id=later.get('action_id'),
            observation={k: deepcopy(state.get(k)) for k in ('observation_id', 'step', 'images')},
            reported_by=result.get('reported_by'), outcome=result.get('outcome'), evidence=result.get('evidence'))
    return records
