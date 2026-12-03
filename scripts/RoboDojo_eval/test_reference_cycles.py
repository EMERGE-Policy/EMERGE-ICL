"""Retrieved experience uses the same recorded cycles as episode export."""
from copy import deepcopy

from emerge_icl.context.experience import reference_view
from emerge_icl.context.schema import ControlContent
from emerge_icl.records.export import episode_context
from scripts.RoboDojo_eval.test_episode_archive import operation


def cycle_record():
    before={'observation_id':'before','step':0,'images':[]}
    after={'observation_id':'after','step':5,'images':[]}
    review={'last_chunk':'not_started','needed_next':'grasp','action_fit':'on_track'}
    rows=[operation('p1','prepare',before,before,proposal={'origin':'vla'}),
          operation('bad','execute',before,before,rejected=True),
          operation('p2','prepare',before,before,proposal={'origin':'vla'}),
          operation('e','execute',before,after,review=review)]
    for row in rows:
        row['source']={'kind':'historical_agent','episode_id':'source','task':'fold_clothes'}
    return dict(rows[-1],record_id='selected',operations=rows)


def test_reference_and_episode_share_recorded_cycle_structure(tmp_path):
    record=cycle_record();original=deepcopy(record)
    shown,images=reference_view(record,tmp_path/'record.json',tmp_path)
    reference=ControlContent().reference(record)
    exported=episode_context(record['operations'])
    assert 'operations' not in shown  # Compact model view; complete cycle remains in the referenced file.
    assert reference['cycles']==exported['cycles']
    cycle=reference['cycles'][0]
    assert [op['action_id'] for op in cycle['operations']]==['p1','bad','p2','e']
    assert cycle['result_observation_id']=='reference:source:after'
    assert len(reference['observations'])==2
    assert reference['cycles'][0]['operations'][0]['decision'] is None
    assert reference['cycles'][0]['operations'][0]['execution'] is None
    assert reference['cycles'][0]['operations'][-1]['review']['action_fit']=='on_track'
    assert record==original and images==[]


def test_demonstration_keeps_unrecorded_agent_stages_empty():
    record=dict(record_id='demo',source={'kind':'official_training_hdf5','episode_id':'demo'},
        observation={'observation_id':'s0','step':0},next_observation={'observation_id':'s15','step':15},
        execution={'executed_steps':None,'recorded_steps':15})
    result=ControlContent().reference(record)
    cycle=result['cycles'][0]
    assert cycle['result_observation_id']=='reference:demo:s15'
    op=cycle['operations'][0]
    assert all(op[key] is None for key in ('proposal','preview','review','decision'))
