from emerge_icl.records.export import cycle_overview
from emerge_icl.records.store import EpisodeStore


def test_cycle_overview_links_calls_without_embedding_them(tmp_path):
    store = EpisodeStore(tmp_path)
    store.append(
        dict(
            action_id="a",
            operation="prepare",
            source={"kind": "live"},
            observation={"observation_id": "o1", "step": 0},
            next_observation={"observation_id": "o1", "step": 0},
            proposal={"action_type": "vla_execute", "parameters": {}},
            preview={"kind": "kinematic_vla"},
            execution={
                "executed_steps": 0,
                "status": "completed",
                "duration_ms": 1,
                "detail": "prepared",
            },
            request={"action_type": "vla_execute"},
        )
    )
    result = cycle_overview(tmp_path, step=0)
    cycle = result["cycles"][0]
    assert cycle["proposal"][0]["candidate"]["action_type"] == "vla_execute"
    assert cycle["preview"][0]["data"]["kind"] == "kinematic_vla"
    assert cycle["execution"] == [] and "raw_operations" not in cycle
    assert cycle["source_file"].endswith("cycles/o1/cycle.json")
