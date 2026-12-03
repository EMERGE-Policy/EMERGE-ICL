"""Record completed queue operations as observation/action transitions."""
from Emerge.utils.action_queue import infer_terminal_status
from emerge_icl.records.operation import (
    action_request,
    observation_view,
    operation_kind,
    operation_record,
)
from emerge_icl.records.store import EpisodeStore


def append_operation(workspace, action, before, after, result, duration_ms):
    """Project one finished queue operation into a small, passive operation record."""
    if before is None or after is None:
        return
    params = action.get("parameters") or {}
    operation = operation_kind(action['action_type'], params)
    status = infer_terminal_status(result)
    delta = after["step"] - before["step"]
    rejected = result.startswith("Failed: action rejected") or result.startswith("Unknown action")
    steps = 0 if operation != "execute" or rejected else delta
    if result.startswith("Error:") and not delta:
        steps = None  # an exception is not evidence that a physical command was never applied
    last = after.get("last_action") or {}
    feedback = last if delta and before["observation_id"] != after["observation_id"] else {}
    proposal = after.get("prepared_action") if operation == "prepare" else before.get("prepared_action") or (last.get("proposal") if delta else None)
    if rejected and operation == "prepare":
        proposal = None
    record = operation_record(action_id=action["id"], operation=operation,
        source={"kind":"live", "episode_id":workspace.parent.name},
        review_observation_id=params.get('observation_id'), rejected=rejected,
        observation=observation_view(before), proposal=proposal, assessment=params.get("review"),
        decision=action_request(action['action_type'], params, action.get('reasoning')),
        execution={"status":status, "executed_steps":steps, "step_interval":[before["step"],after["step"]] if steps is not None else None,
                   "record":feedback.get("record"), "duration_ms":duration_ms,
                   "feedback":{k:v for k,v in feedback.items() if k not in {"proposal","record"}} or None,
                   "detail":result.split("\n",1)[0]},
        next_observation=observation_view(after) if not delta or before["observation_id"] != after["observation_id"] else None)
    EpisodeStore(workspace).append(record)
