"""Unified control context: cycle structure, shared observations and stage content."""

from copy import deepcopy
from dataclasses import dataclass, field

from emerge_icl.records.operation import normalize_operation, operation_kind


@dataclass
class ControlCycle:
    """One starting observation and all requests through physical execution."""

    start_id: str | None
    end_id: str | None = None
    messages: list = field(default_factory=list)

    @property
    def cycle_id(self):
        return self.start_id


class ControlContent:
    """Shared content definitions for live inputs and recorded experience.

    A fresh instance owns observation deduplication and proposal/execution links
    for one assembled input or episode export. It never updates episode state.
    """

    def __init__(self, execution_by_observation=None):
        self.observations = set()
        self.proposals = {}
        self.execution_by_observation = dict(execution_by_observation or {})

    def observation(self, value, *, namespace="live"):
        oid = value.get("observation_id")
        if oid is None:
            oid = f"{namespace}:step:{value.get('step')}"
        elif namespace != "live":
            oid = namespace + ":" + str(oid)
        if oid in self.observations:
            return {"observation_id": oid, "ref": "already_present"}
        self.observations.add(oid)
        return {
            "observation_id": oid,
            **{
                k: deepcopy(v)
                for k, v in value.items()
                if k
                not in {
                    "observation_id",
                    "last_action",
                    "previous_observation",
                    "prepared_action",
                    "vla_preview",
                    "context_images",
                }
            },
        }

    def recorded_operation(self, record):
        record = normalize_operation(record)
        source = record.get("source") or {}
        namespace = (
            "live"
            if source.get("kind") == "live"
            else "reference:" + str(source.get("episode_id") or record.get("record_id"))
        )
        before = record.get("observation")
        after = record.get("next_observation")
        states = []
        if before is not None:
            states.append(self.observation(before, namespace=namespace))
        if after is not None:
            states.append(self.observation(after, namespace=namespace))
        result = {
            k: deepcopy(v)
            for k, v in record.items()
            if k
            not in {
                "observation",
                "next_observation",
                "assessment",
                "decision",
                "proposal",
                "preview",
                "execution",
                "result_assessment",
            }
        }
        result.update(
            observations=states,
            proposal=record.get("proposal"),
            preview=record.get("preview"),
            review=record.get("assessment"),
            decision=record.get("decision"),
            execution=record.get("execution"),
        )
        if result["proposal"] is not None:
            proposal_id = "proposal:record:" + str(
                record.get("cycle_id") or record.get("action_id") or record.get("record_id")
            )
            result["proposal"] = {"proposal_id": proposal_id, **result["proposal"]}
            if result["preview"] is not None:
                result["preview"] = {"proposal_id": proposal_id, "geometry": result["preview"]}
        if record.get("operation") in {"observe", "prepare"}:
            result["execution"] = None
        result["observation_id"] = states[0]["observation_id"] if before is not None else None
        result["result_observation_id"] = (
            states[-1]["observation_id"] if after is not None else None
        )
        later = ((record.get("result_assessment") or {}).get("follow_up") or {}).get("observation")
        if later:
            observed = self.observation(later, namespace=namespace)
            states.append(observed)
            result["later_observation_ids"] = [observed["observation_id"]]
        return result

    def recorded_cycles(self, records):
        """Use the same cycle envelope for saved episodes and selected experience."""
        observations = []
        cycles = {}
        for record in records:
            item = self.recorded_operation(record)
            observations.extend(o for o in item.pop("observations") if "ref" not in o)
            oid = item["observation_id"]
            key = oid or item.get("action_id") or item.get("record_id")
            cycle = cycles.setdefault(
                key,
                dict(
                    control_cycle_id=key,
                    observation_id=oid,
                    result_observation_id=None,
                    source=deepcopy(item.get("source")),
                    operations=[],
                ),
            )
            cycle["operations"].append(item)
            execution = item.get("execution") or {}
            steps = execution.get("executed_steps")
            if steps is None:
                steps = execution.get("recorded_steps")
            if (steps or 0) > 0:
                cycle["result_observation_id"] = item["result_observation_id"]
        return dict(observations=observations, cycles=list(cycles.values()))

    def reference(self, record):
        """A retrieved item contains recorded cycles, not an isolated action summary."""
        result = self.recorded_cycles(record.get("operations") or [record])
        result.update(
            record_id=record.get("record_id"),
            record_file=record.get("record_file"),
            source=deepcopy(record.get("source")),
        )
        return result

    def operation_result(self, *, call_id, value, arguments, executed_steps):
        params = arguments.get("parameters") or {}
        operation = operation_kind(arguments.get("action_type"), params)
        oid = value.get("observation_id")
        result = {"observation_id": oid, "step": value.get("step")}
        stages = []
        if operation == "prepare" and value.get("prepared_action"):
            prepared = deepcopy(value["prepared_action"])
            kinematics = deepcopy(value.get("vla_preview"))
            if kinematics == prepared.get("preview"):
                kinematics = None
            separated = normalize_operation({"proposal": prepared})
            prepared = separated["proposal"]
            preview = separated.get("preview")
            proposal_id = "proposal:" + str(call_id)
            self.proposals[oid] = proposal_id
            result["proposal"] = {"proposal_id": proposal_id, **prepared}
            stages.append("Proposal")
            if preview is not None or kinematics is not None:
                result["preview"] = {
                    "proposal_id": proposal_id,
                    "geometry": preview,
                    "kinematics": kinematics,
                }
                stages.append("Preview")
        if "images" in value and oid:
            if operation == "execute" and executed_steps > 0:
                feedback = deepcopy(value.get("last_action") or {})
                proposed = feedback.pop("proposal", None)
                if proposed and not self.proposals.get(params.get("observation_id")):
                    proposal_id = "proposal:" + str(call_id)
                    result["proposal"] = {
                        "proposal_id": proposal_id,
                        **normalize_operation({"proposal": proposed})["proposal"],
                    }
                    stages.append("Proposal")
                before = value.get("previous_observation") or {}
                result["execution"] = {
                    "execution_call_id": call_id,
                    "observation_id": before.get("observation_id") or params.get("observation_id"),
                    "result_observation_id": oid,
                    **feedback,
                }
                self.execution_by_observation[oid] = call_id
                stages.append("Execution")
            observed = self.observation(value)
            if "ref" not in observed:
                result["observation"] = observed
                stages.append("Observation")
        return result, stages
