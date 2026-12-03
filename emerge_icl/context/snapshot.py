"""Readable saved context, derived only from the messages of that model call."""

import json
from copy import deepcopy

from emerge_icl.context.history import packet
from emerge_icl.records.operation import operation_kind


def cycle_fields(observation_id, result_observation_id=None):
    return dict(
        observation_id=observation_id,
        result_observation_id=result_observation_id,
        observation=None,
        proposal=[],
        preview=[],
        review=[],
        decision=[],
        execution=[],
        other_evidence=[],
    )


def input_content(messages, selection):
    """Keep context sections explicit; never fill a past input from later records."""
    histories = {
        row["observation_id"]: cycle_fields(row["observation_id"], row.get("result_observation_id"))
        for row in selection.get("retained_cycles", [])
    }
    oid = selection.get("current_cycle_observation_id") or selection.get("observation_id")
    current = cycle_fields(oid) if oid is not None else None
    sections = {
        i: row["name"]
        for row in selection.get("message_sections", [])
        for i in range(row["start"], row["end"])
    }
    owners = {
        row["message_index"]: row.get("control_cycle_id")
        for row in selection.get("message_stages", [])
    }
    result = dict(
        task_and_rules=[],
        reference_cycles=[],
        history_cycles=list(histories.values()),
        current_cycle=current,
        observations={},
        images=[],
        other_evidence=[],
    )
    history_id = None
    image_index = 0
    proposals = {}
    from emerge_icl.context.schema import ControlContent

    content_view = ControlContent()
    calls = {}

    def observed(value):
        if value and value.get("observation_id") and "ref" not in value:
            result["observations"][value["observation_id"]] = deepcopy(value)

    def reference(record):
        if record.get("result_assessment") is not None:
            result["other_evidence"].append(
                dict(
                    record_id=record.get("record_id"),
                    recorded_execution_review=deepcopy(record["result_assessment"]),
                )
            )
        if "cycles" not in record and not record.get("archived"):
            record = content_view.reference(record)
        for observation in record.get("observations", []):
            observed(observation)
        for original in record.get("cycles", []):
            cycle = cycle_fields(original["observation_id"], original.get("result_observation_id"))
            cycle.update(record_id=record.get("record_id"), source=deepcopy(record.get("source")))
            for operation in original.get("operations", []):
                if operation.get("proposal") is not None:
                    cycle["proposal"].append(
                        dict(
                            request=deepcopy(operation.get("request")),
                            candidate=deepcopy(operation["proposal"]),
                        )
                    )
                for key in ("preview", "review", "decision", "execution"):
                    if operation.get(key) is not None:
                        cycle[key].append(deepcopy(operation[key]))
            cycle["observation"] = result["observations"].get(cycle["observation_id"])
            result["reference_cycles"].append(cycle)
        if not record.get("cycles"):
            result["reference_cycles"].append(deepcopy(record))

    for index, message in enumerate(messages):
        section = sections.get(index)
        content = message.get("content")
        value = packet(content)
        if isinstance(content, str) and content.startswith("[Completed control cycle]") and value:
            history_id = value["observation_id"]
        owner = (
            current
            if section == "current"
            else histories.get(owners.get(index) or history_id)
            if section == "history"
            else None
        )
        if section == "fixed":
            result["task_and_rules"].append(deepcopy(message))
        texts = (
            [part.get("text", "") for part in content if part.get("type") == "text"]
            if isinstance(content, list)
            else [content]
            if isinstance(content, str)
            else []
        )
        recognized = False
        for text in texts:
            data = packet(text)
            if text.startswith("[Observation]") and data:
                observed(data)
                recognized = True
            elif text.startswith("[Recorded reference]") and data:
                reference(data)
                recognized = True
            elif text.startswith("[Recorded Agent Review]") and data and owner is not None:
                owner["review"].append(deepcopy(data))
                recognized = True
        if message.get("name") == "read_context" and value:
            for record in value.get("records", []):
                reference(record)
            recognized = True
        if message.get("name") == "execute_robot_action" and value:
            if "images" in value or value.get("prepared_action"):
                args = calls.get(message.get("tool_call_id"), {})
                params = args.get("parameters") or {}
                executed = (
                    (value.get("last_action") or {}).get("executed_steps", 0)
                    if operation_kind(args.get("action_type"), params) == "execute"
                    else 0
                )
                value, _ = content_view.operation_result(
                    call_id=message.get("tool_call_id"),
                    value=value,
                    arguments=args,
                    executed_steps=executed,
                )
            observed(value.get("observation"))
            recognized = True
            if owner is not None:
                if value.get("proposal"):
                    call_id = message.get("tool_call_id")
                    item = proposals.get(call_id)
                    if item is None:
                        item = dict(tool_call_id=call_id, request=None)
                        owner["proposal"].append(item)
                    item["candidate"] = deepcopy(value["proposal"])
                for key in ("preview", "execution"):
                    if value.get(key) is not None:
                        owner[key].append(deepcopy(value[key]))
        if message.get("role") == "assistant" and owner is not None:
            for call in message.get("tool_calls", []):
                function = call.get("function") or {}
                if function.get("name") != "execute_robot_action":
                    owner["other_evidence"].append(
                        dict(role="assistant", tool_calls=[deepcopy(call)])
                    )
                    continue
                args = function.get("arguments") or "{}"
                args = json.loads(args) if isinstance(args, str) else deepcopy(args)
                calls[call["id"]] = args
                kind = operation_kind(args.get("action_type"), args.get("parameters") or {})
                if kind == "prepare":
                    item = dict(tool_call_id=call["id"], request=args, candidate=None)
                    owner["proposal"].append(item)
                    proposals[call["id"]] = item
                elif kind == "execute":
                    parameters = deepcopy(args.get("parameters") or {})
                    review = parameters.pop("review", None)
                    if review is not None:
                        owner["review"].append(
                            dict(
                                review_call_id=call["id"],
                                observation_id=parameters.get("observation_id"),
                                review=review,
                            )
                        )
                    decision = deepcopy(args)
                    decision["parameters"] = parameters
                    owner["decision"].append(dict(tool_call_id=call["id"], **decision))
            if content:
                owner["other_evidence"].append(dict(role="assistant", content=content))
            recognized = True
        if isinstance(content, list):
            for part in content:
                if part.get("type") != "image_url":
                    continue
                keys = selection.get("image_keys", [])
                result["images"].append(
                    dict(
                        key=keys[image_index] if image_index < len(keys) else None,
                        section=section,
                        message_index=index,
                        image=deepcopy(part),
                    )
                )
                image_index += 1
            if any(part.get("type") == "image_url" for part in content):
                recognized = True
        if section == "fixed":
            recognized = True
        if isinstance(content, str) and content.startswith("[Omitted control-cycle interval]"):
            result["other_evidence"].append(deepcopy(message))
            recognized = True
        if not recognized and not (
            isinstance(content, str)
            and content.startswith(("[Completed control cycle]", "[Current control cycle]"))
        ):
            (owner["other_evidence"] if owner is not None else result["other_evidence"]).append(
                deepcopy(message)
            )
    for cycle in [*histories.values(), *([current] if current is not None else [])]:
        cycle["observation"] = result["observations"].get(cycle["observation_id"])
    return result


def output_content(response):
    """Separate visible analysis and action choices from provider protocol fields."""
    result = dict(
        text=response.get("content"),
        proposal_requests=[],
        review=[],
        decision=[],
        other_tool_calls=[],
        finish_reason=response.get("finish_reason"),
        usage=deepcopy(response.get("usage")),
    )
    for call in response.get("tool_calls") or []:
        args = call.get("arguments") or {}
        params = args.get("parameters") or {}
        if call.get("name") != "execute_robot_action" or args.get("action_type") == "observe":
            result["other_tool_calls"].append(deepcopy(call))
            continue
        if params.get("prepare_only"):
            result["proposal_requests"].append(dict(tool_call_id=call["id"], **deepcopy(args)))
            continue
        if params.get("review") is not None:
            result["review"].append(dict(tool_call_id=call["id"], data=deepcopy(params["review"])))
        decision = deepcopy(args)
        decision["parameters"] = {k: deepcopy(v) for k, v in params.items() if k != "review"}
        result["decision"].append(dict(tool_call_id=call["id"], **decision))
    return result


def describe_model_view(messages):
    """Index the selected native messages by control stage without rewriting them."""
    from emerge_icl.context.cycles import index_control_cycles

    prefix, history, current = index_control_cycles(messages, {})
    sections = ["fixed"] * len(prefix)
    owners = [None] * len(prefix)
    for cycle in [*history, current]:
        sections.extend(["history" if cycle.end_id else "current"] * len(cycle.messages))
        owners.extend([cycle.start_id] * len(cycle.messages))
    stages = []
    for i, message in enumerate(messages):
        content = message.get("content")
        texts = (
            [p.get("text", "") for p in content if p.get("type") == "text"]
            if isinstance(content, list)
            else [content or ""]
        )
        if any(t.startswith(("[Recorded reference]", "[Reference images,")) for t in texts):
            sections[i] = "reference"
        elif any(t.startswith("[Recorded physical-action evidence;") for t in texts):
            sections[i] = "execution_evidence"
        elif any(t.startswith("[Key recorded observation]") for t in texts):
            sections[i] = "initial_scene"
        labels = []
        for call in message.get("tool_calls", []):
            f = call.get("function") or {}
            if f.get("name") != "execute_robot_action":
                continue
            args = f.get("arguments") or "{}"
            args = json.loads(args) if isinstance(args, str) else args
            params = args.get("parameters") or {}
            kind = operation_kind(args.get("action_type"), params)
            if params.get("review"):
                labels.append("Review")
            labels.append(
                {"prepare": "Proposal", "observe": "Observation", "execute": "Decision"}[kind]
            )
        if message.get("name") == "execute_robot_action":
            value = packet(content) or {}
            if value.get("prepared_action"):
                labels.append("Proposal")
                if value["prepared_action"].get("preview") or value.get("vla_preview"):
                    labels.append("Preview")
            if message.get("_context", {}).get("executed_steps", 0):
                labels.append("Execution")
            if "images" in value:
                labels.append("Observation")
        if labels:
            stages.append(
                dict(
                    message_index=i, control_cycle_id=owners[i], stages=list(dict.fromkeys(labels))
                )
            )
    spans = []
    for i, name in enumerate(sections):
        if spans and spans[-1]["name"] == name:
            spans[-1]["end"] = i + 1
        else:
            spans.append(dict(name=name, start=i, end=i + 1))
    return dict(
        message_sections=spans,
        message_stages=stages,
        current_cycle_observation_id=current.start_id,
        retained_cycles=[
            dict(
                control_cycle_id=c.start_id,
                observation_id=c.start_id,
                result_observation_id=c.end_id,
            )
            for c in history
        ],
        history_policy="evaluated_exchanges",
    )
