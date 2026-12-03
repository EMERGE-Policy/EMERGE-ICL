"""Index completed control cycles and an open control cycle from actual messages."""

from copy import deepcopy

from emerge_icl.context.history import exchange_spans, packet
from emerge_icl.context.schema import ControlCycle


def index_control_cycles(messages, observations):
    """Index only messages already observed by the Agent, never future files."""
    current = None
    spans = exchange_spans(messages)
    prefix = deepcopy(messages[: spans[0][0]] if spans else messages)
    completed = []
    pending = ControlCycle(None)
    for a, b in spans:
        span = messages[a:b]
        end = None
        for message in span:
            if message.get("role") != "tool" or message.get("name") != "execute_robot_action":
                continue
            value = packet(message.get("content")) or {}
            before = value.get("previous_observation") or {}
            physical = (
                message.get("_context", {}).get("operation") == "execute"
                and message.get("_context", {}).get("executed_steps", 0) > 0
            )
            source_id = before.get("observation_id") if physical else value.get("observation_id")
            # A removed interval must not make two distant units look adjacent.
            if (
                end is None
                and source_id
                and (physical or value.get("prepared_action") or "images" in value)
            ):
                pending.start_id = source_id
            if pending.start_id is None:
                pending.start_id = (
                    current or before.get("observation_id") or value.get("observation_id")
                )
            if value.get("observation_id") and "images" in value:
                current = value["observation_id"]
            if physical:
                end = current
        # New user instructions after a completed tool exchange belong to the
        # current tail, not to the action that has already finished.
        following = []
        if end:
            last_tool = max(i for i, m in enumerate(span) if m.get("role") == "tool")
            cut = next(
                (
                    i
                    for i in range(last_tool + 1, len(span))
                    if span[i].get("role") == "user" and isinstance(span[i].get("content"), str)
                ),
                len(span),
            )
            following = deepcopy(span[cut:])
            span = span[:cut]
        pending.messages.extend(deepcopy(span))
        if end:
            pending.end_id = end
            completed.append(pending)
            pending = ControlCycle(end, messages=following)
    if pending.start_id is None:
        pending.start_id = current or next(iter(observations), None)
    return prefix, completed, pending
