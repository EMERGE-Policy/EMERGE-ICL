"""Recorded model usage, request timing and saved-evidence locations."""

import json
import re
from collections import Counter


def json_lines(path):
    if path.exists():
        for line in path.read_text().splitlines(keepends=True):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
                # A live event writer may be midway through its final line.
                break


def attempt_metrics(path, result, *, native_only=False):
    event_groups = [
        list(json_lines(f)) for f in sorted((path / "agent_runs").glob("*/events.jsonl"))
    ]
    events = [event for group in event_groups for event in group]
    completed = [e.get("data") or {} for e in events if e.get("type") == "llm.completed"]
    prepared = [e.get("data") or {} for e in events if e.get("type") == "llm.request_prepared"]
    # Native result usage is the runner's final ledger; events supply active attempts.
    usage = (
        {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        if native_only
        else result.get("usage")
    )
    origin = "native_policy_only" if native_only else "result" if usage else None
    if not usage and not native_only:
        returned_usage = [e["usage"] for e in completed if e.get("usage")]
        if returned_usage:
            totals = Counter()
            for item in returned_usage:
                totals.update(item)
            usage, origin = dict(totals), "llm.completed"
        else:
            usage = None
    log_path = path / "agent.log"
    log = log_path.read_text(errors="replace") if log_path.exists() else ""
    context = path / "workspace/artifacts/control_context"
    calls = [
        *context.glob("cycles/*/agent_calls/*/*.json"),
        *context.glob("initial_calls/*/*.json"),
    ]
    return dict(
        usage=usage,
        usage_source=origin,
        phase_metrics_from_events=phase_metrics(event_groups),
        completed_model_calls=len(completed) if events else None,
        request_prepared_events=len(prepared) if events else None,
        model_call_seconds_sum=sum(e.get("duration_ms", 0) for e in completed) / 1000
        if completed
        else None,
        client_queue_seconds_sum=sum(e.get("client_queue_ms", 0) for e in prepared) / 1000
        if prepared
        else None,
        outer_error_responses=sum(
            e.get("finish_reason")
            in {"error", "invalid_request", "invalid_response", "runtime_error"}
            for e in completed
        )
        if events
        else None,
        internal_retry_error_attempts=len(re.findall(r"LLM transient error \(attempt", log))
        if log_path.exists()
        else None,
        saved_model_calls=len(calls) if context.exists() else None,
        saved_control_cycles=len(list((context / "cycles").glob("*/cycle.json")))
        if context.exists()
        else None,
        context_path=str(context) if context.exists() else None,
        video_path=str(path / "rollout.mp4") if (path / "rollout.mp4").exists() else None,
    )


_PHASE_COUNTS = (
    "started_calls",
    "completed_calls",
    "request_prepared_events",
    "calls_without_usage",
)
_PHASE_TIMES = ("model_call_seconds_sum", "client_queue_seconds_sum")


def merge_phase_metrics(items):
    """Combine phase ledgers without counting their tokens again in the run total."""
    totals = {}
    for item in items:
        for phase, values in item.items():
            target = totals.setdefault(
                phase,
                {
                    **{key: 0 for key in _PHASE_COUNTS},
                    **{key: None for key in _PHASE_TIMES},
                    "usage": None,
                },
            )
            for key in _PHASE_COUNTS:
                target[key] += values[key]
            for key in _PHASE_TIMES:
                if values[key] is not None:
                    target[key] = (target[key] or 0) + values[key]
            if values["usage"] is not None:
                usage = Counter(target["usage"] or {})
                usage.update(values["usage"])
                target["usage"] = dict(usage)
    return totals


def phase_metrics(event_groups):
    """Attribute calls by context.selected within each Agent run's iteration IDs."""
    ledgers = []
    for events in event_groups:
        phases = {
            event["data"]["iteration"]: event["data"].get("phase") or "unknown"
            for event in events
            if event.get("type") == "context.selected" and "iteration" in event.get("data", {})
        }
        for event in events:
            kind = event.get("type")
            if kind not in {"llm.started", "llm.completed", "llm.request_prepared"}:
                continue
            data = event.get("data") or {}
            phase = phases.get(data.get("iteration"), "unknown")
            value = {
                **{key: 0 for key in _PHASE_COUNTS},
                **{key: None for key in _PHASE_TIMES},
                "usage": None,
            }
            if kind == "llm.started":
                value["started_calls"] = 1
            elif kind == "llm.completed":
                value["completed_calls"] = 1
                value["usage"] = data.get("usage") or None
                value["calls_without_usage"] = int(value["usage"] is None)
                if data.get("duration_ms") is not None:
                    value["model_call_seconds_sum"] = data["duration_ms"] / 1000
            else:
                value["request_prepared_events"] = 1
                if data.get("client_queue_ms") is not None:
                    value["client_queue_seconds_sum"] = data["client_queue_ms"] / 1000
            ledgers.append({phase: value})
    return merge_phase_metrics(ledgers)
