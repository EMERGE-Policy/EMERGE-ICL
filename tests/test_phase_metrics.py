"""Phase attribution follows actual per-run iteration IDs and returned usage."""

from emerge_icl.evaluation.metrics import merge_phase_metrics, phase_metrics


def event(kind, iteration=1, **data):
    return {"type": kind, "data": {"iteration": iteration, **data}}


def test_run_boundaries_retries_and_cancelled_calls_keep_distinct_counts():
    first = [
        event("context.selected", phase="proposal"),
        event("llm.started"),
        event("llm.request_prepared", client_queue_ms=1000),
        event("llm.request_prepared", client_queue_ms=500),
        event(
            "llm.completed",
            duration_ms=4000,
            usage={"prompt_tokens": 100, "completion_tokens": 5, "cached_tokens": 30},
        ),
    ]
    second = [
        event("context.selected", phase="review"),
        event("llm.started"),
        event(
            "llm.completed", duration_ms=2000, usage={"prompt_tokens": 200, "completion_tokens": 10}
        ),
        event("context.selected", 2, phase="proposal"),
        event("llm.started", 2),
    ]
    result = phase_metrics([first, second])
    assert result["proposal"]["usage"]["prompt_tokens"] == 100
    assert result["proposal"]["request_prepared_events"] == 2
    assert result["proposal"]["started_calls"] == 2 and result["proposal"]["completed_calls"] == 1
    assert result["proposal"]["client_queue_seconds_sum"] == 1.5
    assert result["review"]["usage"]["prompt_tokens"] == 200
    assert result["review"]["model_call_seconds_sum"] == 2
    assert merge_phase_metrics([phase_metrics([first]), phase_metrics([second])]) == result


def test_missing_phase_or_usage_is_not_inferred_from_another_iteration():
    rows = [
        event("context.selected", phase="review"),
        event("llm.completed", 2, finish_reason="error"),
    ]
    result = phase_metrics([rows])
    assert set(result) == {"unknown"}
    assert result["unknown"]["calls_without_usage"] == 1
    assert result["unknown"]["usage"] is None
    assert result["unknown"]["model_call_seconds_sum"] is None
