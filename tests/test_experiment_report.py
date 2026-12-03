"""Score denominators, retry cost accounting and source pointers on real file layouts."""

import json

from emerge_icl.evaluation.report import write_report
from emerge_icl.evaluation.results import collect


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def attempt(run, case, name, **fields):
    path = run / "evaluation" / case / name
    save(path / "result.json", dict(case_id=case, **fields))
    return path


def test_first_valid_failure_is_not_replaced_and_all_attempt_usage_is_counted(tmp_path):
    run = tmp_path / "run"
    save(run / "cases.json", {"cases": [{"case_id": c} for c in ["a", "b", "c"]]})
    save(
        run / "experiment.json",
        {"run_id": "run", "source_commit": "frozen", "providers": {"secret": "never export"}},
    )
    attempt(
        run,
        "a",
        "attempt_01",
        complete=False,
        success=False,
        usage={"prompt_tokens": 10},
        duration_s=2,
    )
    selected = attempt(
        run,
        "a",
        "attempt_02",
        complete=True,
        success=False,
        usage={"prompt_tokens": 20, "completion_tokens": 3, "cached_tokens": 8},
        duration_s=4,
    )
    attempt(
        run,
        "a",
        "attempt_03",
        complete=True,
        success=True,
        usage={"prompt_tokens": 30},
        duration_s=5,
    )
    attempt(
        run, "b", "attempt_01", complete=False, success=False, termination_reason="episode_timeout"
    )
    s, cases, rows = collect([run, run])
    assert s["native_complete"] == 1 and s["success_rate"] == 0
    assert s["states"] == {"native_failure": 1, "incomplete": 1, "queued": 1}
    assert s["recorded_usage_all_attempts"]["prompt_tokens"] == 60
    assert s["totals"]["duration_s"] == 11 and s["attempts_without_recorded_usage"] == 1
    assert cases[0]["selected_attempt"] == str(selected.resolve()) and len(rows) == 4
    out = tmp_path / "report"
    write_report([run], out)
    assert "never export" not in (out / "summary.json").read_text()
    assert (out / "cases.csv").exists() and len(
        (out / "attempts.jsonl").read_text().splitlines()
    ) == 4


def test_live_libero_status_and_events_are_used_without_call_snapshot_double_count(tmp_path):
    run = tmp_path / "run"
    case = {"key": "goal-0-0", "suite": "libero_goal", "task_id": 0, "trial": 0, "seed": 7}
    save(run / "cases.json", {"cases": [case]})
    path = run / "evaluation/libero_goal/task_00/trial_00_seed_7/attempt_01"
    save(
        path / "status.json",
        {"action_steps": 100, "done": False, "metadata": {"case_id": case["key"]}},
    )
    events = path / "agent_runs/session/events.jsonl"
    events.parent.mkdir(parents=True)
    events.write_text(
        "\n".join(
            json.dumps(e)
            for e in [
                {
                    "type": "llm.completed",
                    "data": {
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 5,
                            "cached_tokens": 50,
                        },
                        "duration_ms": 2000,
                        "finish_reason": "tool_calls",
                    },
                },
                {"type": "llm.request_prepared", "data": {"client_queue_ms": 3000}},
            ]
        )
    )
    (path / "agent.log").write_text("LLM transient error (attempt 1/3)\n")
    save(
        path / "workspace/artifacts/control_context/cycles/o1/agent_calls/run/0001.json",
        {"raw_output": {"usage": {"prompt_tokens": 100}}},
    )
    s, cases, rows = collect([run])
    a = rows[0]
    assert s["recorded_usage_all_attempts"]["prompt_tokens"] == 100
    assert cases[0]["state"] == "running" and cases[0]["steps"] == 100
    assert a["internal_retry_error_attempts"] == 1 and a["outer_error_responses"] == 0
    assert a["client_queue_seconds_sum"] == 3 and a["model_call_seconds_sum"] == 2
    assert s["observed_time_span_s"] is None and a["saved_model_calls"] == 1


def test_unstable_is_not_native_failure_and_run_order_controls_selection(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    attempt(first, "x", "attempt_01", complete=True, success=False, unstable=True)
    good = attempt(second, "x", "attempt_01", complete=True, success=True, score=1)
    s, cases, rows = collect([first, second])
    assert s["native_complete"] == 1 and s["success_rate"] == 1
    assert cases[0]["attempts"] == 2 and cases[0]["selected_attempt"] == str(good.resolve())
    assert rows[0]["state"] == "invalid"


def test_direct_evaluation_directory_keeps_running_case_and_partial_event_tail(tmp_path):
    save(tmp_path / "cases.json", {"cases": [{"case_id": "a", "task": "fold"}]})
    path = tmp_path / "a/attempt_01"
    save(path / "status.json", {"action_steps": 15, "metadata": {"case_id": "a"}})
    events = path / "agent_runs/one/events.jsonl"
    events.parent.mkdir(parents=True)
    events.write_text('{"type":"llm.completed","data":{"usage":{"prompt_tokens":5}}}\n{"type":')
    s, cases, rows = collect([tmp_path])
    assert cases[0]["state"] == "running" and s["recorded_usage_all_attempts"]["prompt_tokens"] == 5


def test_run_identity_excludes_provider_credentials_and_preserves_existing_manifest(tmp_path):
    from emerge_icl.evaluation.provenance import record_run

    config = {
        "agents": {"defaults": {"model": "test", "contextView": {"reference_root": None}}},
        "providers": {"custom": {"apiKey": "private-key"}},
    }
    run = record_run(
        tmp_path / "run",
        source=tmp_path,
        cases=[{"case_id": "a"}],
        agent_config=config,
        driver_config={"supervision": True},
        episode_timeout_s=100,
    )
    before = (run / "experiment.json").read_text()
    assert "private-key" not in before and json.loads(before)["cases"] == 1
    record_run(
        run, source=tmp_path, cases=[], agent_config={}, driver_config={}, episode_timeout_s=1
    )
    assert (run / "experiment.json").read_text() == before


def test_native_libero_case_directory_is_reported_without_inventing_agent_usage(tmp_path):
    save(tmp_path / "experiment.json", {"mode": "native"})
    save(
        tmp_path / "cases.json",
        {"cases": [{"key": "s0", "suite": "libero_goal", "task_id": 0, "trial": 0, "seed": 7}]},
    )
    save(
        tmp_path / "case-00-libero_goal-trial0/result.json",
        {"case_id": "s0", "complete": True, "success": True, "action_steps": 80},
    )
    s, cases, rows = collect([tmp_path])
    assert s["native_complete"] == 1 and cases[0]["steps"] == 80
    assert s["recorded_usage_all_attempts"]["prompt_tokens"] == 0
    assert rows[0]["usage_source"] == "native_policy_only"


def test_error_without_usage_is_not_reported_as_zero_cost(tmp_path):
    save(tmp_path / "cases.json", {"cases": [{"case_id": "a"}]})
    path = tmp_path / "a/attempt_01"
    save(path / "status.json", {"metadata": {"case_id": "a"}, "action_steps": 0})
    events = path / "agent_runs/one/events.jsonl"
    events.parent.mkdir(parents=True)
    events.write_text(
        json.dumps({"type": "llm.completed", "data": {"finish_reason": "error", "usage": {}}})
        + "\n"
    )
    summary, _, attempts = collect([tmp_path])
    assert summary["attempts_without_recorded_usage"] == 1
    assert attempts[0]["usage"] is None and attempts[0]["outer_error_responses"] == 1


def test_active_retry_does_not_make_elapsed_time_look_final(tmp_path):
    save(tmp_path / "cases.json", {"cases": [{"case_id": "a"}]})
    attempt(
        tmp_path,
        "a",
        "attempt_01",
        complete=True,
        success=False,
        started_at="2026-11-01T00:00:00+00:00",
        finished_at="2026-11-01T00:01:00+00:00",
    )
    save(
        tmp_path / "evaluation/a/attempt_02/status.json",
        {"metadata": {"case_id": "a"}, "action_steps": 15},
    )
    summary, cases, rows = collect([tmp_path])
    assert cases[0]["state"] == "native_failure" and rows[-1]["state"] == "running"
    assert summary["observed_time_span_s"] is None
    save(tmp_path / "campaign-status.json", {"state": "blocked"})
    _, _, rows = collect([tmp_path])
    assert rows[-1]["state"] == "incomplete"
