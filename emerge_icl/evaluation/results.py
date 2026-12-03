"""Native case selection and aggregation across ordered evaluation runs."""

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from emerge_icl.evaluation.metrics import attempt_metrics, json_lines, merge_phase_metrics


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def case_id(row):
    return row.get("case_id") or row.get("key")


def timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() if value else None


def collect(runs):
    planned, attempts, manifests, seen = {}, [], [], set()
    for run in map(lambda p: Path(p).resolve(), runs):
        manifest = read_json(run / "experiment.json", {})
        manifests.append(
            dict(
                run_id=manifest.get("run_id", run.name),
                path=str(run),
                source_commit=manifest.get("source_commit"),
                source_dirty=manifest.get("source_dirty"),
                mode=manifest.get("mode"),
                condition=manifest.get("condition"),
                model=manifest.get("model"),
                reasoning_effort=manifest.get("reasoning_effort"),
            )
        )
        campaign_state = read_json(run / "campaign-status.json", {}).get("state")
        cases = read_json(run / "cases.json", {})
        for row in cases if isinstance(cases, list) else cases.get("cases", []):
            planned.setdefault(case_id(row), row)
        # Indexes can contain interrupted attempts that lack their own result file.
        indexed = {}
        for file in (run / "results.jsonl", run / "evaluation/results.jsonl"):
            for row in json_lines(file):
                if row.get("attempt_dir"):
                    p = Path(row["attempt_dir"])
                    indexed[p if p.is_absolute() else run / p] = row
        native_paths = {}
        if manifest.get("mode") == "native":
            for cid, c in planned.items():
                p = run / f"case-{c['task_id']:02d}-{c['suite']}-trial{c['trial']}"
                if p.exists():
                    native_paths[p] = cid
        directories = set(indexed) | set(native_paths)
        evaluation_root = run / "evaluation" if (run / "evaluation").exists() else run
        directories.update(p for p in evaluation_root.rglob("attempt_*") if p.is_dir())
        for path in sorted(directories):
            key = str(path.resolve())
            if key in seen:
                continue
            seen.add(key)
            result = read_json(path / "result.json", indexed.get(path, {}))
            status = read_json(path / "status.json", {})
            ident = (
                case_id(result)
                or (status.get("metadata") or {}).get("case_id")
                or native_paths.get(path)
            )
            if ident is None:  # A starting attempt may not yet have a native status.
                ident = next((cid for cid in planned if cid == path.parent.name), None)
            if ident is None:
                ident = next(
                    (
                        cid
                        for cid, c in planned.items()
                        if c.get("suite")
                        and path.parent.name == f"trial_{c['trial']:02d}_seed_{c['seed']}"
                        and path.parent.parent.name == f"task_{c['task_id']:02d}"
                        and path.parent.parent.parent.name == c["suite"]
                    ),
                    None,
                )
            if ident is None:
                continue
            planned.setdefault(ident, dict(case_id=ident))
            valid = bool(result.get("complete")) and not result.get("unstable", False)
            state = (
                ("success" if result.get("success") else "native_failure")
                if valid
                else "invalid"
                if result.get("unstable")
                else "incomplete"
                if result
                or campaign_state in {"blocked", "stopped", "scheduler_finished", "paused_by_user"}
                else "running"
            )
            attempts.append(
                dict(
                    case_id=ident,
                    run_id=manifest.get("run_id", run.name),
                    attempt_path=key,
                    state=state,
                    success=bool(result["success"]) if valid else None,
                    score=result.get("score") if valid else None,
                    steps=result.get("action_steps", status.get("action_steps")),
                    step_limit=result.get("max_action_steps", status.get("max_action_steps")),
                    termination_reason=result.get(
                        "termination_reason", status.get("termination_reason")
                    ),
                    source_commit=result.get("code_revision") or manifest.get("source_commit"),
                    steps_by_source=result.get("steps_by_source", status.get("steps_by_source")),
                    duration_s=result.get("duration_s"),
                    started_at=result.get("started_at"),
                    finished_at=result.get("finished_at"),
                    **attempt_metrics(path, result, native_only=manifest.get("mode") == "native"),
                )
            )
    conditions = {
        json.dumps(m["condition"], sort_keys=True)
        for m in manifests
        if m.get("condition") is not None
    }
    if len(conditions) > 1:
        raise ValueError(
            "Reports require runs with matching method settings"
        )
    # Caller order defines run provenance; within each run, chronological attempt names.
    cases = []
    for ident, metadata in planned.items():
        rows = [a for a in attempts if a["case_id"] == ident]
        selected = next((a for a in rows if a["state"] in {"success", "native_failure"}), None)
        current = selected or (rows[-1] if rows else {})
        cases.append(
            dict(
                case_id=ident,
                task=metadata.get("task", metadata.get("task_id")),
                suite=metadata.get("suite"),
                trial=metadata.get("trial"),
                layout_id=metadata.get("layout_id"),
                seed=metadata.get("seed", metadata.get("eval_seed")),
                state=current.get("state", "queued"),
                termination_reason=current.get("termination_reason"),
                input_tokens=(current.get("usage") or {}).get("prompt_tokens"),
                output_tokens=(current.get("usage") or {}).get("completion_tokens"),
                cached_tokens=(current.get("usage") or {}).get("cached_tokens"),
                success=current.get("success"),
                score=current.get("score"),
                steps=current.get("steps"),
                duration_s=current.get("duration_s"),
                selected_attempt=selected.get("attempt_path") if selected else None,
                attempt_path=current.get("attempt_path"),
                attempts=len(rows),
            )
        )
    counts = Counter(c["state"] for c in cases)
    usage = Counter()
    for a in attempts:
        if a["usage"] is not None:
            usage.update(a["usage"])
    starts = [timestamp(a["started_at"]) for a in attempts if a["started_at"]]
    ends = [timestamp(a["finished_at"]) for a in attempts if a["finished_at"]]
    valid = counts["success"] + counts["native_failure"]
    metrics = [
        "duration_s",
        "model_call_seconds_sum",
        "client_queue_seconds_sum",
        "completed_model_calls",
        "request_prepared_events",
        "outer_error_responses",
        "internal_retry_error_attempts",
    ]
    summary = dict(
        schema_version="Emerge.experiment_report.v1",
        generated_at=datetime.now(timezone.utc).isoformat(),
        runs=manifests,
        planned_cases=len(cases),
        states=dict(counts),
        native_complete=valid,
        success_rate=counts["success"] / valid if valid else None,
        coverage=valid / len(cases) if cases else None,
        recorded_usage_all_attempts=dict(usage),
        phase_metrics_from_events=merge_phase_metrics(
            a["phase_metrics_from_events"] for a in attempts
        ),
        attempts_without_recorded_usage=sum(a["usage"] is None for a in attempts),
        totals={
            k: sum(a[k] for a in attempts if a[k] is not None)
            if any(a[k] is not None for a in attempts)
            else None
            for k in metrics
        },
        observed_time_span_s=max(ends) - min(starts)
        if starts and ends and not any(a["state"] == "running" for a in attempts)
        else None,
        cache_fraction=usage["cached_tokens"] / usage["prompt_tokens"]
        if usage["prompt_tokens"]
        else None,
        actual_cost=None,
    )
    summary["tasks"] = []
    for group in dict.fromkeys((c["suite"], c["task"]) for c in cases):
        members = [c for c in cases if (c["suite"], c["task"]) == group]
        states = Counter(c["state"] for c in members)
        n = states["success"] + states["native_failure"]
        summary["tasks"].append(
            dict(
                suite=group[0],
                task=group[1],
                planned=len(members),
                native_complete=n,
                success=states["success"],
                native_failure=states["native_failure"],
                success_rate=states["success"] / n if n else None,
            )
        )
    return summary, cases, attempts
