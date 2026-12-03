"""Write the compact experiment summary, case table and attempt ledger."""

import csv
import json
from pathlib import Path

from emerge_icl.evaluation.results import collect


def write_report(runs, output):
    summary, cases, attempts = collect(runs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    with (output / "cases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cases[0]) if cases else ["case_id"])
        writer.writeheader()
        writer.writerows(cases)
    (output / "attempts.jsonl").write_text(
        "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in attempts)
    )
    rate = f"{summary['success_rate']:.1%}" if summary["success_rate"] is not None else "—"
    u = summary["recorded_usage_all_attempts"]
    t = summary["totals"]
    text = [
        "# Experiment results",
        "",
        f"Native complete: {summary['native_complete']}/{summary['planned_cases']}; success rate among valid cases: {rate}.",
        "",
        "| State | Cases |",
        "|---|---:|",
        *[f"| {k} | {v} |" for k, v in summary["states"].items()],
        "",
        "| Recorded resource | All attempts |",
        "|---|---:|",
        *[
            f"| {k} | {u.get(k, '—')} |"
            for k in ["prompt_tokens", "completion_tokens", "cached_tokens"]
        ],
        *[f"| {k} | {v if v is not None else '—'} |" for k, v in t.items()],
        "",
        "- [summary.json](summary.json): coverage, scores, recorded usage and timing.",
        "- [cases.csv](cases.csv): one row per case, first valid native result and its source.",
        "- [attempts.jsonl](attempts.jsonl): every attempt, resource usage and original context/video paths.",
        "",
        "Cached tokens are included in input tokens. Attempt/model/queue durations are sums, not parallel wall time. "
        "Model-call timing may include local queuing; do not add queue time again. "
        "The observed time span excludes unrecorded GPU waiting and is null while a case is running. "
        "Missing usage and actual billing are not inferred. Saved context paths point to original evidence; no private configuration is exported.",
    ]
    if summary["phase_metrics_from_events"]:
        text += [
            "",
            "| Context phase | Completed calls | Input tokens | Output tokens | Call seconds |",
            "|---|---:|---:|---:|---:|",
        ]
        for phase, values in summary["phase_metrics_from_events"].items():
            usage = values["usage"] or {}
            seconds = values["model_call_seconds_sum"]
            text.append(
                f"| {phase} | {values['completed_calls']} | {usage.get('prompt_tokens', '—')} | "
                f"{usage.get('completion_tokens', '—')} | {seconds if seconds is not None else '—'} |"
            )
    if summary["tasks"]:
        text += ["", "| Task | Complete/planned | Success |", "|---|---:|---:|"]
        for row in summary["tasks"]:
            text.append(
                f"| {row['suite'] or ''}/{row['task']} | {row['native_complete']}/{row['planned']} | {row['success']} |"
            )
    (output / "README.md").write_text("\n".join(text) + "\n")
    return summary
