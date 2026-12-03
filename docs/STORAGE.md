# Experiment Reports and Control-Cycle Storage

Generate a report from one or more ordered RoboDojo runs without modifying the original artifacts:

```bash
python scripts/report_experiment.py --run /path/to/run --output /path/to/run/report

# Combine an original run with a later completion run (keep original run first):
python scripts/report_experiment.py \
  --run /path/to/parent \
  --run /path/to/completion \
  --output /path/to/combined-report
```

| Output File | Contents |
|---|---|
| `report/README.md` | Coverage, native success/score totals, token usage, and timing |
| `report/summary.json` | Machine-readable totals, per-task breakdown, and source commits |
| `report/cases.csv` | One row per planned case with selected result, steps, tokens, and duration |
| `report/attempts.jsonl` | Every attempt with usage, termination reason, context paths, and video paths |

## Scoring and Accounting Rules

- **First-valid native result**: Each planned case uses its first valid native result in the specified run order. A valid failure stays a failure even if a later retry succeeds.
- **Incomplete and invalid attempts**: Infrastructure errors, timeouts, and native unstable samples remain in the all-attempt resource ledger, outside the valid success-rate denominator. Coverage is always reported alongside success rate.
- **Token usage**: `prompt_tokens` includes `cached_tokens`; reasoning tokens already included in provider output counts are not double-counted. Final result usage takes precedence over event usage, and call snapshots are never counted a second time. Internal recovered retries are counted separately from outer model errors.
- **Timing**: `duration_s` sums episode attempt durations (including startup). `model_call_seconds_sum` is the Agent-side call timer (which may include local queue wait, so do not add `client_queue_seconds_sum` on top of it). `observed_time_span_s` spans earliest attempt start to latest finish and is `null` while any attempt is still running.

## Phase Resources

`phase_metrics_from_events` groups returned token usage and Agent-side call duration by the `proposal` or `review` phase recorded in `context.selected` events (calls without a recorded phase use `unknown`). Started calls, completed calls, and request-preparation events are counted separately. Phase totals provide a breakdown of available events and are not additive on top of the all-attempt token ledger. Each attempt also preserves `steps_by_source` (`vla`, `vla_adjust`, `correction`).

## Control-Cycle Evidence Layout

```text
attempt/
├─ result.json, status.json            native result and live evaluation status
├─ agent_runs/*/events.jsonl           returned usage and request timings
├─ rollout.mp4                         recorded episode video (when enabled)
└─ workspace/artifacts/
   ├─ observations/                    RGB previews, overlays, and executed.npz
   └─ control_context/
      ├─ cycles/<observation_id>/
      │  ├─ cycle.json                 six-stage reading view and raw operations
      │  └─ agent_calls/<run>/<n>.json paired logical input and returned response
      ├─ initial_calls/                calls before a current observation exists
      └─ observations/, candidates/, previews/, images/  content-addressed objects
```

Inspect a saved control cycle or an individual model call:

```bash
python scripts/inspect_episode.py --workspace WORKSPACE --step 241 --output tmp/inspect/cycle-241.json
python scripts/inspect_episode.py --workspace WORKSPACE --step 241 --raw --output tmp/inspect/cycle-241-raw.json
python scripts/inspect_episode.py --input WORKSPACE/artifacts/control_context/cycles/<obs>/agent_calls/<run>/0001.json --output tmp/inspect/call.json
```

In each saved call file, `input.context` and `output` provide structured reading views while `raw_messages` and `raw_output` retain logical provider input and output. Images are deduplicated by content hash.

Each RoboDojo run writes a public `experiment.json` containing source commit, dirty status, case-list SHA-256, and public method/driver settings. Private provider credentials remain excluded from reports and `experiment.json`.
