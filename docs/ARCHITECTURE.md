# EMERGE-ICL Architecture

EMERGE-Policy supplies the Agent runtime, tool dispatch, LLM providers, and file-backed robot controller. EMERGE-ICL adds the candidate review boundary, robot-kinematic geometric previews, bounded online control context, and structured control-cycle records for RoboDojo bimanual manipulation.

## Method-to-Code Map

| Component | Responsibility | Code |
|---|---|---|
| Observation | Adapt RGB views, robot state, steps, and native episode status | `backends/robodojo/environment.py` |
| Proposal | Prepare and cache a 50-step VLA sequence or geometric target without moving | `control/robodojo.py`, `policies/robodojo.py` |
| Preview | Compute ARX X5 forward kinematics and head-camera trajectory overlays | `preview/kinematics.py`, `preview/robodojo.py` |
| Review | Enforce a separate review turn and validate the common review schema | `review/boundary.py`, `review/protocol.py` |
| Decision | Agent's selected action type, bounded prefix length, and parameters | Native `execute_robot_action` tool call |
| Execution | Execute bounded joint or IK commands and record measured progression | `control/robodojo.py`, `backends/robodojo/` |
| Control context | Maintain bounded online history and assemble model inputs | `context/` |
| Experiment report | Aggregate first-valid native results, token usage, durations, and evidence paths | `evaluation/report.py`, `evaluation/results.py` |

Paths in the table above are relative to `emerge_icl/` unless noted otherwise.

## Control Loop

The same Agent requests a candidate with `prepare_only=true`, receives its geometric preview, and then returns a structured review and execution decision in a subsequent model turn. Preparation advances zero physical control steps. File, image, shell/Python, and notes tools remain available between decisions, so one physical control cycle may span multiple model turns.

Both VLA and geometric candidates require the same review fields:

```text
progress: done / current / todo
last_chunk + last_chunk_evidence: assessment of the preceding physical execution
needed_next: next required physical effect
action_next: intended behavior of the prepared candidate
action_fit + action_fit_evidence: suitability of the candidate and visual evidence
```

Review captures Agent judgment; Decision carries the final action parameters in the same tool call; Execution records actual applied commands and measured step progression. The subsequent review evaluates the preceding execution; the controller does not run an independent model assessment.

RoboDojo generates a 50×14 VLA candidate per observation and executes a reviewed prefix of 1–15 control steps. Adjusted VLA actions and geometric corrections (`move_linear`, `move_to_pose`, `set_gripper`) execute 1–5 control steps, with early completion for pure pose moves once within 1 mm and 0.01 rad. Native termination truncates execution immediately.

## Control-Context Modules

| Module | Responsibility |
|---|---|
| `context/schema.py` | `ControlCycle` and shared stage content definitions |
| `context/state.py` | Ingest new session messages, track current observation and pending candidate |
| `context/cycles.py` | Index native messages by physical execution cycle |
| `context/evidence.py` | Link a review to the prior physical execution and relevant camera views |
| `context/history.py` | Compact older candidate payloads and auxiliary tool outputs |
| `context/assembly.py` | Assemble task context, scene anchors, and execution evidence |
| `context/input.py` | Coordinate context construction under text and image budgets |
| `context/snapshot.py` | Build readable stage views from actual model call messages |
| `context/archive.py` | Persist logical model inputs and returned responses per call |

Proposal inputs contain the current three-view observation; Review inputs replace the raw head view with the candidate trajectory overlay while retaining both wrist views and the prepared candidate details. Input construction preserves native assistant/tool exchanges and encrypted reasoning blocks under the configured text budget (target 24k, compaction trigger 32k, limit 48k estimated tokens) and image budget (up to 12 images, 4k estimated visual tokens).

## Storage and Measurement Boundaries

`records/operation.py` defines queue-operation payloads and review links; `records/store.py` writes shared objects and per-cycle JSON documents; `records/export.py` reads them for offline inspection. A cycle's result observation is referenced by ID and becomes the next cycle's starting observation. See [STORAGE.md](STORAGE.md) for file paths and inspection commands.

RoboDojo RGB frames come from simulator cameras. Arm joint angles and end-link (`link6`) poses are measured simulator state; gripper scalars are normalized prior control targets rather than measured finger gaps. Grasp centers are computed from the measured `link6` pose plus a configured local +X offset (`0.145 m` for ARX X5). Candidate previews visualize commanded robot kinematics only and do not predict object motion, contact, or grasp success.
