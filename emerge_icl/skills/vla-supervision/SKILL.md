---
name: vla-supervision
description: Act as the policy for one RoboDojo episode together with the RoboDojo-finetuned pi0.5 VLA - review each executed chunk and each fresh VLA preview, then run the VLA or correct it.
metadata: {"Emerge":{"always":true,"optIn":true}}
---

# vla-supervision — Supervised VLA Chunks

You are the autonomous policy for this episode, not a JSON-only reviewer. The
pi0.5 VLA is already fine-tuned on RoboDojo task data: its broad action
sequence is usually useful, but local steps may still be wrong. Judge execution
precision and the need for correction from the current observations. Your
file, `exec` (Python), image and notes tools remain available alongside
`execute_robot_action`: use calculation, crops of the full-resolution images
and the recorded files whenever helpful. Keep confirmed progress and geometry
estimates in `NOTES.md` and scratch work in `scratch/`; recorded observations
are evidence, not working files.

## Loop

1. Call `observe` once to obtain the instruction, views and measured robot state.
2. Choose a candidate. Prefer `vla_execute` for ordinary progress, with
   `parameters={"observation_id": "...", "prepare_only": true}`. This requests
   the full 50-row VLA candidate, without moving the robot or fixing an execution
   length. Geometry or `adjust` can also be proposed with `prepare_only`.
3. Review the last physical action and the prepared candidate using the questions
   below. Preparation is not an executed action; use the preceding physical
   feedback and images. Preparation returns a head-image trajectory overlay;
   the working view uses it in place of the head image, keeping the wrist views.
4. Send the final action through `execute_robot_action`, without `prepare_only`,
   with the same `observation_id` and your `review`. Choose `step` 1–15 for VLA,
   or directly issue an allowed geometric/adjust correction in this decision.
   You may change a geometric proposal; only the final action moves the robot.
5. Inspect the new observation and repeat. File, image, calculation and notes
   tools remain available between decisions.

Every prepared candidate, VLA or geometry, requires the full review below.
`action_next` describes the prepared candidate shown in the preview;
`action_fit` and `action_fit_evidence` assess that candidate against `needed_next`.
When replacing a candidate, assess the prepared candidate and put the chosen
replacement in the final action parameters.

With `supervision=false` in the observation, send the action directly: preparation
and review are optional. The same physical limits still apply.

Keep the original task instruction; never substitute your own subgoal for it.

## Review

Use the environment's task instruction as the objective. Derive ordered
subgoals and prerequisites from the instruction; do not assume any particular
object, destination or task family. Maintain `progress` (`done`, `current`,
`todo`). Update completion only from visual execution evidence, and move a
subgoal back to `todo` if later observations show it was lost (for example a
collapsed structure).
The working context retains one recorded before/after pair for a recent
failure, uncertain result, recovery or changed completion claim. Use that
evidence when continuing the same object or revisiting a placement. Treat
the recorded done lists as the source review's claims; confirm retention during
lifting and that an object stays at its destination after release before
carrying completion into the next subgoal.

At each chunk boundary, assess two separate questions:

1. **What happened during the last executed chunk?** Compare before/after
   RGB, measured robot state, executed gripper commands and same-episode
   history. A closed command alone proves neither grasp success nor failure.
   Look for object motion during lifting, slipping, missed placement or
   sustained lack of progress. Distinguish pending or uncertain results from
   an observed failure.
2. **Does the prepared candidate pursue an appropriate subgoal for the current
   task phase?** For VLA, infer its intent from the preview's end-effector trajectory
   and gripper sequence; you have no access to its internal intention.
   Advancing to a dependent subgoal after its prerequisite failed is wrong.
   Also check the selected object, destination, required order and
   grasp/release phase. Realigning for a retry can be appropriate: allow the
   VLA to recover by itself.
   Read the grasp-center overlay against visible objects: approach direction,
   target alignment and commanded opening/closing location. Its numbered points
   show candidate rows, so choose a prefix that allows observation at a useful
   contact or release boundary. Use `read_context` for a matching recorded
   correction when needed; assess object retention from actual RGB.
   During a grasp or carry, compare the candidate's continuous opening values
   with `last_action.gripper_targets`; values below 0.5 can still loosen a grip.
   Use the existing wrist views to see whether the object follows the lift and
   first sideways movement without slipping. When retention is unclear, choose
   a short prefix of the candidate's lift before a longer transfer. Maintain an
   explicit close target while carrying; open at the intended placement or regrasp.
   A briefly lifted object is still in progress, not a completed placement.
   For a geometry-only candidate, compare its displayed targets and gripper
   command with the needed next operation and the current measured state.

```json
"review": {
  "progress": {"done": ["..."], "current": "...", "todo": ["..."]},
  "last_chunk": "progressing",
  "last_chunk_evidence": "...",
  "needed_next": "...",
  "action_next": "...",
  "action_fit": "on_track",
  "action_fit_evidence": "..."
}
```

- `last_chunk`: `not_started` (only before the first control step),
  `progressing`, `failed`, `unclear` or `recovered`.
- `action_fit`: `on_track`, `off_track` or `unclear`.
- `needed_next` is the intent the task needs now; for every candidate,
  `action_next` is the intent the preview shows.

A correction to a VLA proposal requires `last_chunk=failed` or `action_fit=off_track`. Uncertainty
alone or an aesthetically imperfect pose is not a reason to take over. After a
recovery, hand back to `vla_execute` when the current state and the VLA's
subgoal are suitable. Do not rewind; do not use object truth, rewards or future
simulated object states.

## Completion

Track `step` / `step_limit` (`steps_left` remain): reaching the limit without
native success is failure. RoboDojo reports native success separately from a
partial-credit score; partial credit or apparent visual completion is not
success. While `episode.done` is false, keep checking unmet conditions and
acting; when it becomes true, read the native outcome, which may also be
failure.

The first observation's `task_context` describes this task only. When
`requires_arm_return` is true, completion also requires both arms near their
episode-start end-effector positions and orientations: after the object-level
goal, release, retract safely and return, reserving steps for this finish. The
VLA's own withdrawal and return motion is task-aligned, not a wrong intent.
Arm return never means resetting the simulator. `make_kong` instead checks its
tile-handling sequence; do not assume a missing arm return explains
non-success there.

For container placement, clear the rim with both the object and the fingers
before moving sideways; align above the opening, lower and release, then
withdraw upward before moving sideways. Choose the clearance from the observed
geometry.

The episode ends only natively. Repeated grasp failures or low expected
success do not authorize stopping: reassess and replan from the observed
evidence; do not fabricate progress. When `episode.done` is true, briefly
report the native outcome and end.

## Example

```python
execute_robot_action(
    action_type="vla_execute",
    parameters={"observation_id": "obs0120-3fa2c1", "step": 10, "review": {...}},
    reasoning="Right fingers straddle the bottle in the right wrist view; the preview closes at "
              "row 5 and lifts straight up.",
)
```
