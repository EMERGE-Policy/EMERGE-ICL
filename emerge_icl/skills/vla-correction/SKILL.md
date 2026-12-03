---
name: vla-correction
description: Correct the VLA after an observed execution failure or a misaligned next intent - offset its own path with adjust, or take over briefly with bounded move_linear, move_to_pose and set_gripper actions, then hand back to vla_execute.
metadata: {"Emerge":{"always":true,"optIn":true}}
---

# vla-correction — Correcting the VLA

A correction to a VLA proposal requires an observed execution failure or a
misaligned next intent (`review.last_chunk=failed` or `review.action_fit=off_track`,
see `vla-supervision`). Review geometry-only proposals using the common review
fields. Hand back to `vla_execute` when suitable.

## Correction Forms

- **`vla_execute` + `adjust`** (`step` 1-5): follow the VLA's own previewed
  poses with a per-arm offset (`delta_m`, `delta_axis_angle` in the shared
  environment frame) that ramps to its full value at the last step, and a
  gripper override `keep`, `open` or `close`. Limits per arm: 0.05 m and
  0.35 rad. A zero offset with `keep`, or an omitted arm, keeps that arm on the
  VLA trajectory; it does not freeze the arm. `keep` preserves the VLA's
  continuous gripper opening. If all spatial offsets are zero, the executor
  keeps the original VLA joint commands and changes only the requested gripper
  columns; the existing 1–5 step correction limit still applies.
- **`move_linear`** (`steps` 1-5): a target relative to the measured pose.
- **`move_to_pose`** (`steps` 1-5): an absolute link6 target. Copy the
  measured `orientation_quat` or `orientation_euler` to keep the orientation.
- **`set_gripper`** (`steps` 1-5): open or close a gripper while the arm holds
  its measured pose.

Each target must stay within 0.05 m and 0.35 rad of the arm's current measured
pose. An omitted arm holds its measured pose and gripper command.

## Execution

Corrections use local damped least-squares IK, recomputed after every real
control step: task increments at most 2 cm / 0.1 rad and joint increments at
most 0.05 rad. There is no planning, collision checking or teleportation. A
requested target is not evidence of arrival or contact: inspect the next RGB
views and measured pose. `last_action.target` gives the absolute pose actually
requested; `residual_after` gives the remaining pose error after execution.

When continuing the same correction, reuse `last_action.target` with
`move_to_pose` and the new observation ID. Recompute the target when the object
or objective changes; repeatedly applying the original relative offset would
move the goal again. Check the measured residual and object motion to decide
whether to continue, change the grasp or return to VLA.
The returned target contains pose fields; continuing it defaults to
`gripper=keep`. Use `open` or `close` when changing the finger command, and
`keep` to retain the last requested target, including on an omitted arm.
`last_action.gripper_targets` records those targets. The native `arms.gripper`
feedback may be an intermediate setpoint and is not the stored command intent.

Pure pose moves with `gripper=keep` execute at least one control step, then
finish early when both targets are within 1 mm and 0.01 rad. `steps` is their
maximum; read `executed_steps` and `reason`. Open/close commands retain the
requested step count. Reaching a robot pose does not establish a grasp or
placement result.

For independent left/right movements such as returning both clear arms, put
both arm targets in one `move_to_pose` or `move_linear` call. Both arms share
the same control steps. Use separate actions when one depends on the other's
observed outcome, such as releasing the donor grip during a handoff.

Use `grasp_center_m` and the candidate head overlay to align the grasp region
with the object. X5's center is link6.position plus link6.rotation applied to
`[gripper_bias, 0, 0]` (configured bias 0.145 m). To place that center at a
chosen point, subtract the offset rotated by the target orientation when
computing `move_to_pose.position_m`, which still controls link6. Inspect the
`full_resolution` wrist image with `read_file` and a `region` for contact detail.

Validation rejections execute nothing and can be corrected in the same
episode.
