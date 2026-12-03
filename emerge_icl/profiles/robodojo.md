# RoboDojo Isaac Embodiment

Driver: `robodojo_isaac`

Two ARX X5 arms (not Panda/DROID) in a RoboDojo evaluation episode on Isaac
Sim. The VLA is the official RoboDojo-finetuned pi0.5 checkpoint
(`pi05_base_aloha_full_sim_arx-x5_seed_0`, normalizer `arx_x5_sim`) and always
receives the benchmark instruction. Native control runs at 25 Hz (0.04 s per
step); physics uses RoboDojo's own interpolation and controller. You observe
at action boundaries, not at every physics substep.

## Observation

Every `execute_robot_action` result starts with one line reporting what ran
(for example `VLA execution finished: step_completed, steps=10.`), followed by
the latest observation as JSON:

- `observation_id`: send it back with the next action.
- `step`, `step_limit`, `steps_left`, `sim_time_s`: native control steps.
- `episode`: `done`, `success`, `score` (native outcome; `score` is partial
  credit once the episode ended).
- `arms.left/right`: each arm's **link6** pose in the **shared environment
  frame** (both arms use the same axes): `position_m` in metres,
  `orientation_quat` as XYZW, `orientation_euler` as roll/pitch/yaw in radians
  for inspection and for `move_to_pose`, and `gripper`, the last commanded
  opening (continuous, `0` closed, `1` open). Arm poses are measured; the
  gripper value is a processed native setpoint, not the original requested
  target, a measured finger gap or proof of grasp. `last_action.gripper_targets`
  holds the most recently sent upper-level targets for both arms.
- `joints`: `[left joints 1-6, left opening, right joints 1-6, right opening]`,
  joints in radians.
- `arms.left/right.grasp_center_m`: the configured grasp center computed from
  the measured link6 pose and its rotated local +X offset. Action position
  parameters continue to use link6.
- `vla_preview`: the 50-step chunk returned after a VLA preparation request,
  converted by robot-only forward kinematics into both arms' link6 poses for
  every row, with `gripper_events`, `gripper_opening_range` and
  `max_joint_step_rad`. The kinematics model is checked against the measured
  link6 poses at reset. It describes commanded robot motion only, not contact,
  grasping, objects or future success. `file` holds the same rows as JSON.
- `last_action`: what the previous action actually executed, including the
  executed gripper commands per step and `record`, an `.npz` with the executed
  14D commands and sampled state vectors after each step (measured arm joints plus processed gripper setpoints).
  Geometry also returns `target` (absolute, reusable as the arm parameters of
  `move_to_pose`), `residual_after`, `requested_steps` and `reason`.
- `previous_observation`: the pose summary and image paths from before the
  last action.
- `steps_by_source`: executed control steps by source (`vla`, `vla_adjust`,
  `correction`).
- `images`: `cam_high`, `cam_left_wrist`, `cam_right_wrist`, attached after
  the result in this order as downscaled previews (`preview_size`).
  `full_resolution` is the original image: open it with `read_file`,
  optionally with `region` = [x0, y0, x1, y1] pixels, when detail matters.
  `artifacts/observations/` keeps every observation (images, VLA chunk,
  preview, executed record).
- The first observation adds `task`, `instruction` and `task_context`.

The observation is the complete current state; no other file needs to be read
between actions.

## Supported Actions

With supervision enabled, first request a candidate with `prepare_only=true` and
`observation_id`; this takes zero physical steps. The next decision sends the final
action without `prepare_only`. It needs `observation_id` and `review` (see the
`vla-supervision` skill) in `parameters`.
Every candidate uses the same review: progress, last_chunk, last_chunk_evidence,
needed_next, action_next, action_fit and action_fit_evidence. Assess the prepared
VLA path or geometric targets; put the final chosen action in the action parameters.

| Action | Parameters | Description |
|--------|-----------|-------------|
| `observe` | `{}` | Return the latest observation; nothing moves. |
| `vla_execute` | `step` 1-15 | Run the first `step` rows of the previewed chunk unchanged. |
| `vla_execute` + `adjust` | `step` 1-5, `adjust: {left?, right?}` each `{delta_m, delta_axis_angle, gripper}` | Follow the previewed poses with an offset that ramps to its full value at the last step. |
| `move_linear` | `steps` 1-5, `left?`, `right?` each `{delta_m, delta_axis_angle, gripper}` | Move relative to the measured pose. |
| `move_to_pose` | `steps` 1-5, `left?`, `right?` each `{position_m, orientation_quat \| orientation_euler, gripper}` | Move toward an absolute link6 pose. |
| `set_gripper` | `steps` 1-5, `left?`, `right?` each `"open"` or `"close"` | Change gripper commands while the arms hold their poses. |

- `gripper` is `open`, `close` or `keep` (default). Geometry `keep` retains
  the last requested target, rather than copying processed native feedback. An omitted arm keeps its
  measured pose and gripper command; in `adjust` it stays on the VLA chunk.
- Limits per arm and action: 0.05 m translation and 0.35 rad rotation, from
  the current measured pose (`move_*`, `set_gripper`) or as the full offset
  (`adjust`).
- A pure pose move with `gripper=keep` treats `steps` as a maximum and can end
  after at least one step when both poses are within 1 mm and 0.01 rad of their
  targets. Open/close commands retain their requested duration. Read the actual
  `executed_steps`; pose arrival does not imply object-level success.
- To continue a correction, reuse its returned absolute `target` in
  `move_to_pose`. Independent left/right targets can share one call and the
  same control steps; dependent manipulations still require their observations.
- Spatial `adjust` and the `move_*` / `set_gripper` actions use local damped
  least-squares IK recomputed after every control step: at most 2 cm / 0.1 rad
  in task space and 0.05 rad per joint, with no planner, collision checking or
  teleportation.
- VLA candidates are requested explicitly, cached for the current observation, and
  invalidated by physical execution. The next observation does not automatically
  run the VLA. A rejected action executes nothing and keeps the current candidate.
- `prepared_action` describes the current proposal. Preparation returns its preview
  and one derived head image. The working view uses that overlay in place of
  current head RGB, keeping the wrist views and the preceding `last_action`.
- `supervision` is enabled by default. When false, one request prepares and executes
  directly, with the same VLA and geometry capabilities and physical limits.

## Physical Notes

- A slip or collision during a long prefix is seen only at the next
  observation.
- X5 `grasp_center_m = link6.position + link6.rotation @ [gripper_bias, 0, 0]`.
  The configured 0.145 m lies along local +X between the two finger pads;
  it rotates with the wrist, rather than being a world-Z height correction.
- `prepared_action.preview` includes grasp-center keyframes and a head-image
  overlay. L/cyan and R/magenta trace each arm; 0 is measured, rows 1–15 are
  solid, later rows dashed, C/O mark commanded close/open transitions.
  Geometric candidates show current/target endpoints, not an IK rollout.
  VLA images depict the unadjusted candidate. A gripper-only `adjust` keeps
  all original candidate arm joint commands; spatial adjustments still use IK. Full coordinates and camera
  calibration are in `projection_file`; original RGB remains in `images`.
- There is no reset, rollback, second simulator connection, object truth,
  reward query or physics preview.
