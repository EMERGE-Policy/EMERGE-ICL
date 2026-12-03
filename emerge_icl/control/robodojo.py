"""RoboDojo actions: supervised pi0.5 chunks and bounded corrections on two ARX X5 arms.

The action names follow the LIBERO embodiment (``vla_execute``, ``move_linear``,
``move_to_pose``, ``set_gripper``), with per-arm ``left`` / ``right`` targets.
With supervision enabled, prepare_only displays a candidate without moving.
The next decision supplies the common candidate review and executes a VLA prefix or a
bounded correction. A correction to a VLA proposal requires a failed chunk or
an off-track preview. VLA and geometric candidates require the same review fields.
Execution returns the next observation; preparing its candidate is explicit.
"""

from __future__ import annotations

import json
import uuid
from copy import deepcopy
from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation

from emerge_icl.backends.robodojo.tasks import task_context
from emerge_icl.control.settings import ControlMethod
from emerge_icl.preview.kinematics import ARMS
from emerge_icl.review.protocol import (
    ActionRejected,
    require_action,
    validate_review,
    validate_step_count,
)
from robot.mujoco_simulation.pose_utils import PoseUtils

MAX_VLA_STEPS = 15
MAX_CORRECTION_STEPS = 5
POSE_POSITION_TOL_M = 0.001
POSE_ROTATION_TOL_RAD = 0.01
_GRIPPER = {"open": 1.0, "close": 0.0}


def _vector(spec: dict, key: str, length: int = 3) -> np.ndarray:
    try:
        return PoseUtils.vector(spec.get(key, [0.0] * length), name=key, length=length)
    except ValueError as exc:
        raise ActionRejected(str(exc)) from None


def _gripper_command(spec: dict, arm: str) -> str:
    command = spec.get("gripper", "keep")
    require_action(command in ("open", "close", "keep"), f"{arm}.gripper must be open, close or keep")
    return command


def parse_adjust(adjust: Any, limits) -> dict:
    require_action(isinstance(adjust, dict) and bool(adjust) and set(adjust) <= set(ARMS),
           "adjust maps left and/or right to an offset")
    offsets = {}
    for arm in ARMS:
        spec = adjust.get(arm, {})
        require_action(isinstance(spec, dict), f"adjust.{arm} must be an object")
        delta, rotation = _vector(spec, "delta_m"), _vector(spec, "delta_axis_angle")
        require_action(np.linalg.norm(delta) <= limits.max_offset_m + 1e-9, f"{arm} adjust exceeds {limits.max_offset_m} m")
        require_action(np.linalg.norm(rotation) <= limits.max_rotation_rad + 1e-9,
               f"{arm} adjust exceeds {limits.max_rotation_rad} rad")
        offsets[arm] = dict(delta_m=delta, delta_axis_angle=rotation, gripper=_gripper_command(spec, arm))
    return offsets


def parse_arm_targets(action_type: str, params: dict, arms: dict, limits, gripper_targets=None) -> dict:
    """Bounded per-arm pose targets; an omitted arm holds its measured pose."""
    require_action(any(arm in params for arm in ARMS), f"{action_type} needs a left and/or right target")
    targets = {}
    for arm in ARMS:
        now = arms[arm]
        keep = gripper_targets[arm] if gripper_targets is not None else now["gripper"]
        position = np.asarray(now["position_m"], float)
        orientation = Rotation.from_quat(now["orientation_quat"])
        spec = params.get(arm)
        if spec is None:
            targets[arm] = dict(position_m=position, orientation_quat=orientation.as_quat(), gripper=keep)
            continue
        if action_type == "set_gripper":
            spec = {"gripper": spec} if isinstance(spec, str) else spec
            require_action(isinstance(spec, dict) and spec.get("gripper", spec.get("command")) in _GRIPPER,
                   f"set_gripper.{arm} must be open or close")
            command = spec.get("gripper", spec.get("command"))
            targets[arm] = dict(position_m=position, orientation_quat=orientation.as_quat(), gripper=_GRIPPER[command])
            continue
        require_action(isinstance(spec, dict), f"{arm} must be an object")
        if action_type == "move_linear":
            target_position = position + _vector(spec, "delta_m")
            target_rotation = Rotation.from_rotvec(_vector(spec, "delta_axis_angle")) * orientation
        else:
            require_action("position_m" in spec, f"{arm}.position_m is required")
            target_position = _vector(spec, "position_m")
            try:
                resolved = PoseUtils.resolve_orientation(spec)
            except ValueError as exc:
                raise ActionRejected(f"{arm}: {exc}") from None
            target_rotation = orientation if resolved is None else Rotation.from_quat(resolved)
        distance = float(np.linalg.norm(target_position - position))
        angle = float((target_rotation * orientation.inv()).magnitude())
        require_action(distance <= limits.max_offset_m + 1e-9,
               f"{arm} target is {distance:.3f} m away; one action moves at most {limits.max_offset_m} m")
        require_action(angle <= limits.max_rotation_rad + 1e-9,
               f"{arm} target rotates {angle:.3f} rad; one action rotates at most {limits.max_rotation_rad} rad")
        command = _gripper_command(spec, arm)
        targets[arm] = dict(position_m=target_position, orientation_quat=target_rotation.as_quat(),
                            gripper=keep if command == "keep" else _GRIPPER[command])
    return targets


def _round(values, digits: int) -> list[float]:
    return [round(float(v), digits) for v in values]


def pose_view(pose: dict) -> dict:
    return dict(position_m=_round(pose["position_m"], 4),
                orientation_quat=[float(v) for v in pose["orientation_quat"]],
                orientation_euler=_round(Rotation.from_quat(pose["orientation_quat"]).as_euler("xyz"), 3),
                gripper=round(float(pose["gripper"]), 3),
                **({"grasp_center_m": _round(pose["grasp_center_m"], 4)} if "grasp_center_m" in pose else {}))


def pose_residual(targets: dict, arms: dict) -> dict:
    """Error against the fixed targets, using the latest measured link6 poses."""
    return {arm: dict(
        position_m=float(np.linalg.norm(np.asarray(target["position_m"]) - arms[arm]["position_m"])),
        rotation_rad=float((Rotation.from_quat(target["orientation_quat"]) *
                            Rotation.from_quat(arms[arm]["orientation_quat"]).inv()).magnitude()))
        for arm, target in targets.items()}


class RoboDojoActionController:
    """Translate Emerge actions into native RoboDojo control steps."""

    def __init__(self, environment: Any, *, vla_executor: Any, supervision: bool = True, method: dict | None = None) -> None:
        self._environment = environment
        self._vla = vla_executor
        self.method = ControlMethod(**method) if method is not None else None
        self.supervision = self.method.review if self.method is not None else supervision
        self.preview_enabled = self.method.preview if self.method is not None else True
        self._prepared = None
        self.observation_id = ""
        self._views: list[dict] = []
        self._last_action: dict[str, Any] | None = None
        self._previous: dict[str, Any] | None = None
        self._chunk_file: str | None = None

    def start(self) -> None:
        """Publish the initial observation; the Agent requests the first candidate."""
        self._refresh()
        self._environment._ready = True
        self._environment.write_evaluation_status()

    def _prepare(self, action_type: str, params: dict) -> None:
        env = self._environment
        proposed = {k: deepcopy(v) for k, v in params.items()
                    if k not in {"prepare_only", "observation_id", "review", "step", "steps"}}
        if action_type == "vla_execute":
            instruction = params.get("instruction", params.get("prompt"))
            require_action(instruction in (None, env.obs["instruction"]),
                   "the VLA always runs on the benchmark instruction; omit instruction")
            if params.get("adjust") is not None:
                parse_adjust(params["adjust"], env.limits)
            if self._vla.chunk is None:
                if self.preview_enabled:
                    self._vla.propose()
                else:
                    self._vla.propose(compute_kinematics=False)
                require_action(self._vla.chunk is not None, "VLA candidate unavailable")
                np.savez_compressed(env.observation_dir / "vla_chunk.npz", joints=self._vla.chunk)
                if self.preview_enabled:
                    (env.observation_dir / "vla_preview.json").write_text(json.dumps(self._vla.chunk_poses), encoding="utf-8")
                    self._chunk_file = str(env.observation_dir / "vla_preview.json")
            preview = {"kind": "kinematic_vla", "file": self._chunk_file,
                       "notice": "Full 50-row unadjusted VLA candidate; execution length is chosen in the next decision."}
            poses = self._vla.chunk_poses
        else:
            targets = parse_arm_targets(action_type, params, env.obs["arms"], env.limits,
                                        (self._last_action or {}).get("gripper_targets"))
            for arm, pose in targets.items():
                pose["grasp_center_m"] = env.kinematics.grasp_center(arm, pose)
            poses = [{arm: pose_view(pose) for arm, pose in targets.items()}]
            preview = {"kind": "geometric_targets", "targets": poses[0]}
        self._prepared = dict(observation_id=self.observation_id, action_type=action_type, parameters=proposed)
        if self.preview_enabled:
            preview.update(env.publish_candidate(poses, kind=preview["kind"]))
            self._prepared["preview"] = preview
        if action_type == 'vla_execute':
            self._prepared['candidate_file'] = str(env.observation_dir / 'vla_chunk.npz')

    def execute(self, action_type: str, params: dict[str, Any], *,
                cancel_check: Callable[[], str | None] | None = None) -> str:
        handlers = {"vla_execute": self._vla_execute, "move_linear": self._correct,
                    "move_to_pose": self._correct, "set_gripper": self._correct}
        if action_type == "observe":
            return "Observation returned; no physical step.\n" + json.dumps(self.observation(), separators=(",", ":"), ensure_ascii=False)
        handler = handlers.get(action_type)
        if handler is None:
            return f"Unknown action type: {action_type!r}"
        env = self._environment
        if env.done:
            return "Failed: the RoboDojo episode has ended; no further actions are accepted."
        before = dict(observation_id=self.observation_id, step=env.step_id,
                      arms={arm: pose_view(env.obs["arms"][arm]) for arm in ARMS},
                      images=[v["image_path"] for v in self._views])
        try:
            params = dict(params or {})
            require_action(params.get("observation_id") == self.observation_id,
                   f"observation_id must be the latest one ({self.observation_id})")
            prepare = params.pop("prepare_only", False)
            require_action(type(prepare) is bool, "prepare_only must be a boolean")
            if self.method is not None and not self.method.review:
                require_action(not prepare, "This condition executes proposals directly; omit prepare_only")
                require_action(params.get("review") is None, "This condition has no review turn; omit review")
                key = "step" if action_type == "vla_execute" else "steps"
                params[key] = self.method.direct_vla_steps if action_type == "vla_execute" and not params.get("adjust") else self.method.direct_geometry_steps
            if prepare:
                self._prepare(action_type, params)
                packet = {"observation_id": self.observation_id, "step": env.step_id,
                          "prepared_action": self._prepared,
                          "context_images": [dict(self._prepared["preview"]["image"], kind="candidate",
                              observation_id=self.observation_id,
                              key=f"candidate:{self.observation_id}:{self._prepared['preview']['image']['path']}")] if self.preview_enabled else [],
                          "vla_preview": self._vla.preview(self._chunk_file) if self.preview_enabled and action_type == "vla_execute" else None}
                return "Candidate prepared; no physical step. Last executed action is unchanged.\n" + json.dumps(packet, separators=(",", ":"), ensure_ascii=False)
            if self.supervision:
                require_action(self._prepared is not None, "Prepare a candidate before the supervised action")
                candidate_is_vla = self._prepared["action_type"] == "vla_execute" or action_type == "vla_execute"
                params["_override"] = validate_review(params, env.step_id, candidate_is_vla=candidate_is_vla)
                if action_type == "vla_execute":
                    require_action(self._vla.chunk is not None,
                           "Prepare a VLA candidate before executing it")
            else:
                self._prepare(action_type, params)
                params["_override"] = True
            proposal = deepcopy(self._prepared)
            summary = handler(action_type, params, cancel_check)
            if self.method is not None and not self.method.review:
                self._last_action["requested_steps"] = params["step" if action_type == "vla_execute" else "steps"]
                self._last_action["length_source"] = "experiment_fixed_prefix"
        except ActionRejected as exc:
            arms = json.dumps({arm: pose_view(env.obs["arms"][arm]) for arm in ARMS}, separators=(",", ":"))
            return (f"Failed: action rejected, nothing executed: {exc}. Latest observation_id="
                    f"{self.observation_id}, step={env.step_id}, arms={arms}")
        self._last_action["proposal"] = proposal
        self._previous = before
        self._refresh()
        return summary + "\n" + json.dumps(self.observation(), separators=(",", ":"), ensure_ascii=False)

    def _vla_execute(self, action_type: str, params: dict, cancel_check) -> str:
        instruction = params.get("instruction", params.get("prompt"))
        require_action(instruction in (None, self._environment.obs["instruction"]),
               "the VLA always runs on the benchmark instruction; omit instruction")
        offsets = None
        if params.get("adjust") is not None:
            require_action(params["_override"], "adjust requires review.last_chunk=failed or review.action_fit=off_track")
            offsets = parse_adjust(params["adjust"], self._environment.limits)
            step = validate_step_count(params, "step", MAX_CORRECTION_STEPS)
        else:
            step = validate_step_count(params, "step", MAX_VLA_STEPS)
        result = self._vla.execute(step, offsets=offsets, cancel_check=cancel_check)
        self._last_action = dict(action_type=action_type, adjusted=offsets is not None,
                                 executed_steps=result.total_steps, reason=result.reason)
        if result.error_message and result.reason != "interrupted":
            self._last_action["detail"] = result.error_message
        if result.reason == "interrupted":
            return f"Interrupted: {result.error_message or 'action cancelled'}"
        if result.success:
            return f"VLA execution finished: {result.reason}, steps={result.total_steps}."
        return f"VLA execution ended: {result.reason}, steps={result.total_steps}."

    def _correct(self, action_type: str, params: dict, cancel_check) -> str:
        env = self._environment
        require_action(params["_override"], f"{action_type} requires review.last_chunk=failed or review.action_fit=off_track")
        steps = validate_step_count(params, "steps", MAX_CORRECTION_STEPS)
        targets = parse_arm_targets(action_type, params, env.obs["arms"], env.limits,
                                        (self._last_action or {}).get("gripper_targets"))
        # Open/close commands retain their requested settling time. A pure pose
        # command may finish once its measured pose has reached the fixed goal.
        pose_only = action_type != "set_gripper" and all(
            params.get(arm) is None or params[arm].get("gripper", "keep") == "keep" for arm in ARMS)
        continuation = {arm: dict(
            position_m=[float(v) for v in targets[arm]["position_m"]],
            orientation_quat=[float(v) for v in targets[arm]["orientation_quat"]])
            for arm in ARMS if params.get(arm) is not None}
        start, interrupted, reached = env.step_id, None, False
        for _ in range(steps):
            env.step_toward(targets, source="correction")
            residual = pose_residual(targets, env.obs["arms"])
            reached = all(r["position_m"] <= POSE_POSITION_TOL_M and
                          r["rotation_rad"] <= POSE_ROTATION_TOL_RAD for r in residual.values())
            interrupted = cancel_check() if cancel_check else None
            if interrupted or env.done or (pose_only and reached):
                break
        executed = env.step_id - start
        reason = ("interrupted" if interrupted else "goal_reached" if env.success else
                  "environment_done" if env.done else "target_reached" if pose_only and reached else "step_completed")
        self._last_action = dict(action_type=action_type, requested_steps=steps, executed_steps=executed,
                                 target=continuation, reason=reason,
                                 residual_after={a: {k: round(v, 4) for k, v in r.items()}
                                                 for a, r in residual.items()})
        if interrupted:
            return f"Interrupted: {interrupted}"
        moved = ", ".join(f"{arm} to ({', '.join(f'{v:.3f}' for v in targets[arm]['position_m'])}) m"
                          for arm in ARMS if arm in params)
        if action_type == "set_gripper":
            return f"Set gripper command over {executed} step(s)."
        return f"Arms moved toward targets over {executed} step(s): {moved}."

    def _refresh(self) -> None:
        env = self._environment
        executed, states = env.drain_executed()
        self._views = env.publish_observation()
        if self._last_action is not None:
            np.savez_compressed(env.observation_dir / "executed.npz", actions=executed, states=states)
            self._last_action.update(
                gripper_targets={arm: float(executed[-1, column]) for column, arm in ((6, "left"), (13, "right"))},
                executed_gripper_closed={arm: [bool(v < 0.5) for v in executed[:, column]]
                                         for column, arm in ((6, "left"), (13, "right"))},
                record=str(env.observation_dir / "executed.npz"))
        self.observation_id = f"obs{env.step_id:04d}-{uuid.uuid4().hex[:6]}"
        self._prepared = None
        self._vla.chunk, self._vla.chunk_poses = None, []
        self._chunk_file = None
        env.write_evaluation_status()

    def observation(self) -> dict:
        env = self._environment
        observation = dict(
            observation_id=self.observation_id, step=env.step_id, step_limit=env.max_steps,
            steps_left=env.max_steps - env.step_id, sim_time_s=round(env.step_id / env.control_freq, 2),
            episode=dict(done=env.done, success=env.success, score=env.score()),
            arms={arm: pose_view(env.obs["arms"][arm]) for arm in ARMS},
            joints=_round(env.obs["joints"], 4),
            last_action=self._last_action,
            previous_observation=self._previous,
            steps_by_source=dict(env.steps_by_source),
            supervision=self.supervision, prepared_action=deepcopy(self._prepared),
            vla_preview=self._vla.preview(self._chunk_file) if self.preview_enabled and self._prepared and self._prepared["action_type"] == "vla_execute" else None,
            images=[dict(camera=v["name"], path=v["preview_path"], preview_size=v.get("preview_size"),
                         full_resolution=v["image_path"]) for v in self._views],
        )
        if env.step_id == 0 and self._last_action is None:
            observation.update(task=env.task, instruction=env.obs["instruction"],
                               task_context=task_context(env.task))
        return observation
