"""pi0.5 chunk executor for the RoboDojo Isaac environment.

Every RoboDojo observation gets one fresh 50-step chunk. The agent reviews its
end-effector preview and runs a bounded prefix, optionally with a local offset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation

from emerge_icl.backends.robodojo.environment import command_to_row
from emerge_icl.preview.kinematics import ARMS


@dataclass(slots=True)
class VLAResult:
    success: bool
    total_steps: int
    reason: str
    error_message: str | None = None
    last_gripper_command: float | None = None

CHUNK_SHAPE = (50, 14)
_GRIPPER = {"open": 1.0, "close": 0.0}


def adjusted_targets(chunk_poses: list[dict], steps: int, offsets: dict) -> list[dict]:
    """Per-step targets that follow the chunk with offsets ramping to full value."""
    targets = []
    for index, pose in enumerate(chunk_poses[:steps]):
        weight = (index + 1) / steps
        step_targets = {}
        for arm in ARMS:
            offset, planned = offsets[arm], pose[arm]
            rotation = Rotation.from_rotvec(weight * offset["delta_axis_angle"]) * Rotation.from_quat(
                planned["orientation_quat"])
            gripper = planned["gripper"] if offset["gripper"] == "keep" else _GRIPPER[offset["gripper"]]
            step_targets[arm] = dict(position_m=np.asarray(planned["position_m"]) + weight * offset["delta_m"],
                                     orientation_quat=rotation.as_quat(), gripper=gripper)
        targets.append(step_targets)
    return targets


class RoboDojoVLAExecutor:
    """Request, preview and execute pi0.5 chunks through the env's policy client."""

    def __init__(self, environment: Any, *, config: dict[str, Any] | None = None) -> None:
        self._environment = environment
        self.config = dict(config or {})
        self.chunk: np.ndarray | None = None
        self.chunk_poses: list[dict] = []

    def propose(self, *, compute_kinematics: bool = True) -> None:
        """Infer a fresh chunk for the latest observation, or clear it once the episode ended."""
        env = self._environment
        self.chunk, self.chunk_poses = None, []
        if env.done:
            return
        timeout_s = float(self.config.get("request_timeout_s", 900.0))
        chunk = np.stack([command_to_row(command)
                          for command in self._infer(env.policy_client, env.obs["raw"], timeout_s=timeout_s)])
        if chunk.shape != CHUNK_SHAPE or not np.isfinite(chunk).all():
            raise ValueError(f"expected a finite {CHUNK_SHAPE} chunk, got {chunk.shape}")
        # Native execution clips the continuous gripper opening to [0, 1].
        chunk[:, [6, 13]] = np.clip(chunk[:, [6, 13]], 0.0, 1.0)
        self.chunk = chunk
        self.chunk_poses = env.kinematics.chunk_poses(chunk) if compute_kinematics else []

    @staticmethod
    def _infer(client: Any, observation: dict, *, timeout_s: float | None = None) -> list:
        """One atomic INFER request (update_obs + get_action under the server's model lock).

        Separate update_obs / get_action calls could interleave with another
        episode sharing the same policy server and return its chunk. The
        timeout covers the first request of a fresh server, which includes
        JAX compilation and can exceed the client's 120 s default.
        """
        inner = getattr(client, "_client", None)
        if inner is None or not hasattr(inner, "infer"):
            client.call(func_name="update_obs", obs=observation)
            return client.call(func_name="get_action")
        ids = dict(trial_id=client.trial_id, action_case_id=client.action_case_id,
                   repeat_index=client.repeat_index, step=client._step)
        if hasattr(inner, "request"):
            from client_server.ws.protocol.messages import MessageType
            request = inner.request(MessageType.INFER, {"observation": observation}, timeout_s=timeout_s, **ids)
        else:
            request = inner.infer(observation, **ids)
        response = client._run(request)
        client._step += 1
        return response.payload["actions"]

    def execute(self, step: int, *, offsets: dict | None = None,
                cancel_check: Callable[[], str | None] | None = None) -> VLAResult:
        """Run the first ``step`` rows, optionally following them with per-arm offsets."""
        env = self._environment
        if self.chunk is None:
            return VLAResult(False, 0, "no_chunk", "no VLA chunk is available")
        start, residual = env.step_id, None
        spatial_adjust = offsets is not None and any(
            np.any(o["delta_m"]) or np.any(o["delta_axis_angle"]) for o in offsets.values())
        if spatial_adjust and not self.chunk_poses:
            self.chunk_poses = env.kinematics.chunk_poses(self.chunk)
        plan = adjusted_targets(self.chunk_poses, step, offsets) if spatial_adjust else self.chunk[:step].copy()
        if offsets is not None and not spatial_adjust:
            for arm, column in (("left", 6), ("right", 13)):
                if offsets[arm]["gripper"] != "keep":
                    plan[:, column] = _GRIPPER[offsets[arm]["gripper"]]
        for item in plan:
            if not spatial_adjust:
                env.step(item, source="vla" if offsets is None else "vla_adjust")
            else:
                residual = env.step_toward(item, source="vla_adjust")
            reason = cancel_check() if cancel_check else None
            if reason:
                return VLAResult(False, env.step_id - start, "interrupted", reason)
            if env.done:
                break
        steps = env.step_id - start
        if env.success:
            result = VLAResult(True, steps, "goal_reached")
        elif env.done:
            result = VLAResult(False, steps, "environment_done")
        else:
            result = VLAResult(True, steps, "step_completed")
        result.error_message = None if residual is None else f"residual_before_last_step={residual}"
        return result

    def preview(self, chunk_file: str | None = None) -> dict | None:
        """End-effector view of every row of the current chunk, with gripper and joint diagnostics.

        Robot kinematics only: it predicts nothing about contact or objects.
        """
        if self.chunk is None:
            return None

        def row(pose: dict) -> list[float]:
            quaternion = [round(float(v), 4) for v in pose["orientation_quat"]]
            euler = Rotation.from_quat(pose["orientation_quat"]).as_euler("xyz")
            return [*(round(float(v), 3) for v in pose["position_m"]), *quaternion,
                    *(round(float(v), 2) for v in euler), round(float(pose["gripper"]), 2)]

        events = {}
        for column, arm in ((6, "left"), (13, "right")):
            closed = np.r_[self._environment.obs["arms"][arm]["gripper"], self.chunk[:, column]] < 0.5
            switches = np.flatnonzero(closed[1:] != closed[:-1]) + 1
            events[arm] = [f"{'close' if closed[i] else 'open'}@{int(i)}" for i in switches]
        joints = self.chunk[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]]
        return dict(
            format="row n (1-based): left/right = [x, y, z, qx, qy, qz, qw, roll, pitch, yaw (rad), gripper opening]",
            rows=[dict(left=row(pose["left"]), right=row(pose["right"])) for pose in self.chunk_poses],
            gripper_events=events,
            gripper_opening_range=dict(left=[round(float(self.chunk[:, 6].min()), 3), round(float(self.chunk[:, 6].max()), 3)],
                                       right=[round(float(self.chunk[:, 13].min()), 3), round(float(self.chunk[:, 13].max()), 3)]),
            max_joint_step_rad=round(float(np.abs(np.diff(joints, axis=0)).max()), 4),
            file=chunk_file)

    def close(self) -> None:
        """The policy client belongs to the environment, which closes it."""
