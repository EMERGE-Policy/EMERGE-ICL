"""URDF forward kinematics and bounded damped-least-squares steps for the X5 arms.

Robot geometry only: nothing here reads scene objects or advances physics.
Poses use metres and XYZW quaternions in the RoboDojo environment frame, the
same convention as ``robot.mujoco_simulation.pose_utils.PoseUtils``.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

ARMS = ("left", "right")


def homogeneous(position, quaternion_xyzw) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(np.asarray(quaternion_xyzw, float)).as_matrix()
    matrix[:3, 3] = position
    return matrix


def split_pose(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return matrix[:3, 3].copy(), Rotation.from_matrix(matrix[:3, :3]).as_quat()


def wxyz_to_xyzw(quaternion_wxyz) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion_wxyz, float)
    return np.array([x, y, z, w])


@dataclass(frozen=True)
class MotionLimits:
    """Per-command and per-control-step bounds for agent-authored arm motion."""

    max_offset_m: float = 0.05
    max_rotation_rad: float = 0.35
    ik_step_m: float = 0.02
    ik_step_rad: float = 0.1
    joint_step_rad: float = 0.05
    damping: float = 0.05


@dataclass(frozen=True)
class _Joint:
    name: str
    origin: np.ndarray
    axis: np.ndarray
    moving: bool


class ArmChain:
    """Serial chain from ``base`` to ``tip`` parsed from a URDF."""

    def __init__(self, urdf_path: str, joint_names, base: str, tip: str):
        joints = {j.find("child").get("link"): j for j in ET.parse(urdf_path).getroot().iter("joint")}
        chain: list[_Joint] = []
        link = tip
        while link != base:
            element = joints[link]
            origin = element.find("origin")
            xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
            transform = np.eye(4)
            transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            transform[:3, 3] = xyz
            axis_element = element.find("axis")
            axis = np.array([float(v) for v in axis_element.get("xyz").split()]) if axis_element is not None else np.array([1.0, 0, 0])
            kind = element.get("type")
            if kind not in ("fixed", "revolute", "continuous"):
                raise ValueError(f"unsupported joint type {kind!r} in arm chain")
            chain.append(_Joint(element.get("name"), transform, axis / np.linalg.norm(axis), kind != "fixed"))
            link = element.find("parent").get("link")
        self.joints = chain[::-1]
        self.joint_names = list(joint_names)
        moving = [j.name for j in self.joints if j.moving]
        if moving != self.joint_names and sorted(moving) != sorted(self.joint_names):
            raise ValueError(f"URDF arm joints {moving} differ from configured joints {self.joint_names}")
        self._order = [self.joint_names.index(name) for name in moving]

    def forward(self, q) -> tuple[np.ndarray, np.ndarray]:
        """Tip transform in the base frame and the 6xN geometric Jacobian."""
        q = np.asarray(q, float)
        if q.shape != (len(self.joint_names),) or not np.isfinite(q).all():
            raise ValueError("invalid arm joint vector")
        values = iter(q[self._order])
        transform = np.eye(4)
        axes, origins = [], []
        for joint in self.joints:
            transform = transform @ joint.origin
            if joint.moving:
                axes.append(transform[:3, :3] @ joint.axis)
                origins.append(transform[:3, 3].copy())
                motion = np.eye(4)
                motion[:3, :3] = Rotation.from_rotvec(joint.axis * next(values)).as_matrix()
                transform = transform @ motion
        tip = transform[:3, 3]
        jacobian = np.zeros((6, len(self.joint_names)))
        for column, axis, origin in zip(self._order, axes, origins):
            jacobian[:3, column] = np.cross(axis, tip - origin)
            jacobian[3:, column] = axis
        return transform, jacobian


class DualArmKinematics:
    """Kinematics of both target X5 arms of a live RoboDojo environment."""

    def __init__(self, env, limits: MotionLimits):
        self.manager = env.robot_manager
        self.limits = limits
        self.robots = {r.arm_name.split("_")[0]: r for r in self.manager.robot_list if r.type == "target"}
        if set(self.robots) != set(ARMS):
            raise ValueError("expected left and right target arms")
        self.chains = {arm: ArmChain(r.urdf_path, r.arm_joints_name, r.base_link, r.ee_link_name)
                       for arm, r in self.robots.items()}

    def grasp_center(self, arm: str, pose: dict) -> list[float]:
        """Configured X5 grasp point, expressed in the same frame as link6."""
        offset = Rotation.from_quat(pose["orientation_quat"]).apply(
            [self.robots[arm].gripper_bias, 0.0, 0.0])
        return (np.asarray(pose["position_m"]) + offset).tolist()

    def _base(self, arm: str) -> np.ndarray:
        robot = self.robots[arm]
        pose = np.asarray(self.manager.get_link_pose(robot, robot.base_link, is_relative=True)[0], float)
        return homogeneous(pose[:3], wxyz_to_xyzw(pose[3:]))

    def _joints(self, arm: str) -> np.ndarray:
        return np.asarray(self.manager.get_joint(self.robots[arm])[0], float)

    def verify(self, position_tol_m: float = 0.002, rotation_tol_rad: float = 0.01) -> None:
        """Model check: URDF FK must reproduce the simulator's measured link pose."""
        for arm, robot in self.robots.items():
            model = self._base(arm) @ self.chains[arm].forward(self._joints(arm))[0]
            measured = np.asarray(self.manager.get_real_endpose(robot)[0], float)
            offset = np.linalg.norm(model[:3, 3] - measured[:3])
            angle = (Rotation.from_matrix(model[:3, :3]) *
                     Rotation.from_quat(wxyz_to_xyzw(measured[3:])).inv()).magnitude()
            if offset > position_tol_m or angle > rotation_tol_rad:
                raise RuntimeError(f"{arm} arm model mismatch: {offset:.4f} m, {angle:.4f} rad")

    def chunk_poses(self, chunk: np.ndarray) -> list[dict[str, dict]]:
        """End-effector poses commanded by each row of a 14D joint chunk."""
        bases = {arm: self._base(arm) for arm in ARMS}
        poses = []
        for row in np.asarray(chunk, float):
            entry = {}
            for arm, offset in (("left", 0), ("right", 7)):
                position, quaternion = split_pose(bases[arm] @ self.chains[arm].forward(row[offset:offset + 6])[0])
                entry[arm] = dict(position_m=position.tolist(), orientation_quat=quaternion.tolist(),
                                  gripper=float(row[offset + 6]))
                entry[arm]["grasp_center_m"] = self.grasp_center(arm, entry[arm])
            poses.append(entry)
        return poses

    def step_toward(self, targets: dict[str, dict]) -> tuple[np.ndarray, dict]:
        """One bounded DLS joint update per arm toward its target pose."""
        row, residual = [], {}
        lim = self.limits
        for arm in ARMS:
            robot, target = self.robots[arm], targets[arm]
            q = self._joints(arm)
            base = self._base(arm)
            tip, jacobian = self.chains[arm].forward(q)
            current = base @ tip
            spatial = np.zeros((6, 6))
            spatial[:3, :3] = spatial[3:, 3:] = base[:3, :3]
            jacobian = spatial @ jacobian
            goal = homogeneous(target["position_m"], target["orientation_quat"])
            dp = goal[:3, 3] - current[:3, 3]
            dr = Rotation.from_matrix(goal[:3, :3] @ current[:3, :3].T).as_rotvec()
            residual[arm] = dict(position_m=round(float(np.linalg.norm(dp)), 4),
                                 rotation_rad=round(float(np.linalg.norm(dr)), 4))
            dp *= min(1.0, lim.ik_step_m / max(np.linalg.norm(dp), 1e-12))
            dr *= min(1.0, lim.ik_step_rad / max(np.linalg.norm(dr), 1e-12))
            error = np.r_[dp, dr]
            delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + lim.damping**2 * np.eye(6), error)
            key = self.manager.robot_key[self.manager.robot_list.index(robot)]
            bounds = key.data.soft_joint_pos_limits[0, robot.arm_joint_indices].cpu().numpy()
            low = np.maximum(bounds[:, 0], q - lim.joint_step_rad)
            high = np.minimum(bounds[:, 1], q + lim.joint_step_rad)
            row.extend([*np.clip(q + delta, low, high).tolist(), float(np.clip(target["gripper"], 0.0, 1.0))])
        return np.asarray(row, np.float32), residual
