"""RoboDojo evaluation environment on Isaac Sim for the Emerge controller.

Runs inside the RoboDojo Isaac Sim environment. The native ``EvalEnv`` is
assembled like ``src/eval_client/main.py``; its policy loop is replaced by
controller actions. Its own ``WsModelClient`` talks to the XPolicyLab Pi_05
server, so VLA inputs match the benchmark.

Like ``MujocoEvalEnvManager``, the manager owns the benchmark lifecycle
(reset, step limit, success and score), publishes
``artifacts/observations/observation.json`` and writes the evaluation status.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from emerge_icl.preview.kinematics import ARMS, DualArmKinematics, MotionLimits, wxyz_to_xyzw
from emerge_icl.preview.robodojo import candidate_overlay

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
_CAMERA_ALIASES = {
    "cam_high": ("cam_high", "cam_head", "head_camera", "top_camera"),
    "cam_left_wrist": ("cam_left_wrist", "left_camera"),
    "cam_right_wrist": ("cam_right_wrist", "right_camera"),
}
STATUS_SCHEMA = "Emerge.robodojo_evaluation_status.v1"


def _launch_app(task: str):
    """Start Kit headless with cameras, as native main.py does."""
    import importlib

    import cv2  # noqa: F401  # Load before Isaac's extension dependency paths.
    import yaml
    from env.global_configs import BENCHMARK, ROOT_DIR
    from isaaclab.app import AppLauncher

    registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    config_path = registry.task_config_path(str(Path(ROOT_DIR) / "task" / BENCHMARK / "config"), task)
    with open(config_path, encoding="utf-8") as stream:
        monitor = bool((yaml.safe_load(stream) or {}).get("Articulation"))
    if monitor:
        from src.eval_client.physx_warning_monitor import get_monitor
        get_monitor().start(enabled=True)
    parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args([])
    args.headless, args.enable_cameras = True, True
    try:
        from env.camera_manager.capture.render_sync import add_zero_delay_kit_args
    except ImportError:
        pass  # RoboDojo before the get_obs frame fix captures as its own native evaluation does
    else:
        add_zero_delay_kit_args(args)
    return AppLauncher(args).app, monitor


def _native_config(task: str, eval_seed: int, server_url: str, monitor: bool):
    import importlib

    from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
    from omegaconf import OmegaConf
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")
    task_config_dir = os.path.join(ROOT_DIR, "task", BENCHMARK, "config")
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
    eval_cfg.update(task_name=task, num_envs=1, device_id=0, eval_batch=False, policy_name="Pi_05",
                    additional_info="emerge", seed=eval_seed, physx_monitor_enabled=monitor)
    run_id = os.environ.setdefault("ROBODOJO_RUN_ID", "emerge")
    url = urlparse(server_url)
    deploy_cfg = dict(policy_name="Pi_05", port=url.port, host=url.hostname, protocol="ws",
                      policy_server_url=server_url, evaluation_id=run_id,
                      trial_id=f"{task}-{run_id}", action_case_id=f"{task}_case", repeat_index=None)
    sections = {key: load_yaml(os.path.join(ENV_CONFIG_PATH, key, eval_cfg["config"][key] + ".yml"))
                for key in ("sim", "scene", "camera", "robot")}
    cfg = OmegaConf.create(dict(
        **sections, eval_cfg=eval_cfg, deploy_cfg=deploy_cfg,
        task_env=load_yaml(registry.task_config_path(task_config_dir, task))))
    OmegaConf.update(cfg, "sim.scene.num_envs", 1, force_add=True)
    cfg = process_randomization(cfg)
    cfg, _ = process_config(cfg, task_name=task)
    cfg.eval_cfg.eval_num = 1
    OmegaConf.update(cfg, "camera.default_frequency",
                     cfg.eval_cfg.observation.get("collect_freq", 0), force_add=True)
    cfg.sim.seed = [0]
    # Corrections use bounded robot-only DLS steps, not the cuRobo planner.
    for robot in cfg.robot.robots:
        robot.need_planner = False
    return cfg


def row_to_command(row: np.ndarray) -> dict[str, np.ndarray]:
    """14D ``[left joints, left gripper, right joints, right gripper]`` to a native action dict."""
    command = {}
    for arm, offset in (("left", 0), ("right", 7)):
        command[f"{arm}_arm_joint_state"] = np.asarray(row[offset:offset + 6], np.float32)
        command[f"{arm}_ee_joint_state"] = np.asarray(row[offset + 6:offset + 7], np.float32)
    return command


def command_to_row(command: dict[str, Any]) -> np.ndarray:
    return np.concatenate([np.r_[np.asarray(command[f"{arm}_arm_joint_state"], float).reshape(-1),
                                 np.asarray(command[f"{arm}_ee_joint_state"], float).reshape(-1)]
                           for arm in ARMS]).astype(np.float32)




class IsaacEnvManager:
    """Native reset, observations and control steps for one RoboDojo layout."""

    def __init__(
        self,
        *,
        robodojo_config: dict[str, Any] | None = None,
        camera_config: dict[str, Any] | None = None,
        vla_config: dict[str, Any] | None = None,
        motion_config: dict[str, Any] | None = None,
        evaluation_config: dict[str, Any] | None = None,
        workspace: str | Path | None = None,
    ) -> None:
        config = dict(robodojo_config or {})
        self.task = str(config.get("task", "build_tower"))
        self.layout_id = int(config.get("layout_id", 0))
        self.eval_seed = int(config.get("eval_seed", 0))
        self.workspace = Path(workspace or Path.cwd()).expanduser().resolve()
        self.limits = MotionLimits(**(motion_config or {}))
        self._preview_max_edge = int((camera_config or {}).get("preview_max_edge", 480))
        evaluation = dict(evaluation_config or {})
        status_path = str(evaluation.get("status_path", "")).strip()
        self._status_path = Path(status_path).expanduser().resolve() if status_path else None
        self._metadata = dict(evaluation.get("metadata") or {}, task=self.task,
                              layout_id=self.layout_id, eval_seed=self.eval_seed)
        server_url = str((vla_config or {}).get("server_url", "ws://localhost:18830"))
        self.app, monitor = _launch_app(self.task)
        from src.eval_client import eval_env
        self.env = eval_env.create_eval_env(_native_config(self.task, self.eval_seed, server_url, monitor), self.app)
        # The manager records one video frame per control step itself.
        self.env._stream_vision = lambda *args, **kwargs: None
        self.kinematics: DualArmKinematics | None = None
        self.step_id = 0
        self.success = self.done = False
        self.steps_by_source: Counter[str] = Counter()
        # Executed rows and resulting states since the last drain_executed() call.
        self._executed: list[tuple[np.ndarray, np.ndarray]] = []
        self.obs: dict[str, Any] = {}
        self._connected = False
        self._ready = False
        self._error: str | None = None
        self._revision = 0
        self._video = None

    # ---- lifecycle -------------------------------------------------------------------

    def create(self) -> None:
        try:
            self.env.reset(seed=[self.layout_id])
            self._register_native_checks()
            self.kinematics = DualArmKinematics(self.env, self.limits)
            self.kinematics.verify()
        except Exception as exc:
            self.mark_error("invalid_native_layout" if type(exc).__name__ == "UnStableError"
                            else f"reset_error:{type(exc).__name__}")
            raise
        self._connected = True
        self.observe()
        self.write_evaluation_status()

    def _register_native_checks(self) -> None:
        """Run EvalEnv.run_eval's setup steps without entering its policy loop."""
        env = self.env
        env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()
        groups = ("check_list", "final_check_list", "trigger_check_list")
        if sum(len(getattr(env.reward_manager, name)[0]) for name in groups) == 0:
            # The native RewardManager would report vacuous success.
            raise RuntimeError("Native task completion conditions are empty")
        if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
            for env_idx in env.get_running_env_idx_list():
                env.query_support_arm_traj(env_idx=env_idx)

    def is_connected(self) -> bool:
        return self._connected

    def close(self) -> None:
        if self._video is not None:
            self._video.close()
            self._video = None
        try:
            close = getattr(self.env.model_client, "close", None)
            if callable(close):
                close()
        finally:
            self.env.close()
            self.app.close()

    # ---- observation and control -----------------------------------------------------------

    @property
    def policy_client(self) -> Any:
        return self.env.model_client

    @property
    def max_steps(self) -> int:
        return int(self.env.step_lim)

    @property
    def control_freq(self) -> float:
        return float(self.env.obs_manager.collect_freq)

    def observe(self) -> dict[str, Any]:
        raw = self.env.get_obs()
        state = raw["state"]
        images = {}
        for key, names in _CAMERA_ALIASES.items():
            source = next((n for n in names if n in raw["vision"]), None)
            if source is None:
                raise KeyError(f"Missing {key}; native cameras={list(raw['vision'])}")
            images[key] = np.asarray(raw["vision"][source]["color"], np.uint8)[..., :3]
        joints = command_to_row(state)
        arms = {}
        for index, arm in enumerate(ARMS):
            pose = np.asarray(state[f"{arm}_ee_pose"], float)  # native order: xyz + wxyz
            arms[arm] = dict(position_m=pose[:3], orientation_quat=wxyz_to_xyzw(pose[3:]),
                             gripper=float(joints[index * 7 + 6]))
            arms[arm]["grasp_center_m"] = self.kinematics.grasp_center(arm, arms[arm])
        self.obs = dict(raw=raw, images=images, instruction=str(raw["instruction"]), joints=joints, arms=arms)
        self._record_frame()
        return self.obs

    def step(self, row: np.ndarray, *, source: str) -> None:
        """Execute exactly one native control step, attributed to ``source``."""
        if self.done:
            raise RuntimeError("Episode already ended")
        before = int(self.env.take_action_cnt[0])
        self.env.take_action(row_to_command(row))
        if int(self.env.take_action_cnt[0]) != before + 1:
            raise RuntimeError("Native action was not executed exactly once")
        self.step_id += 1
        self.steps_by_source[source] += 1
        self.done = bool(self.env.end_flag[0])
        self.success = bool(self.done and self.env.success[0])
        self.observe()
        self._executed.append((np.asarray(row, np.float32), self.obs["joints"].copy()))

    def drain_executed(self) -> tuple[np.ndarray, np.ndarray]:
        """Executed 14D commands and the measured 14D states after each, since the last call."""
        rows = np.asarray([r for r, _ in self._executed], np.float32).reshape(-1, 14)
        states = np.asarray([s for _, s in self._executed], np.float32).reshape(-1, 14)
        self._executed = []
        return rows, states

    def step_toward(self, targets: dict, *, source: str) -> dict:
        """One control step toward per-arm pose targets; returns the pre-step residual."""
        row, residual = self.kinematics.step_toward(targets)
        self.step(row, source=source)
        return residual

    def check_success(self) -> bool:
        return self.success

    def score(self) -> float | None:
        """Native episode score once the episode has ended (1.0 on success)."""
        if not self.done:
            return None
        if self.success:
            return 1.0
        if hasattr(self.env, "get_score"):
            return float(self.env.reward_manager.get_score()[0]) / 100.0
        return 0.0

    def publish_observation(self) -> list[dict]:
        """Save the current views and update ``artifacts/observations/observation.json``."""
        from PIL import Image

        self._revision += 1
        directory = self.workspace / f"artifacts/observations/{self._revision:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        views = []
        for camera, array in self.obs["images"].items():
            image = Image.fromarray(array)
            image.save(directory / f"{camera}.png")
            if self._preview_max_edge > 0:
                image.thumbnail((self._preview_max_edge, self._preview_max_edge), Image.Resampling.LANCZOS)
            # The preview travels with every result; JPEG keeps a long image history within request limits.
            image.save(directory / f"{camera}_preview.jpg", quality=90)
            views.append(dict(name=camera, image_path=(directory / f"{camera}.png").relative_to(self.workspace).as_posix(),
                              preview_path=str(directory / f"{camera}_preview.jpg"),
                              width=int(array.shape[1]), height=int(array.shape[0]),
                              preview_size=list(image.size)))
        manifest = dict(revision=self._revision, reference_view="cam_high", step=self.step_id, views=views)
        _write_json(self.workspace / "artifacts/observations/observation.json", manifest)
        return views

    def publish_candidate(self, poses: list[dict], *, kind: str) -> dict:
        """One derived head view, with calibration and full geometry kept beside RGB."""
        cameras = self.env.camera_manager
        index = next(i for i, name in enumerate(cameras.camera_names[0]) if name in _CAMERA_ALIASES["cam_high"])
        camera = cameras.cameras[0][index]
        intrinsics = np.asarray(camera.get_intrinsics_matrix(), float)
        camera_from_env = np.asarray(camera.get_view_matrix_ros(), float).copy()
        origin = self.env.robot_manager.scene.env_origins[0].cpu().numpy()
        camera_from_env[:3, 3] += camera_from_env[:3, :3] @ origin
        image, keyframes = candidate_overlay(self.obs["images"]["cam_high"], self.obs["arms"], poses,
                                             intrinsics, camera_from_env, max_edge=self._preview_max_edge)
        stem = "vla" if kind == "kinematic_vla" else f"geometry_{len(list(self.observation_dir.glob('geometry_*_overlay.jpg')))+1:03d}"
        path = self.observation_dir / f"{stem}_overlay.jpg"
        image.save(path, quality=90)
        record = self.observation_dir / f"{stem}_projection.json"
        _write_json(record, dict(kind=kind, camera="cam_high", intrinsics=intrinsics.tolist(),
                                camera_from_env=camera_from_env.tolist(),
                                current={a: {k: np.asarray(v).tolist() for k, v in p.items()} for a, p in self.obs["arms"].items()},
                                poses=poses))
        return dict(grasp_center_keyframes=keyframes, projection_file=str(record),
                    image=dict(camera="cam_high", path=str(path), preview_size=list(image.size)),
                    legend=("L cyan, R magenta; 0=current, n=candidate row n (1-based); C=close, O=open; "
                            "solid=first 15 rows, dashed=later. Grasp-center command path on current RGB."
                            if kind == "kinematic_vla" else
                            "L cyan, R magenta; 0=current, 1=target; line joins endpoints, not an IK rollout."))

    @property
    def observation_dir(self) -> Path:
        return self.workspace / f"artifacts/observations/{self._revision:04d}"

    # ---- state and evaluation status ----------------------------------------------------------

    def get_robot_state(self) -> dict[str, Any]:
        from scipy.spatial.transform import Rotation

        arms = {}
        for arm in ARMS:
            pose = self.obs.get("arms", {}).get(arm)
            if pose is None:
                continue
            arms[arm] = {
                "eef_pose": {
                    "position": dict(zip("xyz", (round(float(v), 4) for v in pose["position_m"]))),
                    "orientation_euler": dict(zip(("roll", "pitch", "yaw"), (
                        round(float(v), 4) for v in Rotation.from_quat(pose["orientation_quat"]).as_euler("xyz")))),
                },
                "gripper": round(float(pose["gripper"]), 3),
            }
        return {
            "type": "dual_arx_x5",
            "arms": arms,
            "control": {"controller": "joint_position", "frequency_hz": round(self.control_freq)},
            "instruction": self.obs.get("instruction"),
            "step": self.step_id,
            "step_limit": self.max_steps,
            "done": self.done,
            "success": self.success,
            "score": self.score(),
        }

    def mark_error(self, reason: str) -> None:
        self._error = reason
        self.write_evaluation_status()

    def write_evaluation_status(self) -> None:
        if self._status_path is None:
            return
        reason = self._error or (("success" if self.success else "native_terminated") if self.done else None)
        _write_json(self._status_path, dict(
            schema_version=STATUS_SCHEMA, ready=self._ready or self._error is not None,
            success=self.success, done=self.done or self._error is not None, score=self.score(),
            action_steps=self.step_id, max_action_steps=self.max_steps, termination_reason=reason,
            steps_by_source=dict(self.steps_by_source),
            unstable=0 in getattr(self.env, "unstable_envs", set()),
            instruction=self.obs.get("instruction"), metadata=self._metadata, updated_at=time.time()))

    def _record_frame(self) -> None:
        from PIL import Image

        if self._video is None:
            import imageio.v2 as imageio
            self._video = imageio.get_writer(
                str(self.workspace.parent / "rollout.mp4"), fps=round(self.control_freq), codec="libx264",
                pixelformat="yuv420p", macro_block_size=2, output_params=["-movflags", "+faststart"])
        frames = [np.asarray(Image.fromarray(self.obs["images"][k]).resize((640, 360))) for k in CAMERAS]
        self._video.append_data(np.concatenate(frames, axis=1))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)
