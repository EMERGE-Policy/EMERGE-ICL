"""Emerge BaseDriver backed by a RoboDojo evaluation episode on Isaac Sim."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from emerge_icl.control.robodojo import RoboDojoActionController as IsaacActionController
from robot.drivers.base_driver import BaseDriver, CancelCheck


class RoboDojoIsaacDriver(BaseDriver):
    """Expose supervised pi0.5 chunks and bounded rule actions through one RoboDojo episode."""

    def __init__(
        self,
        gui: bool = False,
        workspace: str | Path | None = None,
        robodojo: dict[str, Any] | None = None,
        cameras: dict[str, Any] | None = None,
        motion: dict[str, Any] | None = None,
        vla: dict[str, Any] | None = None,
        evaluation: dict[str, Any] | None = None,
        profile_path: str | Path | None = None,
        supervision: bool = True,
        method: dict[str, Any] | None = None,
        **_kwargs: Any,
    ) -> None:
        if gui:
            raise ValueError("robodojo_isaac runs Isaac Sim headless; gui must be false")
        from emerge_icl import PROFILES_DIR
        profiles = PROFILES_DIR
        self._profile_path = Path(profile_path).resolve() if profile_path else profiles / "robodojo.md"
        from emerge_icl.backends.robodojo.environment import IsaacEnvManager
        from emerge_icl.policies.robodojo import RoboDojoVLAExecutor as IsaacVLAExecutor

        self._environment = IsaacEnvManager(
            robodojo_config=robodojo, camera_config=cameras, vla_config=vla, motion_config=motion,
            evaluation_config=evaluation, workspace=workspace)
        self._vla = IsaacVLAExecutor(self._environment, config=vla)
        self._actions = IsaacActionController(self._environment, vla_executor=self._vla, supervision=supervision, method=method)

    def get_profile_path(self) -> Path:
        return self._profile_path

    def load_scene(self, scene: dict[str, dict]) -> None:
        self._environment.create()
        self._actions.start()

    def execute_action(self, action_type: str, params: dict, *,
                       cancel_check: CancelCheck | None = None) -> str:
        if not self._environment.is_connected():
            return "Failed: RoboDojo episode has not been loaded"
        try:
            return self._actions.execute(action_type, params, cancel_check=cancel_check)
        except Exception as exc:
            # A simulator error leaves the episode state uncertain; never retry it.
            self._environment.mark_error(f"controller_error:{type(exc).__name__}: {exc}")
            raise

    def get_observation_snapshot(self) -> dict[str, Any]:
        return self._actions.observation()

    def get_runtime_state(self) -> dict[str, Any]:
        return {"robots": {"robodojo_isaac": self._environment.get_robot_state()}}

    def close(self) -> None:
        self._environment.close()

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is not None:
            # Kit's shutdown exits the process before Python reports the error.
            import traceback
            traceback.print_exception(exc_type, exc, tb)
            sys.stderr.flush()
        try:
            self.close()
        finally:
            if exc_type is not None:
                os._exit(1)  # Kit may otherwise end the process with status 0
