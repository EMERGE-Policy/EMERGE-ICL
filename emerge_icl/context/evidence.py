"""Retain observed before/after evidence selected by a subsequent Agent review."""

from copy import deepcopy

from emerge_icl.context.experience import compact
from emerge_icl.context.history import packet


class ExecutionEvidenceMixin:
    def _remember_outcome(self, previous_done, done):
        """Retain one physical before/after pair behind a reported outcome."""
        oid = self._current.get("observation_id")
        source = next(
            (
                (m, value)
                for m in reversed(self._working)
                if m.get("name") == "execute_robot_action"
                and (value := packet(m.get("content")))
                and value.get("observation_id") == oid
                and "images" in value
            ),
            None,
        )
        if source is None:
            return
        message, value = source
        before = value.get("previous_observation") or {}
        if not before.get("observation_id") or not (value.get("last_action") or {}).get(
            "executed_steps"
        ):
            return
        motion = {}
        for arm, pose in (value.get("arms") or {}).items():
            old = (before.get("arms") or {}).get(arm)
            if old:
                motion[arm] = sum(
                    (a - b) ** 2 for a, b in zip(pose["position_m"], old["position_m"])
                )
                motion[arm] += 0.001 * abs(pose.get("gripper", 0) - old.get("gripper", 0))
        active = max(motion, key=motion.get) if motion and max(motion.values()) > 1e-8 else None
        camera = f"cam_{active}_wrist" if active and len(done) == len(previous_done) else "cam_high"
        images = []
        for ident in (before["observation_id"], oid):
            candidates = [
                p
                for m in self._working
                if isinstance(m.get("content"), list)
                for p in m["content"]
                if p.get("type") == "image_url"
                and p.get("_context_image", {}).get("observation_id") == ident
                and p["_context_image"].get("kind") == "live"
            ]
            if not candidates:
                continue
            selected = next(
                (p for p in candidates if p["_context_image"].get("camera") == camera),
                next(
                    (p for p in candidates if p["_context_image"].get("camera") == "cam_high"),
                    candidates[0],
                ),
            )
            selected = deepcopy(selected)
            selected["_context_image"].update(kind="outcome", evidence_after=oid)
            images.append(selected)
        self._outcome_evidence = dict(
            source_tool_call_id=message.get("tool_call_id"),
            before_observation_id=before["observation_id"],
            after_observation_id=oid,
            step_interval=[before.get("step"), value.get("step")],
            recorded_review=compact(
                {
                    "progress": {"current": (self._review.get("progress") or {}).get("current")},
                    **{
                        k: self._review.get(k)
                        for k in ("last_chunk", "last_chunk_evidence", "needed_next")
                    },
                },
                chars=240,
            ),
            reported_done_before=compact(previous_done, chars=120, items=6),
            reported_done_after=compact(done, chars=120, items=6),
            images=images,
        )
