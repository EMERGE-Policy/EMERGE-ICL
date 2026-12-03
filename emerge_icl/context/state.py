"""Update and persist episode state from newly archived messages."""

import json
from copy import deepcopy

from emerge_icl.context.experience import load_index
from emerge_icl.context.history import packet
from emerge_icl.context.images import annotate_message_images
from emerge_icl.records.operation import operation_kind


class WorkingStateMixin:
    """Update and persist episode state from newly archived messages."""

    def _init_context_view(self, context_view):
        context_view = dict(context_view or {})
        context_view.pop("history_cycles", None)
        context_view.pop("history_interactions", None)
        self.view_options = {
            "enabled": False,
            "token_target": 24000,
            "compact_at": 32000,
            "token_limit": 48000,
            "image_limit": 12,
            "visual_token_limit": 4000,
            "reference_limit": 2,
            "reference_root": None,
            **context_view,
        }
        self._index = load_index(self.view_options["reference_root"])
        self._entries = {r["record_id"]: r for r in self._index["records"]}
        self._reference_cache = {}
        self._resume = None
        self._working = None
        self._seen = 0
        self._current = {}
        self._task_info = {}
        self._review = {}
        self._last_review_links = {}
        self._pending = False
        self._anchors = []
        self._anchor_images = []
        self._outcome_evidence = None
        self._physical = []
        self._counts = dict(
            observations=0,
            preparations=0,
            physical_blocks=0,
            rejections=0,
            executed_steps=0,
            auxiliary_calls=0,
        )
        self._calls = {}
        self._tool_images = []
        self._auto_ids = None
        self._manual_ids = []
        self._reader_visible = {}
        self.last_view_stats = {}

    @property
    def bounded(self):
        return bool(self.view_options["enabled"])

    def resume_view(self, saved, history_count):
        self._working = None
        self._seen = 0
        self._resume = (
            saved
            if saved
            and saved.get("archive_count") == history_count
            and saved.get("options") == self.view_options
            else None
        )
        self._current, self._task_info, self._review = {}, {}, {}
        self._last_review_links = {}
        self._pending = False
        self._anchors = []
        self._anchor_images = []
        self._outcome_evidence = None
        self._physical = []
        self._calls, self._tool_images = {}, []
        self._auto_ids, self._manual_ids = None, []
        self._counts = dict(
            observations=0,
            preparations=0,
            physical_blocks=0,
            rejections=0,
            executed_steps=0,
            auxiliary_calls=0,
        )

    def _ingest(self, messages):
        if self._working is None:
            self._working = []
            if self._resume:
                saved = self._resume
                self._working = deepcopy(saved["messages"])
                if self._working and messages and messages[0]["role"] == "system":
                    self._working[0] = deepcopy(messages[0])
                self._seen = 1 + saved["archive_count"]
                for name, value in saved.get("state", {}).items():
                    setattr(self, name, deepcopy(value))
                self._resume = None
        for index in range(self._seen, len(messages)):
            message = deepcopy(messages[index])
            meta = message["_context"] = {"step": self._current.get("step", 0)}
            if self.bounded and message.get("role") == "assistant":
                self._ingest_agent_message(message)
            if self.bounded and message.get("role") == "tool":
                self._ingest_tool_message(message, meta)
            if self.bounded and isinstance(message.get("content"), list):
                annotate_message_images(
                    message,
                    self._tool_images,
                    current_step=self._current.get("step", 0),
                    archive_index=index,
                    is_observation=self.is_observation_message(message),
                )
            self._working.append(message)
        self._seen = len(messages)

    def _ingest_agent_message(self, message):
        """Remember actual requests/reviews; identify the execution being reviewed."""
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            args = function.get("arguments") or "{}"
            try:
                args = json.loads(args) if isinstance(args, str) else args
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            self._calls[call["id"]] = {"name": function.get("name"), "arguments": args}
            params = args.get("parameters") or {}
            if not isinstance(params, dict):
                params = {}
            if (
                function.get("name") == "execute_robot_action"
                and isinstance(params.get("review"), dict)
                and isinstance(params["review"].get("progress"), dict)
                and params.get("observation_id") == self._current.get("observation_id")
            ):
                previous_done = (self._review.get("progress") or {}).get("done") or []
                self._review = deepcopy(params["review"])
                self._last_review_links = dict(
                    observation_id=params["observation_id"],
                    review_call_id=call["id"],
                    candidate_call_id=self._current.get("candidate_call_id"),
                    previous_execution_call_id=self._current.get("execution_call_id"),
                )
                done = self._review["progress"].get("done") or []
                # Rephrasing the same number of completed items should
                # not replace a still-relevant physical result pair.
                if len(done) != len(previous_done) or self._review.get("last_chunk") in {
                    "failed",
                    "unclear",
                    "recovered",
                }:
                    self._remember_outcome(previous_done, done)

    def _ingest_tool_message(self, message, meta):
        """Advance state only from actual observe/prepare/execute returns."""
        call = self._calls.pop(message.get("tool_call_id"), {})
        args = call.get("arguments") or {}
        value = packet(message.get("content"))
        self._tool_images = []
        if message.get("name") == "execute_robot_action":
            action = args.get("action_type")
            params = args.get("parameters") or {}
            params = params if isinstance(params, dict) else {}
            prepare = params.get("prepare_only") is True
            meta["operation"] = operation_kind(action, params)
            if prepare and value and value.get("prepared_action"):
                self._pending = True
                self._current["candidate_call_id"] = message.get("tool_call_id")
                self._counts["preparations"] += 1
            if value and value.get("observation_id") and "images" in value:
                old_step = self._current.get("step", 0)
                if value["observation_id"] != self._current.get("observation_id"):
                    self._auto_ids = None
                if action != "observe" and value["observation_id"] != self._current.get(
                    "observation_id"
                ):
                    self._pending = False
                previous_execution = self._current.get("execution_call_id")
                candidate_call = (
                    self._current.get("candidate_call_id")
                    if value["observation_id"] == self._current.get("observation_id")
                    else None
                )
                self._current = {
                    k: deepcopy(value.get(k))
                    for k in ("observation_id", "step", "previous_observation")
                }
                executed = meta["operation"] == "execute" and value.get("step", 0) > old_step
                self._current["execution_call_id"] = (
                    message.get("tool_call_id") if executed else previous_execution
                )
                if candidate_call:
                    self._current["candidate_call_id"] = candidate_call
                if not self._task_info:
                    self._task_info = {
                        k: value.get(k)
                        for k in ("task", "instruction", "task_context", "step_limit")
                    }
                if not self._anchors:
                    self._anchors = [value["observation_id"]]
                if executed:
                    meta["executed_steps"] = value["step"] - old_step
                    self._pending = False
                    self._manual_ids = []
                    self._physical.append(value["step"])
                    self._physical = self._physical[-3:]
                    self._counts["physical_blocks"] += 1
                    self._counts["executed_steps"] += value["step"] - old_step
                elif action == "observe":
                    self._counts["observations"] += 1
                for im in value["images"]:
                    self._tool_images.append(
                        dict(
                            kind="live",
                            observation_id=value["observation_id"],
                            camera=im.get("camera"),
                            path=im.get("path"),
                            size=im.get("preview_size"),
                            key=f"live:{value['observation_id']}:{im.get('camera')}",
                        )
                    )
            elif not prepare or not value:
                self._counts["rejections"] += 1
        else:
            self._counts["auxiliary_calls"] += 1
            self._tool_images = (value or {}).get("context_images", [])

    def save_view(self, messages, archive_count):
        self._ingest(messages)
        names = (
            "_current",
            "_task_info",
            "_review",
            "_pending",
            "_anchors",
            "_anchor_images",
            "_outcome_evidence",
            "_physical",
            "_last_review_links",
            "_counts",
            "_calls",
            "_tool_images",
            "_auto_ids",
            "_manual_ids",
        )
        return {
            "options": self.view_options,
            "archive_count": archive_count,
            "messages": deepcopy(self._working),
            "state": {name: deepcopy(getattr(self, name)) for name in names},
        }
