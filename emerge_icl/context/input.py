"""Build the model input shared by proposal and pre-execution review."""

import json

from emerge_icl.context.assembly import EvidenceLayoutMixin
from emerge_icl.context.evidence import ExecutionEvidenceMixin
from emerge_icl.context.experience import ExperienceRetrievalMixin
from emerge_icl.context.history import MessageHistoryMixin, clean_messages, exchange_spans, packet
from emerge_icl.context.images import select_input_images
from emerge_icl.context.snapshot import describe_model_view
from emerge_icl.context.state import WorkingStateMixin


class ContextInputMixin(
    EvidenceLayoutMixin,
    WorkingStateMixin,
    ExperienceRetrievalMixin,
    ExecutionEvidenceMixin,
    MessageHistoryMixin,
):
    """Compose task, working history, current candidate and selected evidence."""

    OBSERVATION_TAG = "[Observation images attached to the preceding tool result]"

    _IMAGE_TOKENS = 250

    _CHARS_PER_TOKEN = 2

    _REASONING_TOKENS = 300

    supervision_context_prompt = "# Recorded supervision examples\nUse the source Agent's visible analysis, candidate judgment, action rationale and observed outcome to inform the existing review. Match the example's local conditions to current RGB and compute actions from current geometry.\nAssess whether to release a prefix, correct it or let the VLA recover; verify any correction against the next observation. A source episode's final score and the outcome of this local action are separate evidence.\nUse the current candidate's grasp-center path and opening events to anticipate a mismatched approach or release before execution. Query a matching recorded correction when helpful.\nA reference may include a recorded follow_up a few physical blocks later. Compare it with the immediate outcome: briefly lifting an object does not establish that the grip survived transport. Displayed image steps identify the actual frames.\nUse read_context when a specific problem needs more evidence: summary for overview, transition for the decision and result, contact for recorded wrist or calculation detail. Keep reasons concise."

    def _view_tokens(self, messages, tools):
        tokens = (
            self.estimate_tokens(messages) + len(json.dumps(tools or [], ensure_ascii=False)) // 2
        )
        for message in messages:
            if isinstance(message.get("content"), list):
                for part in message["content"]:
                    if part.get("type") == "image_url":
                        tokens += part["_context_image"]["visual_tokens"] - self._IMAGE_TOKENS
        return tokens

    def build_model_input(self, messages, *, tools=None, **legacy_budget):
        self._ingest(messages)
        if not self.bounded:
            # Compact this persistent working list, not a fresh archive copy every turn.
            self.compact_history(self._working, **legacy_budget)
            return clean_messages(self._working)
        self._project_old_content()
        ids = self._choose_references()
        self._thin_reference_results(ids)
        self._overlay(ids)  # retain key images before an older exchange is archived
        self._trim_repeated_pairs()
        self._thin_reference_results(ids)
        view = self._overlay(ids)
        self._limit_images(view, ids)
        estimate = self._view_tokens(view, tools)
        if estimate > self.view_options["compact_at"]:
            target = self.view_options["token_target"]
            while estimate > target:
                spans = exchange_spans(self._working)
                minimum_step = self._physical[-3] if len(self._physical) >= 3 else 0
                removable = next(
                    (
                        (a, b)
                        for a, b in spans[:-1]
                        if self._working[a].get("_context", {}).get("step", 0) < minimum_step
                    ),
                    None,
                )
                if removable is None:
                    break
                a, b = removable
                del self._working[a:b]
                self._counts["omitted_exchanges"] = self._counts.get("omitted_exchanges", 0) + 1
                view = self._overlay(ids)
                self._limit_images(view, ids)
                estimate = self._view_tokens(view, tools)
        # Auxiliary and zero-step repetition can grow without any physical-step boundary.
        while estimate > self.view_options["token_limit"]:
            spans = exchange_spans(self._working)
            removable = next(
                (
                    (a, b)
                    for a, b in spans[:-4]
                    if not self._protected_span(self._working[a:b])
                    and not any(
                        m.get("_context", {}).get("operation") == "execute"
                        and packet(m.get("content"))
                        for m in self._working[a:b]
                    )
                ),
                None,
            )
            if removable:
                a, b = removable
                del self._working[a:b]
                self._counts["omitted_exchanges"] = self._counts.get("omitted_exchanges", 0) + 1
            elif ids:
                ids.pop()
            else:
                raise ValueError(
                    "Protected task/current action context exceeds the configured input budget"
                )
            view = self._overlay(ids)
            self._limit_images(view, ids)
            estimate = self._view_tokens(view, tools)
        info = [
            p["_context_image"]
            for m in view
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if p.get("type") == "image_url"
        ]
        self.last_view_stats = {
            "phase": "review" if self._pending else "proposal",
            "observation_id": self._current.get("observation_id"),
            "estimated_input_tokens": estimate,
            "image_count": len(info),
            "visual_tokens": sum(p["visual_tokens"] for p in info),
            "pixels": sum(p["pixels"] for p in info),
            "references": ids,
            "image_keys": [p["key"] for p in info],
            "archive_messages": len(messages),
            "working_messages": len(self._working),
            "counts": dict(self._counts),
        }
        self.last_view_stats.update(describe_model_view(view))
        self.last_view_stats.update(
            last_review_links=dict(self._last_review_links),
            current_candidate_call_id=self._current.get("candidate_call_id"),
            last_execution_call_id=self._current.get("execution_call_id"),
        )
        return clean_messages(view)

    def request_view(self, messages, *, tools=None, **legacy_budget):
        """Compatibility entry for existing callers."""
        return self.build_model_input(messages, tools=tools, **legacy_budget)

    def _limit_images(self, messages, ids):
        return select_input_images(
            messages,
            ids,
            current=self._current.get("observation_id"),
            previous=(self._current.get("previous_observation") or {}).get("observation_id"),
            pending=self._pending,
            anchors=self._anchors,
            options=self.view_options,
            reader_visible=self._reader_visible,
            current_step=self._current.get("step"),
        )
