"""Project older tool exchanges and support message/image transport."""

import json
from typing import Any


class MessageHistoryMixin:
    """Project older tool exchanges and support message/image transport."""

    def _project_old_content(self):
        current_id = self._current.get("observation_id")
        newest_preview = next(
            (
                m
                for m in reversed(self._working)
                if m.get("role") == "tool"
                and (p := packet(m.get("content")))
                and p.get("observation_id") == current_id
                and p.get("prepared_action")
            ),
            None,
        )
        for message in self._working:
            message.get("_context", {}).pop("current_preview", None)
            if message is newest_preview:
                message["_context"]["current_preview"] = True
            if message.get("role") != "tool":
                continue
            content = message.get("content", "")
            value = packet(content)
            if value and value.get("observation_id"):
                if message is not newest_preview and isinstance(value.get("vla_preview"), dict):
                    preview = value["vla_preview"]
                    preview.pop("rows", None)
                    preview["rows_in_archive"] = True
                if message is not newest_preview and value.get("prepared_action"):
                    old_preview = value["prepared_action"].get("preview", {})
                    old_preview.pop("grasp_center_keyframes", None)
                    old_preview.pop("legend", None)
                if isinstance(value.get("last_action"), dict) and (
                    self.view_options.get("method") or {}
                ).get("review", True):
                    value["last_action"].pop("proposal", None)
                if value.get("prepared_action") is None:
                    value.pop("prepared_action", None)
                prefix = content.rsplit("\n", 1)[0] if "\n" in content else ""
                message["content"] = (prefix + "\n" if prefix else "") + json.dumps(
                    value, ensure_ascii=False, separators=(",", ":")
                )
            elif (
                message.get("name") not in {"execute_robot_action", "read_context"}
                and isinstance(content, str)
                and len(content) > 4000
            ):
                message["content"] = (
                    content[:4000] + "\n[Remaining output is retained in the session archive.]"
                )

    @staticmethod
    def split_tool_result(
        result: Any, tool_call_id: str | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        """Split a tool result into tool-message text and image content parts."""
        if not isinstance(result, list):
            return result, []
        text = "\n".join(part["text"] for part in result if part.get("type") == "text")
        images = [dict(part) for part in result if part.get("type") == "image_url"]
        value = packet(text) or {}
        sources = value.get("context_images") or value.get("images") or []
        if len(sources) == len(images):
            for part, source in zip(images, sources):
                if "_context_image" not in part:
                    part["_context_image"] = (
                        source
                        if "key" in source
                        else dict(
                            kind="live",
                            observation_id=value.get("observation_id"),
                            camera=source.get("camera"),
                            path=source.get("path"),
                            size=source.get("preview_size"),
                            key=f"live:{value.get('observation_id')}:{source.get('camera')}",
                        )
                    )
        if tool_call_id is not None:
            for i, part in enumerate(images):
                info = dict(
                    part.get("_context_image")
                    or {"kind": "auxiliary", "key": f"tool:{tool_call_id}:image:{i}"}
                )
                info["tool_call_id"] = tool_call_id
                part["_context_image"] = info
        return text, images

    def add_observation_images(
        self, messages: list[dict[str, Any]], images: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        messages.append(
            {"role": "user", "content": [{"type": "text", "text": self.OBSERVATION_TAG}, *images]}
        )
        return messages

    @classmethod
    def is_observation_message(cls, message: dict[str, Any]) -> bool:
        content = message.get("content")
        return (
            message.get("role") == "user"
            and isinstance(content, list)
            and bool(content)
            and str(content[0].get("text", "")).startswith(cls.OBSERVATION_TAG)
        )

    @classmethod
    def compact_history(
        cls,
        messages: list[dict[str, Any]],
        *,
        max_image_turns: int | None,
        full_action_results: int | None,
        token_budget: int | None = None,
        image_budget: int | None = None,
        action_tool: str = "execute_robot_action",
    ) -> None:
        """Bound long embodied runs in place: drop old images, shorten old action results.

        With ``token_budget``, compaction starts only once the estimated history
        exceeds it and then removes the oldest images and action details until
        the estimate is below 70% of the budget, so the prompt prefix stays
        stable between compactions. ``image_budget`` works the same way on the
        number of images: once exceeded, the oldest observation images are
        dropped in one batch down to half of it.
        """
        if token_budget is not None:
            cls._compact_to_budget(messages, token_budget, action_tool)
        if image_budget is not None:
            cls._compact_images(messages, image_budget)
        if max_image_turns is not None:
            observed = [m for m in messages if cls.is_observation_message(m)]
            for message in observed[:-max_image_turns]:
                message["content"] = cls.OBSERVATION_TAG + " (older images omitted)"
        if full_action_results is not None:
            results = [
                m
                for m in messages
                if m.get("role") == "tool"
                and m.get("name") == action_tool
                and isinstance(m.get("content"), str)
                and "\n" in m["content"]
            ]
            for message in results[:-full_action_results]:
                message["content"] = (
                    message["content"].split("\n", 1)[0] + " [older details omitted]"
                )
        if token_budget is not None and cls.estimate_tokens(messages) > token_budget:
            target = int(token_budget * 0.7)
            while cls.estimate_tokens(messages) > target:
                starts = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
                if len(starts) <= 4:
                    break
                del messages[starts[0] : starts[1]]
            if cls.estimate_tokens(messages) > token_budget:
                raise ValueError("Current conversation exceeds the history token budget")

    @classmethod
    def estimate_tokens(cls, messages: list[dict[str, Any]]) -> int:
        total = 0
        for message in messages:
            content = message.get("content")
            parts = (
                content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
            )
            for part in parts:
                if part.get("type") == "image_url":
                    total += cls._IMAGE_TOKENS
                else:
                    total += len(str(part.get("text", ""))) // cls._CHARS_PER_TOKEN
            for call in message.get("tool_calls") or []:
                total += (
                    len(str((call.get("function") or {}).get("arguments", "")))
                    // cls._CHARS_PER_TOKEN
                )
            total += cls._REASONING_TOKENS * len(message.get("thinking_blocks") or [])
        return total

    @classmethod
    def _compact_to_budget(
        cls, messages: list[dict[str, Any]], budget: int, action_tool: str
    ) -> None:
        estimate = cls.estimate_tokens(messages)
        if estimate <= budget:
            return
        target = int(budget * 0.7)
        observed = [m for m in messages if cls.is_observation_message(m)]
        results = [
            m
            for m in messages
            if m.get("role") == "tool"
            and m.get("name") == action_tool
            and isinstance(m.get("content"), str)
            and "\n" in m["content"]
        ]
        # Oldest first; always keep the latest observation intact.
        for message in observed[:-1]:
            if estimate <= target:
                return
            saved = cls._IMAGE_TOKENS * sum(
                1 for p in message["content"] if p.get("type") == "image_url"
            )
            message["content"] = cls.OBSERVATION_TAG + " (older images omitted)"
            estimate -= saved
        for message in results[:-1]:
            if estimate <= target:
                return
            before = len(message["content"]) // cls._CHARS_PER_TOKEN
            message["content"] = message["content"].split("\n", 1)[0] + " [older details omitted]"
            estimate -= before - len(message["content"]) // cls._CHARS_PER_TOKEN

    @classmethod
    def _compact_images(cls, messages: list[dict[str, Any]], budget: int) -> None:
        def count(message: dict[str, Any]) -> int:
            content = message.get("content")
            return (
                sum(1 for p in content if p.get("type") == "image_url")
                if isinstance(content, list)
                else 0
            )

        total = sum(count(m) for m in messages)
        if total <= budget:
            return
        observed = [m for m in messages if cls.is_observation_message(m)]
        # Oldest first; always keep the latest observation intact.
        for message in observed[:-1]:
            if total <= budget // 2:
                return
            total -= count(message)
            message["content"] = cls.OBSERVATION_TAG + " (older images omitted)"

    def _trim_repeated_pairs(self):
        zero, auxiliary = {}, []
        for a, b in exchange_spans(self._working):
            span = self._working[a:b]
            calls = {c["id"] for m in span for c in m.get("tool_calls", [])}
            outputs = {m["tool_call_id"] for m in span if m.get("role") == "tool"}
            if calls != outputs or not calls:
                continue
            robot = [m for m in span if m.get("_context", {}).get("operation")]
            if robot and not any(m["_context"].get("executed_steps", 0) > 0 for m in robot):
                zero.setdefault(self._working[a]["_context"]["step"], []).append((a, b))
            elif not robot:
                auxiliary.append((a, b))
        remove = [p for spans in zero.values() for p in spans[:-2]] + auxiliary[:-4]
        removed = set()
        for a, b in remove:
            if self._protected_span(self._working[a:b]):
                continue
            removed.update(range(a, b))
            self._counts["omitted_exchanges"] = self._counts.get("omitted_exchanges", 0) + 1
        if removed:
            self._working[:] = [m for i, m in enumerate(self._working) if i not in removed]

    def _protected_span(self, span):
        ids = {
            self._current.get("observation_id"),
            (self._current.get("previous_observation") or {}).get("observation_id"),
        }
        for message in span:
            if message.get("_context", {}).get("current_preview"):
                return True
            if isinstance(message.get("content"), list) and any(
                p.get("_context_image", {}).get("kind") == "live"
                and p["_context_image"].get("observation_id") in ids
                for p in message["content"]
                if p.get("type") == "image_url"
            ):
                return True
        return False


def packet(content):
    if not isinstance(content, str):
        return None
    for line in reversed(content.splitlines()):
        if line.lstrip().startswith("{"):
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    return None


def exchange_spans(messages):
    starts = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    return [
        (start, starts[i + 1] if i + 1 < len(starts) else len(messages))
        for i, start in enumerate(starts)
    ]


def clean_messages(messages):
    """Internal view annotations are not API fields."""
    result = []
    for message in messages:
        value = {k: v for k, v in message.items() if not k.startswith("_context")}
        if isinstance(value.get("content"), list):
            value["content"] = [
                {k: v for k, v in p.items() if not k.startswith("_context")}
                for p in value["content"]
            ]
        result.append(value)
    return result
