"""Direct OpenAI-compatible provider — bypasses LiteLLM."""

from __future__ import annotations

import asyncio
import fcntl
import os
import time
import uuid
from typing import Any

import httpx
import json_repair
from openai import AsyncOpenAI, APIConnectionError, APIStatusError, APIError

from Emerge.providers.base import LLMProvider, LLMResponse, ToolCallRequest


class CustomProvider(LLMProvider):

    _RESPONSES_TIMEOUT_S = 480.0

    def __init__(self, api_key: str = "no-key", api_base: str = "http://localhost:8000/v1",
                 default_model: str = "default", api_mode: str = "chat"):
        super().__init__(api_key, api_base)
        self.default_model = default_model
        if api_mode not in ("chat", "responses"):
            raise ValueError(f"unknown api_mode {api_mode!r}; expected chat or responses")
        # "responses" carries encrypted reasoning items from turn to turn.
        self.api_mode = api_mode
        self.request_observer = None
        self._client_queue_ms = 0
        # Use httpx client with trust_env=False to avoid picking up system SOCKS proxy
        # that uses the unsupported 'socks://' scheme (httpx only supports socks5://).
        http_client = httpx.AsyncClient(trust_env=False)
        self._session_key = uuid.uuid4().hex
        # Responses turns carry a long, append-only history: fail a stuck request
        # well before the SDK's 10-minute default and let chat_with_retry retry it.
        retry = {"timeout": self._RESPONSES_TIMEOUT_S, "max_retries": 0} if api_mode == "responses" else {}
        self._client = AsyncOpenAI(
            api_key=api_key,
            base_url=api_base,
            default_headers={"x-session-affinity": self._session_key},
            http_client=http_client,
            **retry,
        )

    async def aclose(self) -> None:
        await self._client.close()

    async def chat(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None,
                   model: str | None = None, max_tokens: int = 4096, temperature: float = 0.7,
                   reasoning_effort: str | None = None,
                   tool_choice: str | dict[str, Any] | None = None) -> LLMResponse:
        if self.api_mode == "responses":
            return await self._respond_queued(messages, tools, model, max_tokens, reasoning_effort, tool_choice)
        kwargs: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": self._sanitize_empty_content(messages),
            "max_tokens": max(1, max_tokens),
            "temperature": temperature,
        }
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        if tools:
            kwargs.update(tools=tools, tool_choice=tool_choice or "auto")
        try:
            from Emerge.providers.streaming import collect_stream, text_sink
            if text_sink.get() is not None:
                stream = await self._client.chat.completions.create(
                    **kwargs, stream=True, stream_options={"include_usage": True},
                )
                return await collect_stream(stream)
            return self._parse(await self._client.chat.completions.create(**kwargs))
        except Exception as e:
            return LLMResponse(content=f"Error: {e}", finish_reason="error")

    async def _respond_queued(self, *args) -> LLMResponse:
        """Share one request slot and the observed gateway cooldown across workers."""
        gate = os.environ.get("EMERGE_LLM_REQUEST_GATE")
        if not gate:
            self._client_queue_ms = 0
            return await self._respond(*args)
        started = time.perf_counter()
        with open(gate, "a+") as handle:
            while True:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    await asyncio.sleep(0.5)
                    continue
                handle.seek(0)
                wait_s = float(handle.read() or 0) - time.time()
                if wait_s <= 0:
                    break
                fcntl.flock(handle, fcntl.LOCK_UN)
                await asyncio.sleep(min(wait_s, 1.0))
            self._client_queue_ms = round((time.perf_counter() - started) * 1000)
            try:
                response = await self._respond(*args)
                if response.finish_reason == "error" and any(code in (response.content or "").lower() for code in ("rate_limit_exceeded", "gateway_concurrency_limit")):
                    handle.seek(0)
                    handle.truncate()
                    handle.write(str(time.time() + 60))
                    handle.flush()
                return response
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    async def _respond(self, messages, tools, model, max_tokens, reasoning_effort, tool_choice) -> LLMResponse:
        """Responses API turn; prior reasoning items travel in each assistant message's thinking_blocks."""
        from Emerge.providers.openai_codex_provider import _convert_tools

        instructions, items = _responses_input(messages)
        items = _fit_request_body(items)
        kwargs: dict[str, Any] = {
            "model": model or self.default_model,
            "instructions": instructions,
            "input": items,
            "max_output_tokens": max(1, max_tokens),
            "store": False,
            "include": ["reasoning.encrypted_content"],
            "prompt_cache_key": self._session_key,
            "stream": True,
        }
        if reasoning_effort:
            kwargs["reasoning"] = {"effort": reasoning_effort}
        if tools:
            kwargs.update(tools=_convert_tools(tools), tool_choice=tool_choice or "auto")
        if self.request_observer is not None:
            import json
            self.request_observer({"image_count":sum(part.get("type")=="input_image"
                for item in items for part in (item.get("content") or []) if isinstance(part,dict)),
                "body_bytes":len(json.dumps(kwargs,ensure_ascii=False).encode("utf-8")),
                "client_queue_ms":self._client_queue_ms,
                "model":kwargs["model"], "reasoning_effort":reasoning_effort, "stream":True})
        response, completed_reasoning = None, {}
        try:
            stream = await self._client.responses.create(**kwargs)
            try:
                async for event in stream:
                    if event.type == "response.output_item.done" and event.item.type == "reasoning":
                        completed_reasoning[event.item.id] = event.item.model_dump(exclude_none=True)
                    elif event.type in {"response.completed", "response.incomplete", "response.failed"}:
                        response = event.response
                        break
                    elif event.type == "error":
                        message = f"Error: {event.code}: {event.message}"
                        finish = "error" if self._is_transient_error(message.replace("_", " ")) else "invalid_request"
                        return LLMResponse(content=message, finish_reason=finish)
            finally:
                await stream.close()
        except APIStatusError as e:
            finish = "error" if e.status_code == 429 or e.status_code >= 500 else "invalid_request"
            return LLMResponse(content=f"Error: {e}", finish_reason=finish)
        except (APIConnectionError, httpx.TransportError) as e:
            return LLMResponse(content=f"Error: {e}", finish_reason="error")
        except APIError as e:
            finish = "error" if self._is_transient_error(str(e).replace("_", " ")) else "invalid_response"
            return LLMResponse(content=f"Error: {type(e).__name__}: {e}", finish_reason=finish)
        except Exception as e:
            return LLMResponse(content=f"Invalid Responses stream: {type(e).__name__}: {e}", finish_reason="invalid_response")
        if response is None:
            return LLMResponse(content="Error: Responses stream closed before a terminal response event", finish_reason="error")
        usage = response.usage
        usage_details = usage.model_dump(exclude_none=True, exclude_unset=True) if usage else {}
        counters = {name: usage_details[key] for name, key in
                    (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens"), ("total_tokens", "total_tokens"))
                    if isinstance(usage_details.get(key), int)}
        cached = (usage_details.get("input_tokens_details") or {}).get("cached_tokens")
        if cached is not None:
            counters["cached_tokens"] = cached
        if response.status == "failed":
            message = f"Error: {response.error.code}: {response.error.message}"
            finish = "error" if self._is_transient_error(message.replace("_", " ")) else "invalid_request"
            return LLMResponse(content=message, finish_reason=finish, usage=counters, usage_details=usage_details)
        text, calls, reasoning = [], [], []
        for item in response.output:
            data = item.model_dump(exclude_none=True)
            if data["type"] == "reasoning":
                data.update(completed_reasoning.get(data.get("id"), {}))
                reasoning.append(data)
            elif data["type"] == "message":
                text.extend(part.get("text", "") for part in data.get("content", []) if part.get("type") == "output_text")
            elif data["type"] == "function_call" and response.status == "completed":
                arguments = data.get("arguments") or "{}"
                calls.append(ToolCallRequest(
                    id=f"{data['call_id']}|{data.get('id', '')}", name=data["name"],
                    arguments=json_repair.loads(arguments) if isinstance(arguments, str) else arguments))
        finish = "tool_calls" if calls else ("length" if getattr(response, "status", "") == "incomplete" else "stop")
        return LLMResponse(
            content="".join(text) or None, tool_calls=calls, finish_reason=finish,
            usage=counters, usage_details=usage_details,
            thinking_blocks=reasoning or None,
        )

    def _parse(self, response: Any) -> LLMResponse:
        choice = response.choices[0]
        msg = choice.message
        tool_calls = [
            ToolCallRequest(id=tc.id, name=tc.function.name,
                            arguments=json_repair.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments)
            for tc in (msg.tool_calls or [])
        ]
        u = response.usage
        return LLMResponse(
            content=msg.content, tool_calls=tool_calls, finish_reason=choice.finish_reason or "stop",
            usage={"prompt_tokens": u.prompt_tokens, "completion_tokens": u.completion_tokens, "total_tokens": u.total_tokens} if u else {},
            reasoning_content=getattr(msg, "reasoning_content", None) or None,
        )

    def get_default_model(self) -> str:
        return self.default_model


_MAX_REQUEST_BYTES = 9 * 1024 * 1024  # OpenAI-compatible gateways commonly stop answering above ~10 MiB
_JPEG_QUALITIES = (85, 75, 65, 50)


def _fit_request_body(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the serialized input under the request size limit.

    Below the limit the items are returned unchanged, so the cached prefix is
    untouched. Above it, inline images are re-encoded as JPEG (same resolution)
    at the highest quality of a fixed ladder that fits.
    """
    import json

    def size(value: Any) -> int:
        return len(json.dumps(value, ensure_ascii=False))

    if size(items) <= _MAX_REQUEST_BYTES:
        return items
    for quality in _JPEG_QUALITIES:
        candidate = _reencode_images(items, quality)
        if size(candidate) <= _MAX_REQUEST_BYTES:
            return candidate
    return candidate


def _reencode_images(value: Any, quality: int) -> Any:
    if isinstance(value, list):
        return [_reencode_images(item, quality) for item in value]
    if isinstance(value, dict):
        return {key: _reencode_images(item, quality) for key, item in value.items()}
    if isinstance(value, str) and value.startswith("data:image/"):
        import base64
        from io import BytesIO

        from PIL import Image

        header, _, data = value.partition(",")
        with Image.open(BytesIO(base64.b64decode(data))) as picture:
            buffer = BytesIO()
            picture.convert("RGB").save(buffer, format="JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return value


def _responses_input(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """Chat-format history as Responses input items, replaying each turn's reasoning items."""
    import json

    from Emerge.providers.openai_codex_provider import _convert_user_message, _split_tool_call_id

    instructions = ""
    items: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        role, content = message.get("role"), message.get("content")
        if role == "system":
            instructions = content if isinstance(content, str) else ""
        elif role == "user":
            items.append(_convert_user_message(content))
        elif role == "assistant":
            for block in message.get("thinking_blocks") or []:
                if isinstance(block, dict) and block.get("type") == "reasoning" and block.get("encrypted_content"):
                    items.append({key: block[key] for key in ("type", "id", "summary", "encrypted_content")
                                  if key in block})
            if isinstance(content, str) and content:
                items.append({"type": "message", "role": "assistant",
                              "content": [{"type": "output_text", "text": content}]})
            for position, call in enumerate(message.get("tool_calls") or []):
                function = call.get("function") or {}
                call_id, item_id = _split_tool_call_id(call.get("id"))
                items.append({"type": "function_call", "id": item_id or f"fc_{index}_{position}",
                              "call_id": call_id, "name": function.get("name"),
                              "arguments": function.get("arguments") or "{}"})
        elif role == "tool":
            call_id, _ = _split_tool_call_id(message.get("tool_call_id"))
            output = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
            items.append({"type": "function_call_output", "call_id": call_id, "output": output})
    return instructions, items
