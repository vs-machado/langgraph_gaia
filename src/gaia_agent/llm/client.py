import json
from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage, convert_to_openai_messages
from litellm import acompletion


class UnsupportedToolProtocolError(RuntimeError):
    """The provider emitted textual tool markup instead of structured calls."""


class LLMClient:
    def __init__(self, default_model: str):
        self.default_model = default_model

    async def chat(
        self,
        messages: Sequence[BaseMessage],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        response = await acompletion(
            model=model or self.default_model,
            messages=_provider_messages(messages),
            tools=tools,
            tool_choice=tool_choice,
            **kwargs,
        )
        choice = response.choices[0]
        message = choice.message
        content = message.content or ""
        raw_tool_calls = getattr(message, "tool_calls", None)
        try:
            tool_calls = _normalize_tool_calls(raw_tool_calls)
        except RuntimeError as error:
            raise RuntimeError(str(error)) from error
        if not tool_calls and "dsml" in content.casefold():
            raise UnsupportedToolProtocolError(
                "LLM returned unsupported DSML tool-call text instead of structured tool calls."
            )
        if not content and not tool_calls:
            raise RuntimeError("LLM returned neither content nor tool calls.")
        additional_kwargs: dict[str, Any] = {}
        reasoning_content = getattr(message, "reasoning_content", None)
        if isinstance(reasoning_content, str) and reasoning_content:
            additional_kwargs["reasoning_content"] = reasoning_content
        return AIMessage(
            content=content,
            tool_calls=tool_calls,
            additional_kwargs=additional_kwargs,
            response_metadata={},
        )


def _provider_messages(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Preserve DeepSeek thinking content while using LangChain message conversion."""
    converted = convert_to_openai_messages(list(messages))
    for original, provider_message in zip(messages, converted, strict=True):
        if not isinstance(original, AIMessage):
            continue
        reasoning_content = original.additional_kwargs.get("reasoning_content")
        if isinstance(reasoning_content, str) and reasoning_content:
            provider_message["reasoning_content"] = reasoning_content
    return converted


def _normalize_tool_calls(raw_tool_calls: Any) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for raw_call in raw_tool_calls or []:
        function = _field(raw_call, "function")
        name = _field(function, "name")
        call_id = _field(raw_call, "id")
        raw_arguments = _field(function, "arguments")
        if not isinstance(name, str) or not name or not isinstance(call_id, str):
            raise RuntimeError("LLM returned an invalid tool call.")
        try:
            arguments = (
                json.loads(raw_arguments)
                if isinstance(raw_arguments, str)
                else raw_arguments
            )
        except json.JSONDecodeError as error:
            raise RuntimeError("LLM returned invalid tool-call arguments.") from error
        if not isinstance(arguments, dict):
            raise RuntimeError("LLM returned invalid tool-call arguments.")
        normalized.append({"name": name, "args": arguments, "id": call_id})
    return normalized


def _field(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)
