import json
import logging
from typing import Any, Protocol, Sequence

from langchain_core.messages import AIMessage, BaseMessage, convert_to_openai_messages
from litellm import acompletion

logger = logging.getLogger(__name__)


class UnsupportedToolProtocolError(RuntimeError):
    """The provider emitted textual tool markup instead of structured calls."""


class GenerationClient(Protocol):
    def start_as_current_observation(self, **kwargs: Any) -> Any: ...


class _GenerationObservation:
    def __init__(self, context_manager: Any) -> None:
        self._context_manager = context_manager
        self._observation = context_manager.__enter__()

    def update(self, **kwargs: Any) -> None:
        self._observation.update(**kwargs)

    def end(self) -> None:
        self._context_manager.__exit__(None, None, None)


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
        generation_client: GenerationClient | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        selected_model = model or self.default_model
        provider_messages = _provider_messages(messages)
        generation = _start_generation(
            generation_client,
            model=selected_model,
            input_messages=provider_messages,
            parameters=kwargs,
        )
        try:
            response = await acompletion(
                model=selected_model,
                messages=provider_messages,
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
            _update_generation(
                generation,
                output=_generation_output(content, reasoning_content, tool_calls),
                usage_details=_usage_details(response),
            )
            return AIMessage(
                content=content,
                tool_calls=tool_calls,
                additional_kwargs=additional_kwargs,
                response_metadata={},
            )
        except Exception as error:
            _update_generation(
                generation,
                output={"error": str(error)},
                level="ERROR",
                status_message=str(error),
            )
            raise
        finally:
            _end_generation(generation)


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


def _start_generation(
    generation_client: GenerationClient | None,
    *,
    model: str,
    input_messages: list[dict[str, Any]],
    parameters: dict[str, Any],
) -> Any | None:
    if generation_client is None:
        return None
    try:
        context_manager = generation_client.start_as_current_observation(
            name="deepseek-chat",
            as_type="generation",
            model=model,
            input=input_messages,
            metadata={
                "provider": "litellm",
                "thinking": parameters.get("thinking"),
            },
        )
        return _GenerationObservation(context_manager)
    except Exception:
        logger.warning(
            "Unable to start Langfuse generation observation.", exc_info=True
        )
        return None


def _update_generation(generation: Any | None, **kwargs: Any) -> None:
    if generation is None:
        return
    try:
        generation.update(**kwargs)
    except Exception:
        logger.warning(
            "Unable to update Langfuse generation observation.", exc_info=True
        )


def _end_generation(generation: Any | None) -> None:
    if generation is None:
        return
    try:
        generation.end()
    except Exception:
        logger.warning("Unable to end Langfuse generation observation.", exc_info=True)


def _generation_output(
    content: Any,
    reasoning_content: Any,
    tool_calls: list[dict[str, Any]],
) -> dict[str, Any]:
    output: dict[str, Any] = {"content": content}
    if isinstance(reasoning_content, str) and reasoning_content:
        output["reasoning_content"] = reasoning_content
    if tool_calls:
        output["tool_calls"] = tool_calls
    return output


def _usage_details(response: Any) -> dict[str, int] | None:
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    details: dict[str, int] = {}
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, field, None)
        if isinstance(value, int):
            details[field] = value
    completion_details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = getattr(completion_details, "reasoning_tokens", None)
    if isinstance(reasoning_tokens, int):
        details["reasoning_tokens"] = reasoning_tokens
    return details or None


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
