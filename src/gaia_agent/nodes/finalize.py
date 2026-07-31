import json
from typing import Any

from gaia_agent.graph.state import AgentState


def finalize(state: AgentState) -> dict[str, str]:
    """Validate the structured final-answer envelope and expose its value."""
    for message in reversed(state["messages"]):
        if _message_role(message) == "assistant":
            content = _message_content(message).strip()
            if content:
                return {"final_answer": _parse_final_answer(content)}
    raise RuntimeError("Finalization requires a structured assistant answer.")


def _parse_final_answer(content: str) -> str:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as error:
        raise RuntimeError("Final answer was not valid JSON.") from error
    if not isinstance(payload, dict) or set(payload) != {"final_answer"}:
        raise RuntimeError("Final answer JSON has an invalid schema.")
    final_answer = payload["final_answer"]
    if not isinstance(final_answer, str) or not final_answer.strip():
        raise RuntimeError("Final answer JSON contains an empty answer.")
    if "dsml" in final_answer.casefold():
        raise RuntimeError("Final answer contains unsupported DSML protocol text.")
    return final_answer.strip()


def _message_role(message: Any) -> str | None:
    if isinstance(message, dict):
        return message.get("role")
    role = getattr(message, "type", None) or getattr(message, "role", None)
    return "assistant" if role == "ai" else role


def _message_content(message: Any) -> str:
    if isinstance(message, dict):
        content = message.get("content", "")
    else:
        content = getattr(message, "content", "")
    return content if isinstance(content, str) else str(content)
