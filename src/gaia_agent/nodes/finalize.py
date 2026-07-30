from typing import Any

from gaia_agent.graph.state import AgentState


def finalize(state: AgentState) -> dict[str, str]:
    """Copy the final assistant message into the agent's output field."""
    for message in reversed(state["messages"]):
        if _message_role(message) == "assistant":
            content = _message_content(message).strip()
            if content:
                return {"final_answer": content}
    raise RuntimeError("Finalization requires a non-empty assistant answer.")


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
