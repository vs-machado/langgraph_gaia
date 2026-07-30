from gaia_agent.graph.state import AgentState
from gaia_agent.llm.models import supervisor_llm


SUPERVISOR_SYSTEM_PROMPT = (
    "You are the execution agent for a GAIA task. The final response must contain "
    "only the requested answer, with no "
    "explanation, labels, preface, or extra sentence unless the task explicitly asks "
    "for explanation. For numeric, list, date, name, or short-phrase questions, output "
    "only the value or values in the requested format."
)


async def supervisor(state: AgentState) -> dict:
    task_content = state["question"]
    if file_path := state.get("file_path"):
        task_content = f"{task_content}\n\nLocal attachment path: {file_path}"
    answer = await supervisor_llm.chat(
        [
            {
                "role": "system",
                "content": SUPERVISOR_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": task_content,
            },
        ]
    )

    return {
        "messages": [
            {
                "role": "assistant",
                "content": answer,
            }
        ]
    }
