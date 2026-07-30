from gaia_agent.graph.state import AgentState
from gaia_agent.llm.models import supervisor_llm


SUPERVISOR_SYSTEM_PROMPT = (
    "You are the supervisor of a multi-agent system. For now, simply respond to "
    "the task. The final response must contain only the requested answer, with no "
    "explanation, labels, preface, or extra sentence unless the task explicitly asks "
    "for explanation. For numeric, list, date, name, or short-phrase questions, output "
    "only the value or values in the requested format."
)


async def supervisor(state: AgentState) -> dict:
    answer = await supervisor_llm.chat(
        [
            {
                "role": "system",
                "content": SUPERVISOR_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": state["question"],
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
