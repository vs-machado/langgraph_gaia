from gaia_agent.graph.state import AgentState
from gaia_agent.llm.models import supervisor_llm


async def supervisor(state: AgentState) -> dict:
    answer = await supervisor_llm.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are the supervisor of a multi-agent system. For now, simply respond to the task."
                ),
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
