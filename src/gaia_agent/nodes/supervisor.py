from gaia_agent.graph.state import AgentState


async def supervisor(state: AgentState) -> dict:
    question = state["question"]

    return {
        "messages": [
            {
                "role": "assistant",
                "content": f"Received task: {question}",
            }
        ]
    }
