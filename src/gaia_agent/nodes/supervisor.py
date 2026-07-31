from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from gaia_agent.graph.state import AgentState
from gaia_agent.llm.models import supervisor_llm
from gaia_agent.tools import openai_tool_definitions

SUPERVISOR_SYSTEM_PROMPT = (
    "You are the execution agent for a GAIA task. The final response must contain "
    "only the requested answer, with no "
    "explanation, labels, preface, or extra sentence unless the task explicitly asks "
    "for explanation. For numeric, list, date, name, or short-phrase questions, output "
    "only the value or values in the requested format. Never prefix an answer with "
    "phrases such as 'The answer is'."
)


async def supervisor(state: AgentState, config: RunnableConfig) -> dict:
    max_agent_steps = config.get("configurable", {}).get("max_agent_steps", 5)
    agent_steps = state.get("agent_steps", 0) + 1
    force_final_answer = agent_steps >= max_agent_steps
    task_content = state["question"]
    if file_path := state.get("file_path"):
        task_content = f"{task_content}\n\nLocal attachment path: {file_path}"
    prompt = (
        SUPERVISOR_SYSTEM_PROMPT
        if not force_final_answer
        else (
            f"{SUPERVISOR_SYSTEM_PROMPT} This is the final permitted reasoning turn. "
            "Do not use tools. Synthesize the best final answer from the evidence "
            "collected so far."
        )
    )
    answer = await supervisor_llm.chat(
        [
            SystemMessage(content=prompt),
            HumanMessage(content=task_content),
            *state.get("messages", []),
        ],
        # DeepSeek's tool protocol requires the prior reasoning content, but this
        # final synthesis is a plain completion rather than a tool-capable turn.
        tools=None if force_final_answer else openai_tool_definitions(),
    )

    return {
        "messages": [answer],
        "agent_steps": agent_steps,
        "force_final_answer": force_final_answer,
    }
