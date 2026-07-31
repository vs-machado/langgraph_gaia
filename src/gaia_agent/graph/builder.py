from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from gaia_agent.graph.state import AgentState
from gaia_agent.nodes.finalize import finalize
from gaia_agent.nodes.supervisor import format_final_answer, supervisor
from gaia_agent.schemas.internal import AgentGraphInput
from gaia_agent.schemas.output import TaskOutput
from gaia_agent.tools import AGENT_TOOLS


def build_graph():
    builder = StateGraph(
        AgentState,
        input_schema=AgentGraphInput,
        output_schema=TaskOutput,
    )

    builder.add_node("supervisor", supervisor)
    builder.add_node("tools", ToolNode(AGENT_TOOLS))
    builder.add_node("format_final_answer", format_final_answer)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "tools": "tools",
            "format_final_answer": "format_final_answer",
            "finalize": "finalize",
        },
    )
    builder.add_edge("tools", "supervisor")
    builder.add_edge("format_final_answer", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile()


def route_after_supervisor(state: AgentState) -> str:
    """Route every answer through the structured final-answer emission node."""
    if state.get("force_final_answer"):
        return "finalize"
    return "tools" if tools_condition(state) == "tools" else "format_final_answer"
