from langgraph.graph import END, START, StateGraph

from gaia_agent.graph.state import AgentState
from gaia_agent.nodes.supervisor import supervisor


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("supervisor", supervisor)

    builder.add_edge(START, "supervisor")
    builder.add_edge("supervisor", END)

    return builder.compile()
