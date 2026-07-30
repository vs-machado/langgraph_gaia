from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from gaia_agent.graph.state import AgentState
from gaia_agent.nodes.supervisor import supervisor
from gaia_agent.schemas.input import TaskInput
from gaia_agent.tools import (
    browse_web_page,
    calculate,
    inspect_image,
    read_docx,
    read_file,
    read_html,
    read_json,
    read_pdf,
    read_spreadsheet,
    read_yaml,
    reorder_list,
    web_search,
)


def build_graph():
    tools = [
        read_file,
        read_pdf,
        read_docx,
        read_spreadsheet,
        inspect_image,
        calculate,
        read_json,
        read_yaml,
        read_html,
        reorder_list,
        web_search,
        browse_web_page,
    ]
    builder = StateGraph(AgentState, input_schema=TaskInput)

    builder.add_node("supervisor", supervisor)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        tools_condition,
        {
            "tools": "tools",
            END: END,
        },
    )

    return builder.compile()
