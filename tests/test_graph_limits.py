import importlib

import pytest
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, StateGraph


def test_recursion_limit_stops_a_loop_at_five_steps(monkeypatch) -> None:
    monkeypatch.setenv("MODEL", "test-model")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    config = importlib.import_module("gaia_agent.config")

    builder = StateGraph(dict)
    builder.add_node("loop", lambda state: state)
    builder.add_edge(START, "loop")
    builder.add_edge("loop", "loop")
    graph = builder.compile()

    assert config.settings.max_super_steps == 5
    with pytest.raises(GraphRecursionError):
        graph.invoke({}, config={"recursion_limit": config.settings.max_super_steps})
