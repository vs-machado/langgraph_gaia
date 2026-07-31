import asyncio
import importlib
import json

from langchain_core.messages import AIMessage

MAX_AGENT_STEPS = 5
GRAPH_RECURSION_LIMIT = MAX_AGENT_STEPS * 2 + 2


def _build_graph(monkeypatch, answers: list[AIMessage], turns: list[int]):
    monkeypatch.setenv("MODEL", "test-model")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    builder = importlib.import_module("gaia_agent.graph.builder")

    async def fake_supervisor(state, config):
        turn = state.get("agent_steps", 0) + 1
        turns.append(turn)
        answer = answers.pop(0)
        if turn == MAX_AGENT_STEPS:
            answer = AIMessage(
                content=json.dumps({"final_answer": answer.content}),
                tool_calls=answer.tool_calls,
            )
        return {
            "messages": [answer],
            "agent_steps": turn,
            "force_final_answer": turn == MAX_AGENT_STEPS,
        }

    async def fake_format_final_answer(state):
        candidate = next(
            (
                message.content
                for message in reversed(state["messages"])
                if isinstance(message, AIMessage) and message.content
            ),
            "",
        )
        return {
            "messages": [AIMessage(content=json.dumps({"final_answer": candidate}))]
        }

    monkeypatch.setattr(builder, "supervisor", fake_supervisor)
    monkeypatch.setattr(builder, "format_final_answer", fake_format_final_answer)
    return builder.build_graph()


def _invoke(graph):
    return asyncio.run(
        graph.ainvoke(
            {
                "task_id": "task-one",
                "question": "Question",
                "file_name": None,
                "messages": [],
            },
            config={
                "recursion_limit": GRAPH_RECURSION_LIMIT,
                "configurable": {"max_agent_steps": MAX_AGENT_STEPS},
            },
        )
    )


def test_direct_answer_returns_task_output(monkeypatch) -> None:
    turns: list[int] = []
    graph = _build_graph(monkeypatch, [AIMessage(content="final answer")], turns)

    assert _invoke(graph) == {"task_id": "task-one", "final_answer": "final answer"}
    assert turns == [1]


def test_fifth_reasoning_turn_is_final_and_skips_tools(monkeypatch) -> None:
    turns: list[int] = []
    graph = _build_graph(
        monkeypatch,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate",
                        "args": {"expression": "1 + 1"},
                        "id": str(turn),
                    }
                ],
            )
            for turn in range(1, MAX_AGENT_STEPS)
        ]
        + [
            AIMessage(
                content="final answer",
                tool_calls=[
                    {
                        "name": "calculate",
                        "args": {"expression": "1 + 1"},
                        "id": "final",
                    }
                ],
            )
        ],
        turns,
    )

    assert _invoke(graph) == {"task_id": "task-one", "final_answer": "final answer"}
    assert turns == [1, 2, 3, 4, 5]


def test_empty_final_turn_surfaces_internal_error(monkeypatch) -> None:
    turns: list[int] = []
    graph = _build_graph(
        monkeypatch,
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate",
                        "args": {"expression": "1 + 1"},
                        "id": str(turn),
                    }
                ],
            )
            for turn in range(1, MAX_AGENT_STEPS + 1)
        ],
        turns,
    )

    try:
        _invoke(graph)
    except RuntimeError as error:
        assert str(error) == "Final answer JSON contains an empty answer."
    else:
        raise AssertionError("Expected a malformed final answer to fail clearly.")
    assert turns == [1, 2, 3, 4, 5]
