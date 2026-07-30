import asyncio
import importlib


def test_graph_returns_task_output_from_final_assistant_message(monkeypatch) -> None:
    monkeypatch.setenv("MODEL", "test-model")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    builder = importlib.import_module("gaia_agent.graph.builder")

    async def fake_supervisor(state):
        return {"messages": [{"role": "assistant", "content": "final answer"}]}

    monkeypatch.setattr(builder, "supervisor", fake_supervisor)
    graph = builder.build_graph()

    result = asyncio.run(
        graph.ainvoke(
            {
                "task_id": "task-one",
                "question": "Question",
                "file_name": None,
                "messages": [],
            },
            config={"recursion_limit": 5},
        )
    )

    assert result == {"task_id": "task-one", "final_answer": "final answer"}
