import asyncio
import importlib

from langchain_core.messages import AIMessage


def test_graph_returns_task_output_from_final_assistant_message(monkeypatch) -> None:
    monkeypatch.setenv("MODEL", "test-model")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    builder = importlib.import_module("gaia_agent.graph.builder")

    async def fake_supervisor(state):
        return {"messages": [{"role": "assistant", "content": "final answer"}]}

    async def fake_format_final_answer(state):
        return {"messages": [AIMessage(content='{"final_answer":"final answer"}')]}

    monkeypatch.setattr(builder, "supervisor", fake_supervisor)
    monkeypatch.setattr(builder, "format_final_answer", fake_format_final_answer)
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


def test_finalizer_rejects_unstructured_or_dsml_content() -> None:
    finalize_module = importlib.import_module("gaia_agent.nodes.finalize")

    for content, message in (
        ("reasoning then answer", "Final answer was not valid JSON."),
        (
            '{"final_answer":"<DSML>tool_calls"}',
            "Final answer contains unsupported DSML protocol text.",
        ),
    ):
        try:
            finalize_module.finalize({"messages": [AIMessage(content=content)]})
        except RuntimeError as error:
            assert str(error) == message
        else:
            raise AssertionError("Expected invalid final output to fail.")
