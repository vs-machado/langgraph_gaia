import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from gaia_agent.evaluator import GaiaEvaluatorAdapter, GaiaEvaluatorError


class FakeGraph:
    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        self.input: dict[str, Any] | None = None
        self.config: dict[str, Any] | None = None

    async def ainvoke(
        self, input: dict[str, Any], config: dict[str, Any]
    ) -> dict[str, Any]:
        self.input = input
        self.config = config
        return self.result


def test_adapter_runs_without_trace_callbacks_by_default(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/random-question":
            return httpx.Response(
                200,
                json={
                    "task_id": "task-one",
                    "question": "Read the attachment.",
                    "file_name": "../../notes.txt",
                },
            )
        if request.url.path == "/files/task-one":
            return httpx.Response(200, content=b"attachment content")
        return httpx.Response(404)

    graph = FakeGraph({"task_id": "ignored", "final_answer": "answer"})
    adapter = GaiaEvaluatorAdapter(
        "http://evaluator.test",
        tmp_path / "attachments",
        transport=httpx.MockTransport(handler),
    )

    output = asyncio.run(adapter.run(graph, recursion_limit=12, max_agent_steps=5))

    assert output == {"task_id": "task-one", "final_answer": "answer"}
    assert graph.input == {
        "task_id": "task-one",
        "question": "Read the attachment.",
        "file_name": "../../notes.txt",
        "file_path": str(tmp_path / "attachments" / "task-one_notes.txt"),
    }
    assert graph.config == {
        "recursion_limit": 12,
        "run_name": "gaia-agent-run",
        "configurable": {"max_agent_steps": 5},
    }
    assert (
        tmp_path / "attachments" / "task-one_notes.txt"
    ).read_bytes() == b"attachment content"


def test_adapter_skips_download_when_question_has_no_file(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/random-question"
        return httpx.Response(
            200,
            json={"task_id": "task-two", "question": "Answer this.", "file_name": ""},
        )

    graph = FakeGraph({"final_answer": "answer"})
    adapter = GaiaEvaluatorAdapter(
        "http://evaluator.test",
        tmp_path / "attachments",
        transport=httpx.MockTransport(handler),
    )

    output = asyncio.run(adapter.run(graph, recursion_limit=12, max_agent_steps=5))

    assert output == {"task_id": "task-two", "final_answer": "answer"}
    assert graph.input == {
        "task_id": "task-two",
        "question": "Answer this.",
        "file_name": None,
    }
    assert not (tmp_path / "attachments").exists()


def test_adapter_lists_and_runs_a_selected_question(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/questions":
            assert request.url.params["limit"] == "1"
            return httpx.Response(
                200,
                json=[
                    {
                        "task_id": "task-selected",
                        "question": "Read the selected attachment.",
                        "file_name": "notes.txt",
                    }
                ],
            )
        if request.url.path == "/files/task-selected":
            return httpx.Response(200, content=b"selected attachment")
        return httpx.Response(404)

    graph = FakeGraph({"final_answer": "selected answer"})
    adapter = GaiaEvaluatorAdapter(
        "http://evaluator.test",
        tmp_path / "attachments",
        transport=httpx.MockTransport(handler),
    )

    questions = asyncio.run(adapter.list_questions(limit=1))
    output = asyncio.run(
        adapter.run_question(
            graph,
            questions[0],
            recursion_limit=12,
            max_agent_steps=5,
        )
    )

    assert output == {"task_id": "task-selected", "final_answer": "selected answer"}
    assert graph.input == {
        "task_id": "task-selected",
        "question": "Read the selected attachment.",
        "file_name": "notes.txt",
        "file_path": str(tmp_path / "attachments" / "task-selected_notes.txt"),
    }


def test_adapter_reports_malformed_question(tmp_path: Path) -> None:
    adapter = GaiaEvaluatorAdapter(
        "http://evaluator.test",
        tmp_path / "attachments",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"task_id": "missing question"})
        ),
    )

    with pytest.raises(GaiaEvaluatorError, match="malformed"):
        asyncio.run(
            adapter.run(
                FakeGraph({"final_answer": "answer"}),
                recursion_limit=12,
                max_agent_steps=5,
            )
        )


def test_adapter_reports_attachment_download_error(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/random-question":
            return httpx.Response(
                200,
                json={
                    "task_id": "task-three",
                    "question": "Read the attachment.",
                    "file_name": "notes.txt",
                },
            )
        return httpx.Response(404)

    adapter = GaiaEvaluatorAdapter(
        "http://evaluator.test",
        tmp_path / "attachments",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(GaiaEvaluatorError, match="download"):
        asyncio.run(
            adapter.run(
                FakeGraph({"final_answer": "answer"}),
                recursion_limit=12,
                max_agent_steps=5,
            )
        )


def test_adapter_propagates_trace_callback_when_explicitly_supplied(
    tmp_path: Path,
) -> None:
    class FakeContext:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    class FakeTracing:
        callback = object()
        task_id: str | None = None

        def task_context(self, task_id: str) -> FakeContext:
            self.task_id = task_id
            return FakeContext()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"task_id": "task-four", "question": "Answer this.", "file_name": ""},
        )

    graph = FakeGraph({"final_answer": "answer"})
    tracing = FakeTracing()
    adapter = GaiaEvaluatorAdapter(
        "http://evaluator.test",
        tmp_path / "attachments",
        transport=httpx.MockTransport(handler),
    )

    asyncio.run(
        adapter.run(
            graph,
            recursion_limit=12,
            max_agent_steps=5,
            trace_enabled=True,
            tracing=tracing,
        )
    )

    assert tracing.task_id == "task-four"
    assert graph.config == {
        "recursion_limit": 12,
        "run_name": "gaia-agent-run",
        "configurable": {"max_agent_steps": 5},
        "callbacks": [tracing.callback],
    }
