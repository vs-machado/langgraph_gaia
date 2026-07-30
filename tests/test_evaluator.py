import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from gaia_agent.evaluator import EvaluatorAdapterError, LocalEvaluatorAdapter


class FakeGraph:
    def __init__(self, result: dict[str, Any]) -> None:
        self.result = result
        self.input: dict[str, Any] | None = None
        self.config: dict[str, int] | None = None

    async def ainvoke(
        self, input: dict[str, Any], config: dict[str, int]
    ) -> dict[str, Any]:
        self.input = input
        self.config = config
        return self.result


def test_adapter_passes_question_and_attachment_to_graph(tmp_path: Path) -> None:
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
    adapter = LocalEvaluatorAdapter(
        "http://evaluator.test",
        tmp_path / "attachments",
        transport=httpx.MockTransport(handler),
    )

    output = asyncio.run(adapter.run(graph, recursion_limit=5))

    assert output == {"task_id": "task-one", "final_answer": "answer"}
    assert graph.input == {
        "task_id": "task-one",
        "question": "Read the attachment.",
        "file_name": "../../notes.txt",
        "file_path": str(tmp_path / "attachments" / "task-one_notes.txt"),
    }
    assert graph.config == {"recursion_limit": 5}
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
    adapter = LocalEvaluatorAdapter(
        "http://evaluator.test",
        tmp_path / "attachments",
        transport=httpx.MockTransport(handler),
    )

    output = asyncio.run(adapter.run(graph, recursion_limit=5))

    assert output == {"task_id": "task-two", "final_answer": "answer"}
    assert graph.input == {
        "task_id": "task-two",
        "question": "Answer this.",
        "file_name": None,
    }
    assert not (tmp_path / "attachments").exists()


def test_adapter_reports_malformed_question(tmp_path: Path) -> None:
    adapter = LocalEvaluatorAdapter(
        "http://evaluator.test",
        tmp_path / "attachments",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"task_id": "missing question"})
        ),
    )

    with pytest.raises(EvaluatorAdapterError, match="malformed"):
        asyncio.run(
            adapter.run(FakeGraph({"final_answer": "answer"}), recursion_limit=5)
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

    adapter = LocalEvaluatorAdapter(
        "http://evaluator.test",
        tmp_path / "attachments",
        transport=httpx.MockTransport(handler),
    )

    with pytest.raises(EvaluatorAdapterError, match="download"):
        asyncio.run(
            adapter.run(FakeGraph({"final_answer": "answer"}), recursion_limit=5)
        )
