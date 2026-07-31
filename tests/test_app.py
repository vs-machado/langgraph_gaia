import asyncio
from types import SimpleNamespace

import gaia_agent.app as app
from gaia_agent.app import AgentRuntime, _run_evaluation, run_and_submit_all


def test_run_and_submit_all_runs_batch_and_submits(monkeypatch) -> None:
    class FakeAdapter:
        async def list_questions(self, *, limit: int):
            assert limit == 2
            return [
                {"task_id": "one", "question": "First?", "file_name": ""},
                {"task_id": "two", "question": "Second?", "file_name": ""},
            ]

        async def run_question(self, graph, question, **kwargs):
            assert graph == "graph"
            assert kwargs == {"recursion_limit": 12, "max_agent_steps": 5}
            return {"task_id": question["task_id"], "final_answer": "answer"}

        async def submit_answers(self, *, username, agent_code, answers):
            assert username == "gaia-user"
            assert agent_code == "local://langgraph-gaia"
            assert len(answers) == 2
            return {
                "username": username,
                "score": 100.0,
                "correct_count": 2,
                "total_attempted": 2,
                "message": "Completed.",
            }

    runtime = AgentRuntime(
        graph="graph",
        adapter=FakeAdapter(),
        settings=SimpleNamespace(graph_recursion_limit=12, max_agent_steps=5),
    )
    monkeypatch.setattr(app, "_create_runtime", lambda: runtime)

    status, rows = run_and_submit_all(SimpleNamespace(username="gaia-user"), 2)

    assert "Submission successful!" in status
    assert rows == [["one", "First?", "answer"], ["two", "Second?", "answer"]]


def test_run_and_submit_all_requires_hugging_face_login() -> None:
    status, rows = run_and_submit_all(None, 1)

    assert status == "Please Login to Hugging Face with the button."
    assert rows is None


def test_run_and_submit_all_propagates_explicit_tracing(monkeypatch) -> None:
    class FakeTracing:
        def __init__(self) -> None:
            self.flushed = False

        def flush(self) -> None:
            self.flushed = True

    class FakeAdapter:
        async def list_questions(self, *, limit: int):
            return [{"task_id": "one", "question": "First?", "file_name": ""}]

        async def run_question(self, graph, question, **kwargs):
            assert kwargs["trace_enabled"] is True
            assert kwargs["tracing"] is tracing
            return {"task_id": "one", "final_answer": "answer"}

        async def submit_answers(self, **kwargs):
            return {
                "username": "gaia-user",
                "score": 100.0,
                "correct_count": 1,
                "total_attempted": 1,
                "message": "Completed.",
            }

    tracing = FakeTracing()
    runtime = AgentRuntime(
        graph="graph",
        adapter=FakeAdapter(),
        settings=SimpleNamespace(graph_recursion_limit=12, max_agent_steps=5),
    )
    monkeypatch.setattr(app, "_create_runtime", lambda: runtime)
    monkeypatch.setattr(
        app, "create_langfuse_tracing", lambda settings, enabled: tracing
    )

    status, _ = run_and_submit_all(SimpleNamespace(username="gaia-user"), 1, True)

    assert "Submission successful!" in status
    assert tracing.flushed


def test_run_evaluation_runs_multiple_questions_concurrently() -> None:
    class FakeAdapter:
        def __init__(self) -> None:
            self.in_flight = 0
            self.max_in_flight = 0
            self.all_started = asyncio.Event()

        async def list_questions(self, *, limit: int):
            return [
                {"task_id": f"task-{index}", "question": "Question", "file_name": ""}
                for index in range(limit)
            ]

        async def run_question(self, graph, question, **kwargs):
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
            if self.in_flight == 3:
                self.all_started.set()
            await asyncio.wait_for(self.all_started.wait(), timeout=0.1)
            self.in_flight -= 1
            return {"task_id": question["task_id"], "final_answer": "answer"}

    adapter = FakeAdapter()
    runtime = AgentRuntime(
        graph="graph",
        adapter=adapter,
        settings=SimpleNamespace(graph_recursion_limit=12, max_agent_steps=5),
    )

    rows, answers = asyncio.run(_run_evaluation(runtime, 3))

    assert adapter.max_in_flight == 3
    assert [row[0] for row in rows] == ["task-0", "task-1", "task-2"]
    assert len(answers) == 3
