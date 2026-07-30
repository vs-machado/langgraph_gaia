import gaia_agent.app as app
from gaia_agent.app import AgentRuntime, _question_rows, load_questions, show_question


def test_question_rows_and_selection_are_display_ready() -> None:
    questions = [
        {
            "task_id": "task-one",
            "question": "What is the answer?",
            "file_name": "notes.txt",
        }
    ]

    assert _question_rows(questions) == [
        ["task-one", "What is the answer?", "notes.txt", ""]
    ]
    assert show_question("task-one", questions) == ("What is the answer?", "notes.txt")


def test_load_questions_passes_operator_selected_limit(monkeypatch) -> None:
    class FakeAdapter:
        async def list_questions(self, *, limit: int):
            assert limit == 3
            return [
                {
                    "task_id": "task-one",
                    "question": "What is the answer?",
                    "file_name": "",
                }
            ]

    monkeypatch.setattr(
        app,
        "_create_runtime",
        lambda: AgentRuntime(graph=None, adapter=FakeAdapter(), settings=None),
    )

    rows, selector, _, _, status = load_questions(3)

    assert rows == [["task-one", "What is the answer?", "", ""]]
    assert selector.choices == [("task-one", "task-one")]
    assert status == "Loaded 1 questions."
