from fastapi.testclient import TestClient

from local_evaluator import answers_match, create_app

QUESTIONS = [
    {
        "task_id": "one",
        "question": "What is two plus two?",
        "Level": "1",
        "file_name": "",
        "file_path": None,
        "answer": "4",
    },
    {
        "task_id": "two",
        "question": "Name both values.",
        "Level": "1",
        "file_name": "",
        "file_path": None,
        "answer": "Alpha, Beta",
    },
]


def test_official_answer_normalization() -> None:
    assert answers_match("$1,234", "1234")
    assert answers_match("alpha,beta", "Alpha, Beta")
    assert answers_match("Sea gull!", "seagull")


def test_compatible_question_and_submission_endpoints() -> None:
    with TestClient(create_app(QUESTIONS)) as client:
        questions = client.get("/questions")
        assert questions.status_code == 200
        assert questions.json()[0] == {
            "task_id": "one",
            "question": "What is two plus two?",
            "Level": "1",
            "file_name": "",
        }

        limited_questions = client.get("/questions?limit=1")
        assert limited_questions.status_code == 200
        assert len(limited_questions.json()) == 1

        response = client.post(
            "/submit",
            json={
                "username": "local-user",
                "agent_code": "http://localhost/code",
                "answers": [
                    {"task_id": "one", "submitted_answer": "4"},
                    {"task_id": "two", "submitted_answer": "wrong"},
                ],
            },
        )
        assert response.status_code == 200
        assert response.json()["score"] == 50.0
        assert response.json()["correct_count"] == 1
