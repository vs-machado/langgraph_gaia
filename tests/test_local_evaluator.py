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
        assert {item["task_id"] for item in questions.json()} == {"one", "two"}
        assert {item["task_id"]: item for item in questions.json()}["one"] == {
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


def test_question_batches_change_between_requests(monkeypatch) -> None:
    monkeypatch.delenv("GAIA_SAMPLE_SEED", raising=False)
    with TestClient(create_app(QUESTIONS)) as client:
        first = client.get("/questions?limit=1").json()[0]["task_id"]
        second = client.get("/questions?limit=1").json()[0]["task_id"]

    assert first != second


def test_seeded_question_batch_is_fixed(monkeypatch) -> None:
    monkeypatch.setenv("GAIA_SAMPLE_SEED", "123")
    with TestClient(create_app(QUESTIONS)) as client:
        first = client.get("/questions").json()
        second = client.get("/questions").json()
    with TestClient(create_app(QUESTIONS)) as client:
        restarted = client.get("/questions").json()

    assert first == second == restarted
