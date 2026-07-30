import os
import random
import re
import secrets
import string
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

DATASET_ID = "gaia-benchmark/GAIA"
DATASET_CONFIG = "2023_level1"
DATASET_SPLIT = "validation"
SAMPLE_SIZE = 20


class AnswerItem(BaseModel):
    task_id: str
    submitted_answer: str | int | float


class Submission(BaseModel):
    username: str = Field(min_length=1)
    agent_code: str = Field(min_length=10)
    answers: list[AnswerItem]


class ScoreResponse(BaseModel):
    username: str
    score: float
    correct_count: int
    total_attempted: int
    message: str
    timestamp: str


def normalize_number(value: str) -> float:
    for character in ["$", "%", ","]:
        value = value.replace(character, "")
    try:
        return float(value)
    except ValueError:
        return float("inf")


def normalize_text(value: str, remove_punctuation: bool = True) -> str:
    value = re.sub(r"\s", "", value).lower()
    if remove_punctuation:
        value = value.translate(str.maketrans("", "", string.punctuation))
    return value


def split_answer(value: str) -> list[str]:
    return re.split(r"[,;]", value)


def is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def answers_match(model_answer: str | int | float, ground_truth: str) -> bool:
    model_answer = str(model_answer)

    if is_number(ground_truth):
        return normalize_number(model_answer) == float(ground_truth)

    if "," in ground_truth or ";" in ground_truth:
        expected_items = split_answer(ground_truth)
        actual_items = split_answer(model_answer)
        if len(expected_items) != len(actual_items):
            return False

        for actual, expected in zip(actual_items, expected_items):
            if is_number(expected):
                if normalize_number(actual) != float(expected):
                    return False
            elif normalize_text(actual, False) != normalize_text(expected, False):
                return False
        return True

    return normalize_text(model_answer) == normalize_text(ground_truth)


def load_sample() -> list[dict[str, Any]]:
    # Keep dataset clients lazy so importing the API does not initialize heavy dataset support.
    from datasets import load_dataset  # noqa: PLC0415
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    token = os.getenv("HF_TOKEN") or None
    dataset_path = snapshot_download(
        repo_id=DATASET_ID,
        repo_type="dataset",
        token=token,
    )
    dataset = load_dataset(
        dataset_path,
        DATASET_CONFIG,
        split=DATASET_SPLIT,
    )
    if len(dataset) < SAMPLE_SIZE:
        raise RuntimeError(
            f"Expected at least {SAMPLE_SIZE} questions, found {len(dataset)}."
        )

    configured_seed = os.getenv("GAIA_SAMPLE_SEED")
    seed = int(configured_seed) if configured_seed else secrets.randbits(64)
    print(f"GAIA sample seed: {seed}")
    selected_indexes = random.Random(seed).sample(range(len(dataset)), SAMPLE_SIZE)
    root = Path(dataset_path).resolve()
    sample = []

    for index in selected_indexes:
        row = dict(dataset[index])
        file_path = row.get("file_path")
        resolved_file = None
        if file_path:
            candidate = root / file_path
            normalized_candidate = Path(os.path.abspath(candidate))
            try:
                normalized_candidate.relative_to(root)
            except ValueError as error:
                raise RuntimeError(
                    f"Attachment path escapes dataset root: {file_path}"
                ) from error
            # Hugging Face snapshots use symlinks to files in the shared blob cache.
            resolved_file = candidate.resolve()

        sample.append(
            {
                "task_id": row["task_id"],
                "question": row["Question"],
                "Level": str(row["Level"]),
                "file_name": row.get("file_name") or "",
                "file_path": resolved_file,
                "answer": str(row["Final answer"]),
            }
        )

    return sample


def create_app(initial_questions: list[dict[str, Any]] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        load_dotenv()
        questions = (
            initial_questions if initial_questions is not None else load_sample()
        )
        app.state.questions = {question["task_id"]: question for question in questions}
        yield

    app = FastAPI(
        title="Local GAIA Evaluation API",
        description="Local approximation of the Agents Course scoring API.",
        lifespan=lifespan,
    )

    @app.get("/questions")
    async def get_questions(
        limit: int = Query(default=SAMPLE_SIZE, ge=1, le=SAMPLE_SIZE),
    ) -> list[dict[str, Any]]:
        """Return up to ``limit`` questions from the startup sample."""
        return [
            public_question(item) for item in list(app.state.questions.values())[:limit]
        ]

    @app.get("/random-question")
    async def get_random_question() -> dict[str, Any]:
        return public_question(random.choice(list(app.state.questions.values())))

    @app.get("/files/{task_id}")
    async def get_file(task_id: str) -> FileResponse:
        question = app.state.questions.get(task_id)
        if question is None:
            raise HTTPException(status_code=404, detail="Task ID not found.")

        file_path = question["file_path"]
        if file_path is None or not file_path.is_file():
            raise HTTPException(status_code=404, detail="No file found for this task.")
        return FileResponse(file_path, filename=question["file_name"])

    @app.post("/submit", response_model=ScoreResponse)
    async def submit(submission: Submission) -> ScoreResponse:
        task_ids = [answer.task_id for answer in submission.answers]
        if len(task_ids) != len(set(task_ids)):
            raise HTTPException(
                status_code=400, detail="Duplicate task IDs are not allowed."
            )

        unknown_ids = set(task_ids) - app.state.questions.keys()
        if unknown_ids:
            unknown_id = sorted(unknown_ids)[0]
            raise HTTPException(
                status_code=404, detail=f"Task ID not found: {unknown_id}"
            )

        correct_count = sum(
            answers_match(
                answer.submitted_answer,
                app.state.questions[answer.task_id]["answer"],
            )
            for answer in submission.answers
        )
        total_attempted = len(submission.answers)
        score = (
            round(correct_count / total_attempted * 100, 2) if total_attempted else 0.0
        )

        return ScoreResponse(
            username=submission.username,
            score=score,
            correct_count=correct_count,
            total_attempted=total_attempted,
            message="Local approximate evaluation completed.",
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

    return app


def public_question(question: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": question["task_id"],
        "question": question["question"],
        "Level": question["Level"],
        "file_name": question["file_name"],
    }


app = create_app()
