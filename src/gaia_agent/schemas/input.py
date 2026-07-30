from typing import TypedDict


class TaskInput(TypedDict):
    task_id: str
    question: str
    file_name: str | None
