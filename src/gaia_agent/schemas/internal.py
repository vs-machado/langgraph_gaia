from typing import NotRequired

from gaia_agent.schemas.input import TaskInput


class AgentGraphInput(TaskInput):
    """Graph input extends the public evaluator task with internal attachment state."""

    file_path: NotRequired[str]
