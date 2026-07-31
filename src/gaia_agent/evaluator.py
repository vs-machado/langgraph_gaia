"""Adapter from the GAIA evaluator API to the LangGraph agent."""

import re
from pathlib import Path
from typing import Any, Protocol, TypedDict
from urllib.parse import quote

import httpx

from gaia_agent.observability import LangfuseTracing
from gaia_agent.schemas.input import TaskInput
from gaia_agent.schemas.output import TaskOutput

HTTP_TIMEOUT_SECONDS = 10.0
MAX_ATTACHMENT_BYTES = 10 * 1_048_576


class GaiaEvaluatorError(RuntimeError):
    """A GAIA evaluator response or attachment could not be used safely."""


class EvaluatorQuestion(TypedDict):
    task_id: str
    question: str
    file_name: str


class EvaluatorSubmissionResult(TypedDict):
    username: str
    score: float
    correct_count: int
    total_attempted: int
    message: str


class CompiledGraph(Protocol):
    async def ainvoke(
        self, input: dict[str, Any], config: dict[str, Any]
    ) -> dict[str, Any]: ...


class GaiaEvaluatorAdapter:
    """Fetch GAIA evaluator tasks, persist public attachments, and run the graph."""

    def __init__(
        self,
        api_url: str,
        attachment_work_dir: Path,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.api_url = api_url.rstrip("/")
        self.attachment_work_dir = attachment_work_dir
        self.transport = transport

    async def run(
        self,
        graph: CompiledGraph,
        *,
        recursion_limit: int,
        max_agent_steps: int,
        trace_enabled: bool = False,
        tracing: LangfuseTracing | None = None,
    ) -> TaskOutput:
        async with httpx.AsyncClient(
            base_url=self.api_url,
            timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
            transport=self.transport,
        ) as client:
            question = await self._fetch_question(client)
        return await self.run_question(
            graph,
            question,
            recursion_limit=recursion_limit,
            max_agent_steps=max_agent_steps,
            trace_enabled=trace_enabled,
            tracing=tracing,
        )

    async def list_questions(
        self, *, limit: int | None = None
    ) -> list[EvaluatorQuestion]:
        """Return public evaluator questions for the local operator interface."""
        async with httpx.AsyncClient(
            base_url=self.api_url,
            timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
            transport=self.transport,
        ) as client:
            try:
                params = {"limit": limit} if limit is not None else None
                response = await client.get("/questions", params=params)
                response.raise_for_status()
                payload = response.json()
            except (httpx.HTTPError, ValueError) as error:
                raise GaiaEvaluatorError(
                    "Unable to fetch evaluator questions."
                ) from error

        if not isinstance(payload, list):
            raise GaiaEvaluatorError("Evaluator questions response is malformed.")
        return [self._question_from_payload(item) for item in payload]

    async def run_question(
        self,
        graph: CompiledGraph,
        question: EvaluatorQuestion,
        *,
        recursion_limit: int,
        max_agent_steps: int,
        trace_enabled: bool = False,
        tracing: LangfuseTracing | None = None,
    ) -> TaskOutput:
        """Run one already-selected public evaluator question through the graph."""
        task_input: TaskInput = {
            "task_id": question["task_id"],
            "question": question["question"],
            "file_name": question["file_name"] or None,
        }
        graph_input: dict[str, Any] = dict(task_input)
        if question["file_name"]:
            async with httpx.AsyncClient(
                base_url=self.api_url,
                timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
                transport=self.transport,
            ) as client:
                graph_input["file_path"] = str(
                    await self._download_attachment(client, question)
                )

        config: dict[str, Any] = {
            "recursion_limit": recursion_limit,
            "run_name": "gaia-agent-run",
            "configurable": {"max_agent_steps": max_agent_steps},
        }
        if trace_enabled:
            if tracing is None:
                raise GaiaEvaluatorError("Tracing was requested but is unavailable.")
            config["callbacks"] = [tracing.callback]
            config["configurable"]["langfuse_client"] = tracing.client
            with tracing.task_context(task_input["task_id"]):
                result = await graph.ainvoke(graph_input, config=config)
        else:
            result = await graph.ainvoke(graph_input, config=config)
        return self._to_task_output(task_input, result)

    async def submit_answers(
        self,
        *,
        username: str,
        agent_code: str,
        answers: list[TaskOutput],
    ) -> EvaluatorSubmissionResult:
        """Submit completed answers using the evaluator's transport contract."""
        try:
            async with httpx.AsyncClient(
                base_url=self.api_url,
                timeout=httpx.Timeout(HTTP_TIMEOUT_SECONDS),
                transport=self.transport,
            ) as client:
                response = await client.post(
                    "/submit",
                    json={
                        "username": username,
                        "agent_code": agent_code,
                        "answers": [
                            {
                                "task_id": answer["task_id"],
                                "submitted_answer": answer["final_answer"],
                            }
                            for answer in answers
                        ],
                    },
                )
                response.raise_for_status()
                payload = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise GaiaEvaluatorError("Unable to submit evaluator answers.") from error

        if not isinstance(payload, dict):
            raise GaiaEvaluatorError("Evaluator submission response is malformed.")
        required_fields = (
            "username",
            "score",
            "correct_count",
            "total_attempted",
            "message",
        )
        if any(field not in payload for field in required_fields):
            raise GaiaEvaluatorError("Evaluator submission response is malformed.")
        return {
            "username": str(payload["username"]),
            "score": float(payload["score"]),
            "correct_count": int(payload["correct_count"]),
            "total_attempted": int(payload["total_attempted"]),
            "message": str(payload["message"]),
        }

    async def _fetch_question(self, client: httpx.AsyncClient) -> EvaluatorQuestion:
        try:
            response = await client.get("/random-question")
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise GaiaEvaluatorError(
                "Unable to fetch GAIA evaluator question."
            ) from error

        return self._question_from_payload(payload)

    @staticmethod
    def _question_from_payload(payload: Any) -> EvaluatorQuestion:
        if not isinstance(payload, dict):
            raise GaiaEvaluatorError("GAIA evaluator question response is malformed.")
        task_id = payload.get("task_id")
        question = payload.get("question")
        file_name = payload.get("file_name", "")
        if (
            not isinstance(task_id, str)
            or not task_id.strip()
            or not isinstance(question, str)
            or not question.strip()
            or not isinstance(file_name, str)
        ):
            raise GaiaEvaluatorError("GAIA evaluator question response is malformed.")
        return {
            "task_id": task_id,
            "question": question,
            "file_name": file_name,
        }

    async def _download_attachment(
        self, client: httpx.AsyncClient, question: EvaluatorQuestion
    ) -> Path:
        destination = self._attachment_destination(
            question["task_id"], question["file_name"]
        )
        try:
            async with client.stream(
                "GET", f"/files/{quote(question['task_id'], safe='')}"
            ) as response:
                response.raise_for_status()
                content_length = response.headers.get("content-length")
                if (
                    content_length
                    and content_length.isdigit()
                    and int(content_length) > MAX_ATTACHMENT_BYTES
                ):
                    raise GaiaEvaluatorError("GAIA evaluator attachment is too large.")
                size = 0
                with destination.open("wb") as stream:
                    async for chunk in response.aiter_bytes():
                        size += len(chunk)
                        if size > MAX_ATTACHMENT_BYTES:
                            raise GaiaEvaluatorError(
                                "GAIA evaluator attachment is too large."
                            )
                        stream.write(chunk)
        except GaiaEvaluatorError:
            destination.unlink(missing_ok=True)
            raise
        except (httpx.HTTPError, OSError) as error:
            destination.unlink(missing_ok=True)
            raise GaiaEvaluatorError(
                "Unable to download GAIA evaluator attachment."
            ) from error
        return destination

    def _attachment_destination(self, task_id: str, file_name: str) -> Path:
        root = self.attachment_work_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)
        original_name = file_name.replace("\\", "/").rsplit("/", 1)[-1]
        safe_task_id = _safe_component(task_id, "task")
        safe_name = _safe_component(original_name, "attachment")
        destination = (root / f"{safe_task_id}_{safe_name}").resolve()
        try:
            destination.relative_to(root)
        except ValueError as error:
            raise GaiaEvaluatorError(
                "GAIA evaluator attachment filename is unsafe."
            ) from error
        return destination

    @staticmethod
    def _to_task_output(task_input: TaskInput, result: dict[str, Any]) -> TaskOutput:
        final_answer = result.get("final_answer")
        if not isinstance(final_answer, str):
            raise GaiaEvaluatorError("Graph result did not contain a final answer.")
        return {"task_id": task_input["task_id"], "final_answer": final_answer}


def _safe_component(value: str, fallback: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return sanitized or fallback
