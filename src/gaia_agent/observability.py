"""Optional observability setup at the application invocation boundary."""

import logging
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Callable, Protocol

LOGGER = logging.getLogger(__name__)
GRAPH_NAME = "gaia-agent"
GRAPH_VERSION = "0.1.0"


class LangfuseSettings(Protocol):
    langfuse_tracing_enabled: bool
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_base_url: str
    langfuse_tracing_environment: str


@dataclass(frozen=True)
class LangfuseTracing:
    """The callback and lifecycle hooks for one application's Langfuse client."""

    callback: Any
    client: Any
    propagate_attributes: Callable[..., AbstractContextManager[Any]]
    environment: str

    def task_context(self, task_id: str) -> AbstractContextManager[Any]:
        return self.propagate_attributes(
            trace_name="gaia-task",
            version=GRAPH_VERSION,
            environment=self.environment,
            metadata={
                "task_id": task_id,
                "evaluator_source": "gaia-evaluator-api",
                "evaluator_environment": self.environment,
                "graph_name": GRAPH_NAME,
                "graph_version": GRAPH_VERSION,
            },
        )

    def flush(self) -> None:
        self.client.flush()


def create_langfuse_tracing(
    settings: LangfuseSettings,
) -> LangfuseTracing | None:
    """Create Langfuse tracing only when it is explicitly enabled and configured."""
    if not settings.langfuse_tracing_enabled:
        return None
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        LOGGER.warning(
            "Langfuse tracing is enabled but credentials are missing; continuing without tracing."
        )
        return None

    try:
        # Optional runtime dependency: disabled tracing must not import or initialize Langfuse.
        from langfuse import Langfuse, propagate_attributes  # noqa: PLC0415
        from langfuse.langchain import CallbackHandler  # noqa: PLC0415

        client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            base_url=settings.langfuse_base_url,
            environment=settings.langfuse_tracing_environment,
        )
        return LangfuseTracing(
            callback=CallbackHandler(public_key=settings.langfuse_public_key),
            client=client,
            propagate_attributes=propagate_attributes,
            environment=settings.langfuse_tracing_environment,
        )
    except Exception:
        LOGGER.warning("Langfuse tracing is unavailable; continuing without tracing.")
        return None
