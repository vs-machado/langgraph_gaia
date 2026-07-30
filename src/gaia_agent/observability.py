"""Optional observability setup at the application invocation boundary."""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Callable, Protocol

GRAPH_NAME = "gaia-agent"
GRAPH_VERSION = "0.1.0"


class LangfuseSettings(Protocol):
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


class LangfuseConfigurationError(RuntimeError):
    """Raised when explicitly requested Langfuse tracing is not configured."""


def create_langfuse_tracing(
    settings: LangfuseSettings, *, enabled: bool
) -> LangfuseTracing | None:
    """Create tracing only for an explicit run-level opt-in."""
    if not enabled:
        return None
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        raise LangfuseConfigurationError(
            "Langfuse tracing requires LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY."
        )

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
    except Exception as error:
        raise LangfuseConfigurationError(
            "Langfuse tracing could not be initialized; check its configuration."
        ) from error
