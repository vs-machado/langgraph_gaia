import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from gaia_agent.observability import (
    LangfuseConfigurationError,
    create_langfuse_tracing,
)


def _settings(**overrides: Any) -> SimpleNamespace:
    values = {
        "langfuse_public_key": None,
        "langfuse_secret_key": None,
        "langfuse_base_url": "https://cloud.langfuse.com",
        "langfuse_tracing_environment": "test",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_langfuse_tracing_is_disabled_without_explicit_run_opt_in() -> None:
    settings = _settings(langfuse_public_key="pk-test", langfuse_secret_key="sk-test")

    assert create_langfuse_tracing(settings, enabled=False) is None


def test_langfuse_tracing_requires_both_credentials_when_requested() -> None:
    settings = _settings(langfuse_public_key="pk-test")

    with pytest.raises(LangfuseConfigurationError, match="PUBLIC_KEY"):
        create_langfuse_tracing(settings, enabled=True)


def test_langfuse_tracing_builds_callback_without_network(monkeypatch: Any) -> None:
    calls: dict[str, Any] = {}

    class FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            calls["client"] = kwargs

        def flush(self) -> None:
            calls["flushed"] = True

    class FakeCallbackHandler:
        def __init__(self, **kwargs: Any) -> None:
            calls["callback"] = kwargs

    class FakeContext:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    def propagate_attributes(**kwargs: Any) -> FakeContext:
        calls["attributes"] = kwargs
        return FakeContext()

    fake_langfuse = ModuleType("langfuse")
    fake_langfuse.Langfuse = FakeClient
    fake_langfuse.propagate_attributes = propagate_attributes
    fake_langchain = ModuleType("langfuse.langchain")
    fake_langchain.CallbackHandler = FakeCallbackHandler
    monkeypatch.setitem(sys.modules, "langfuse", fake_langfuse)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", fake_langchain)
    settings = _settings(
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
    )

    tracing = create_langfuse_tracing(settings, enabled=True)

    assert tracing is not None
    assert calls["client"] == {
        "public_key": "pk-test",
        "secret_key": "sk-test",
        "base_url": "https://cloud.langfuse.com",
        "environment": "test",
    }
    assert calls["callback"] == {"public_key": "pk-test"}
    with tracing.task_context("task-five"):
        pass
    assert calls["attributes"] == {
        "trace_name": "gaia-task",
        "version": "0.1.0",
        "environment": "test",
        "metadata": {
            "task_id": "task-five",
            "evaluator_source": "gaia-evaluator-api",
            "evaluator_environment": "test",
            "graph_name": "gaia-agent",
            "graph_version": "0.1.0",
        },
    }
    tracing.flush()
    assert calls["flushed"] is True
