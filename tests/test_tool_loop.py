import asyncio
import importlib
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage


def test_graph_runs_tool_loop_without_tools_on_final_turn(monkeypatch) -> None:
    monkeypatch.setenv("MODEL", "test-model")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    supervisor_module = importlib.import_module("gaia_agent.nodes.supervisor")
    builder = importlib.import_module("gaia_agent.graph.builder")

    class FakeLLM:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.responses = [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calculate",
                            "args": {"expression": "1 + 1"},
                            "id": "calculate-1",
                        }
                    ],
                ),
                AIMessage(content='{"final_answer":"2"}'),
            ]

        async def chat(self, messages, *, tools=None, tool_choice=None, **kwargs):
            self.calls.append(
                {
                    "messages": list(messages),
                    "tools": tools,
                    "tool_choice": tool_choice,
                    **kwargs,
                }
            )
            return self.responses.pop(0)

    fake_llm = FakeLLM()
    monkeypatch.setattr(supervisor_module, "supervisor_llm", fake_llm)
    graph = builder.build_graph()

    result = asyncio.run(
        graph.ainvoke(
            {
                "task_id": "task-one",
                "question": "What is 1 + 1?",
                "file_name": None,
                "messages": [],
            },
            config={"recursion_limit": 6, "configurable": {"max_agent_steps": 2}},
        )
    )

    assert result == {"task_id": "task-one", "final_answer": "2"}
    assert fake_llm.calls[0]["tools"] is not None
    assert fake_llm.calls[0]["tool_choice"] == "auto"
    assert fake_llm.calls[0]["thinking"] == {"type": "enabled"}
    assert {
        definition["function"]["name"] for definition in fake_llm.calls[0]["tools"]
    } >= {
        "calculate",
        "read_file",
    }
    assert fake_llm.calls[1]["tools"] is None
    assert fake_llm.calls[1]["tool_choice"] is None
    assert fake_llm.calls[1]["thinking"] == {"type": "disabled"}
    assert fake_llm.calls[1]["response_format"] == {"type": "json_object"}
    assert not any(
        isinstance(message, (AIMessage, ToolMessage))
        for message in fake_llm.calls[1]["messages"]
    )
    assert "Result: 2" in fake_llm.calls[1]["messages"][1].content


def test_litellm_client_preserves_tool_calls(monkeypatch) -> None:
    client_module = importlib.import_module("gaia_agent.llm.client")

    async def fake_completion(**kwargs):
        assert kwargs["tools"] == [
            {"type": "function", "function": {"name": "calculate"}}
        ]
        assert kwargs["messages"] == [{"role": "user", "content": "Calculate."}]
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        reasoning_content="I should call calculate.",
                        tool_calls=[
                            {
                                "id": "call-1",
                                "function": {
                                    "name": "calculate",
                                    "arguments": '{"expression": "1 + 1"}',
                                },
                            }
                        ],
                    )
                )
            ]
        )

    monkeypatch.setattr(client_module, "acompletion", fake_completion)
    response = asyncio.run(
        client_module.LLMClient("test-model").chat(
            [HumanMessage("Calculate.")],
            tools=[{"type": "function", "function": {"name": "calculate"}}],
        )
    )

    assert response.tool_calls == [
        {
            "name": "calculate",
            "args": {"expression": "1 + 1"},
            "id": "call-1",
            "type": "tool_call",
        }
    ]
    assert response.additional_kwargs == {
        "reasoning_content": "I should call calculate."
    }


def test_litellm_client_replays_deepseek_reasoning_content(monkeypatch) -> None:
    client_module = importlib.import_module("gaia_agent.llm.client")
    prior_message = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calculate",
                "args": {"expression": "1 + 1"},
                "id": "call-1",
            }
        ],
        additional_kwargs={"reasoning_content": "I should calculate this."},
    )

    async def fake_completion(**kwargs):
        assert kwargs["messages"][0]["reasoning_content"] == "I should calculate this."
        assert "tool_choice" not in kwargs or kwargs["tool_choice"] is None
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content="2", tool_calls=None))
            ]
        )

    monkeypatch.setattr(client_module, "acompletion", fake_completion)
    response = asyncio.run(
        client_module.LLMClient("test-model").chat(
            [prior_message, ToolMessage(content="Result: 2", tool_call_id="call-1")],
            tools=None,
        )
    )

    assert response.content == "2"


def test_litellm_client_logs_deepseek_reasoning(monkeypatch) -> None:
    client_module = importlib.import_module("gaia_agent.llm.client")

    class FakeGeneration:
        def __init__(self) -> None:
            self.updates: list[dict] = []
            self.ended = False

        def update(self, **kwargs) -> None:
            self.updates.append(kwargs)

        def end(self) -> None:
            self.ended = True

    class FakeGenerationClient:
        def __init__(self) -> None:
            self.kwargs: dict = {}
            self.generation = FakeGeneration()

        def start_as_current_observation(self, **kwargs):
            self.kwargs = kwargs
            generation = self.generation

            class FakeContext:
                def __enter__(self):
                    return generation

                def __exit__(self, *args) -> None:
                    generation.end()

            return FakeContext()

    async def fake_completion(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="2",
                        reasoning_content="I should calculate this.",
                        tool_calls=None,
                    )
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=4,
                completion_tokens=6,
                total_tokens=10,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=3),
            ),
        )

    monkeypatch.setattr(client_module, "acompletion", fake_completion)
    generation_client = FakeGenerationClient()
    response = asyncio.run(
        client_module.LLMClient("deepseek/deepseek-reasoner").chat(
            [HumanMessage("Calculate.")],
            thinking={"type": "enabled"},
            generation_client=generation_client,
        )
    )

    assert response.additional_kwargs["reasoning_content"] == (
        "I should calculate this."
    )
    assert generation_client.kwargs == {
        "name": "deepseek-chat",
        "as_type": "generation",
        "model": "deepseek/deepseek-reasoner",
        "input": [{"role": "user", "content": "Calculate."}],
        "metadata": {"provider": "litellm", "thinking": {"type": "enabled"}},
    }
    assert generation_client.generation.updates == [
        {
            "output": {
                "content": "2",
                "reasoning_content": "I should calculate this.",
            },
            "usage_details": {
                "prompt_tokens": 4,
                "completion_tokens": 6,
                "total_tokens": 10,
                "reasoning_tokens": 3,
            },
        }
    ]
    assert generation_client.generation.ended


def test_litellm_client_rejects_unstructured_dsml_tool_calls(monkeypatch) -> None:
    client_module = importlib.import_module("gaia_agent.llm.client")

    async def fake_completion(**kwargs):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="<dSmL>tool_calls", tool_calls=None)
                )
            ]
        )

    monkeypatch.setattr(client_module, "acompletion", fake_completion)

    with pytest.raises(
        RuntimeError,
        match="unsupported DSML tool-call text",
    ):
        asyncio.run(
            client_module.LLMClient("test-model").chat(
                [HumanMessage("Calculate.")],
            )
        )


def test_supervisor_retries_dsml_once_without_thinking(monkeypatch) -> None:
    supervisor_module = importlib.import_module("gaia_agent.nodes.supervisor")
    client_module = importlib.import_module("gaia_agent.llm.client")

    class FakeLLM:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        async def chat(self, messages, **kwargs):
            self.calls.append(kwargs)
            if len(self.calls) == 1:
                raise client_module.UnsupportedToolProtocolError("DSML")
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculate",
                        "args": {"expression": "2 + 2"},
                        "id": "calculate-2",
                    }
                ],
            )

    fake_llm = FakeLLM()
    monkeypatch.setattr(supervisor_module, "supervisor_llm", fake_llm)

    result = asyncio.run(
        supervisor_module.supervisor(
            {
                "task_id": "task-two",
                "question": "Calculate 2 + 2.",
                "file_name": None,
                "messages": [],
            },
            {"configurable": {"max_agent_steps": 5}},
        )
    )

    assert len(result["messages"][0].tool_calls) == 1
    assert fake_llm.calls[0]["tool_choice"] == "auto"
    assert fake_llm.calls[0]["thinking"] == {"type": "enabled"}
    assert fake_llm.calls[1]["tool_choice"] == "auto"
    assert fake_llm.calls[1]["thinking"] == {"type": "disabled"}
