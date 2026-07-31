"""Gradio evaluation and submission interface for the GAIA agent."""

import asyncio
import os
from dataclasses import dataclass
from typing import Any

import gradio as gr

from gaia_agent.evaluator import GaiaEvaluatorAdapter
from gaia_agent.observability import LangfuseTracing, create_langfuse_tracing

DEFAULT_QUESTION_LIMIT = 20
MAX_PARALLEL_AGENT_RUNS = 4


@dataclass(frozen=True)
class AgentRuntime:
    graph: Any
    adapter: GaiaEvaluatorAdapter
    settings: Any


def _create_runtime() -> AgentRuntime:
    # Delay settings validation and graph construction until an operator starts a run.
    # This keeps importing and rendering the Gradio interface independent of .env values.
    from gaia_agent.config import settings  # noqa: PLC0415
    from gaia_agent.graph.builder import build_graph  # noqa: PLC0415

    return AgentRuntime(
        graph=build_graph(),
        adapter=GaiaEvaluatorAdapter(
            settings.gaia_evaluator_url,
            settings.attachment_work_dir,
        ),
        settings=settings,
    )


def _agent_code_url() -> str:
    space_id = os.getenv("SPACE_ID")
    if space_id:
        return f"https://huggingface.co/spaces/{space_id}/tree/main"
    return "local://langgraph-gaia"


async def _run_evaluation(
    runtime: AgentRuntime,
    question_limit: int,
    *,
    trace_enabled: bool = False,
    tracing: LangfuseTracing | None = None,
) -> tuple[list[list[str]], list[dict[str, str]]]:
    questions = await runtime.adapter.list_questions(limit=question_limit)
    semaphore = asyncio.Semaphore(MAX_PARALLEL_AGENT_RUNS)

    async def run_one(
        question: dict[str, str],
    ) -> tuple[list[str], dict[str, str] | None]:
        async with semaphore:
            try:
                run_options: dict[str, Any] = {}
                if trace_enabled:
                    run_options = {"trace_enabled": True, "tracing": tracing}
                output = await runtime.adapter.run_question(
                    runtime.graph,
                    question,
                    recursion_limit=runtime.settings.graph_recursion_limit,
                    max_agent_steps=runtime.settings.max_agent_steps,
                    **run_options,
                )
                return (
                    [question["task_id"], question["question"], output["final_answer"]],
                    output,
                )
            except Exception as error:
                return (
                    [
                        question["task_id"],
                        question["question"],
                        f"AGENT ERROR: {error}",
                    ],
                    None,
                )

    results = await asyncio.gather(*(run_one(question) for question in questions))
    return (
        [row for row, _ in results],
        [output for _, output in results if output is not None],
    )


def run_and_submit_all(
    profile: gr.OAuthProfile | None,
    question_limit: int,
    trace_enabled: bool = False,
) -> tuple[str, list[list[str]] | None]:
    """Run the selected evaluator batch and submit successful answers."""
    if profile is None:
        return "Please Login to Hugging Face with the button.", None

    username = profile.username.strip()
    if not username:
        return "Hugging Face login did not provide a username.", None

    tracing: LangfuseTracing | None = None
    try:
        runtime = _create_runtime()
        tracing = create_langfuse_tracing(runtime.settings, enabled=trace_enabled)
        rows, answers = asyncio.run(
            _run_evaluation(
                runtime,
                int(question_limit),
                trace_enabled=trace_enabled,
                tracing=tracing,
            )
        )
    except Exception as error:
        if tracing is not None:
            tracing.flush()
        return f"Evaluation failed: {error}", None

    try:
        if not answers:
            return "Agent did not produce any answers to submit.", rows
        submission = asyncio.run(
            runtime.adapter.submit_answers(
                username=username,
                agent_code=_agent_code_url(),
                answers=answers,
            )
        )
    except Exception as error:
        return f"Submission failed: {error}", rows
    finally:
        if tracing is not None:
            tracing.flush()

    return (
        "Submission successful!\n"
        f"User: {submission['username']}\n"
        f"Overall score: {submission['score']}% "
        f"({submission['correct_count']}/{submission['total_attempted']} correct)\n"
        f"Message: {submission['message']}",
        rows,
    )


def create_demo() -> gr.Blocks:
    with gr.Blocks(title="GAIA Agent Evaluation Runner") as demo:
        gr.Markdown("# GAIA Agent Evaluation Runner")
        gr.Markdown(
            "**Instructions:**\n\n"
            "1. Log in to Hugging Face using the button below.\n"
            "2. Choose how many evaluator questions to run.\n"
            "3. Click **Run Evaluation & Submit All Answers** to run the agent, "
            "submit completed answers, and inspect the result.\n\n"
            "The selected evaluator URL may be the bundled local evaluator for "
            "development or the compatible Hugging Face evaluator later."
        )
        gr.LoginButton()
        question_limit = gr.Slider(
            label="Questions to run",
            minimum=1,
            maximum=DEFAULT_QUESTION_LIMIT,
            step=1,
            value=DEFAULT_QUESTION_LIMIT,
        )
        trace_enabled = gr.Checkbox(
            label="Enable Langfuse tracing for this batch",
            value=False,
            info="Traces can include prompts, model responses, and tool inputs/outputs.",
        )
        run_button = gr.Button("Run Evaluation & Submit All Answers", variant="primary")
        status_output = gr.Textbox(
            label="Run Status / Submission Result", lines=5, interactive=False
        )
        results_table = gr.Dataframe(
            headers=["Task ID", "Question", "Submitted Answer"],
            datatype=["str", "str", "str"],
            label="Questions and Agent Answers",
            interactive=False,
            wrap=True,
        )

        run_button.click(
            run_and_submit_all,
            inputs=[question_limit, trace_enabled],
            outputs=[status_output, results_table],
        )
    return demo


def main() -> None:
    create_demo().launch(debug=True, share=False)


if __name__ == "__main__":
    main()
