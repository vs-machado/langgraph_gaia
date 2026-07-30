"""Gradio operator interface for inspecting GAIA questions and agent answers."""

import asyncio
from dataclasses import dataclass
from typing import Any

import gradio as gr

from gaia_agent.evaluator import EvaluatorQuestion, GaiaEvaluatorAdapter

DEFAULT_QUESTION_LIMIT = 20


@dataclass(frozen=True)
class AgentRuntime:
    graph: Any
    adapter: GaiaEvaluatorAdapter
    settings: Any


def _create_runtime() -> AgentRuntime:
    # Delay settings validation and graph construction until an operator runs an action.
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


def _question_rows(questions: list[EvaluatorQuestion]) -> list[list[str]]:
    return [
        [item["task_id"], item["question"], item["file_name"], ""] for item in questions
    ]


def load_questions(
    question_limit: int,
) -> tuple[list[list[str]], gr.Dropdown, list[EvaluatorQuestion], list[list[str]], str]:
    """Fetch public questions only when the operator explicitly asks for them."""
    try:
        questions = asyncio.run(
            _create_runtime().adapter.list_questions(limit=int(question_limit))
        )
    except Exception as error:
        return [], gr.Dropdown(choices=[]), [], [], f"Unable to load questions: {error}"

    choices = [item["task_id"] for item in questions]
    return (
        _question_rows(questions),
        gr.Dropdown(choices=choices, value=choices[0] if choices else None),
        questions,
        _question_rows(questions),
        f"Loaded {len(questions)} questions.",
    )


def show_question(
    task_id: str | None, questions: list[EvaluatorQuestion]
) -> tuple[str, str]:
    for item in questions:
        if item["task_id"] == task_id:
            return item["question"], item["file_name"] or "No attachment"
    return "", ""


def run_selected_question(
    task_id: str | None,
    questions: list[EvaluatorQuestion],
    rows: list[list[str]],
) -> tuple[list[list[str]], list[list[str]], str]:
    selected = next((item for item in questions if item["task_id"] == task_id), None)
    if selected is None:
        return rows, rows, "Select a question before running the agent."

    try:
        runtime = _create_runtime()
        output = asyncio.run(
            runtime.adapter.run_question(
                runtime.graph,
                selected,
                recursion_limit=runtime.settings.graph_recursion_limit,
                max_agent_steps=runtime.settings.max_agent_steps,
            )
        )
    except Exception as error:
        return rows, rows, f"Agent error for {task_id}: {error}"

    updated_rows = [list(row) for row in rows]
    for row in updated_rows:
        if row[0] == output["task_id"]:
            row[3] = output["final_answer"]
            break
    return updated_rows, updated_rows, f"Agent completed task {output['task_id']}."


def create_demo() -> gr.Blocks:
    with gr.Blocks(title="GAIA Agent Runner") as demo:
        gr.Markdown("# GAIA Agent Runner")
        gr.Markdown(
            "Load public evaluator questions, run one selected task, and inspect the "
            "agent's final answer. This interface does not submit answers."
        )
        question_state = gr.State([])
        results_state = gr.State([])
        with gr.Row():
            load_button = gr.Button("Load questions")
            question_limit = gr.Slider(
                label="Questions to load",
                minimum=1,
                maximum=DEFAULT_QUESTION_LIMIT,
                step=1,
                value=DEFAULT_QUESTION_LIMIT,
            )
            task_selector = gr.Dropdown(label="Task", choices=[])
            run_button = gr.Button("Run selected task", variant="primary")
        question_text = gr.Textbox(label="Question", lines=6, interactive=False)
        attachment = gr.Textbox(label="Attachment", interactive=False)
        status = gr.Textbox(label="Status", interactive=False)
        results = gr.Dataframe(
            headers=["Task ID", "Question", "Attachment", "Agent answer"],
            datatype=["str", "str", "str", "str"],
            label="Questions and agent answers",
            interactive=False,
            wrap=True,
        )

        load_button.click(
            load_questions,
            inputs=[question_limit],
            outputs=[results, task_selector, question_state, results_state, status],
        )
        task_selector.change(
            show_question,
            inputs=[task_selector, question_state],
            outputs=[question_text, attachment],
        )
        run_button.click(
            run_selected_question,
            inputs=[task_selector, question_state, results_state],
            outputs=[results, results_state, status],
        )
    return demo


def main() -> None:
    create_demo().launch()


if __name__ == "__main__":
    main()
