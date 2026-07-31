# LangGraph GAIA

A local development workspace for a GAIA task-solving agent. The agent fetches a
public task from a GAIA evaluator API, optionally downloads its attachment, and
runs a bounded LangGraph tool loop to produce a `TaskOutput` containing the task
ID and final answer.

## Architecture

```text
GAIA evaluator API -> GaiaEvaluatorAdapter -> downloaded local attachment
                                             -> LangGraph agent -> TaskOutput
```

The CLI adapter uses `GET /random-question`; the web interface uses
`GET /questions?limit=N`. When `file_name` is present, both use
`GET /files/{task_id}`. Attachments are stored in `ATTACHMENT_WORK_DIR` and made
available to the graph as internal `file_path` state. The web interface maps a
completed `TaskOutput` to the evaluator submission transport only after the
operator starts a batch run.

## Setup

1. Accept access conditions for the
   [GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA).
2. Install dependencies:

   ```shell
   uv sync --all-extras
   ```

3. Copy `.env.example` to `.env` and set at least:

   ```dotenv
   MODEL=
   DEEPSEEK_API_KEY=
   GAIA_EVALUATOR_URL=https://agents-course-unit4-scoring.hf.space
   ATTACHMENT_WORK_DIR=.gaia_attachments
   ```

   `MODEL` is the LiteLLM model identifier used by the agent. `HF_TOKEN` is also
   required when starting the bundled evaluator against the gated GAIA dataset.

> **Upstream attachment warning:** As verified on July 31, 2026, the official
> Hugging Face evaluator consistently returned HTTP 404 for sampled PNG, MP3,
> XLSX, and Python attachments from `GET /files/{task_id}`, reporting that no file
> path was associated with each task ID. Questions requiring those files cannot
> be answered reliably until the upstream evaluator restores them, so submission
> scores may reflect unavailable attachments rather than agent behavior.

## Local evaluator mock

The repository includes a FastAPI development approximation of the evaluator.
It loads the GAIA 2023 Level 1 validation pool at startup and randomly selects a
fresh batch for each `GET /questions?limit=N` request (from 1 to 20). It provides
`GET /random-question`,
`GET /files/{task_id}`, and `POST /submit`.

```shell
uv run uvicorn local_evaluator:app
```

Without `GAIA_SAMPLE_SEED`, each benchmark batch gets a fresh sample. Set
`GAIA_SAMPLE_SEED` in `.env` to reuse the same sampled questions across requests
and evaluator restarts. The web interface uses `POST /submit` after a successful
batch run, allowing the same contract to be tested locally before targeting the
compatible Hugging Face evaluator.

## Run the agent

With the evaluator running and `.env` configured:

```shell
uv run python -m gaia_agent.main
```

The agent has a five-turn reasoning budget. On the fifth turn it synthesizes a
final answer without using more tools; a separate internal recursion limit
leaves room for graph finalization.

Every candidate answer then passes through a non-thinking, tool-free JSON output
step. The graph validates that envelope before exposing only its `final_answer`
value to the evaluator.

## Web interface

Launch the Gradio interface:

```shell
uv run python -m gaia_agent.app
```

To use the bundled local evaluator instead, set
`GAIA_EVALUATOR_URL=http://127.0.0.1:8000` in `.env` and start it first.

Log in with Hugging Face, choose **Questions to run** (1 to 20; default 20), and
use **Run Evaluation & Submit All Answers**. It fetches that many public tasks,
runs the agent for each, submits successful answers, and shows the evaluator
result plus the final-answer table. Locally, `local://langgraph-gaia` is used as
the agent-code identifier. On a Hugging Face Space, `SPACE_ID` automatically
produces the public source URL used in the submission.

The Login button uses Gradio's Hugging Face OAuth integration. When developing
outside a Space, authenticate the local Hugging Face CLI first so Gradio can use
the mocked local profile; on a Space, Hugging Face provides the profile.

## Tools

The agent has bounded, read-only tools for:

- UTF-8 text plus Markdown source
- JSON, YAML, and HTML normalization/readable extraction
- PDF and DOCX text extraction
- PPTX text extraction grouped by slide
- CSV and TSV content extraction; XLSX values, cell coordinates, and RGB fills
- Image metadata and OCR when local Tesseract is available
- Local MP3, WAV, M4A, OGG, and FLAC transcription using faster-whisper
  (CPU/int8; up to 10 minutes and 10 MB per attachment)
- Safe mathematical calculation and deterministic list sorting
- Serper Google-result search (`SERPER_API_KEY`) and readable public HTTP(S) page
  extraction

## Langfuse development tracing

Tracing is opt-in for each run. Configure the self-hosted development instance
in `.env`:

```dotenv
LANGFUSE_BASE_URL=http://localhost:3000
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_TRACING_ENVIRONMENT=development
```

For a single CLI task, run:

```shell
uv run python -m gaia_agent.main --trace
```

Without `--trace`, no Langfuse client or callback is initialized, even when
credentials are present. With `--trace`, both keys are required. Traces can
include model prompts/responses and tool inputs/outputs; use a development
instance you trust and do not place secrets or sensitive attachment content in
tasks you trace. In the Gradio interface, enable **Enable Langfuse tracing for
this batch** for the same explicit opt-in behavior.
Raw LiteLLM calls are recorded as Langfuse generation observations, including
DeepSeek `reasoning_content` when the provider returns it.

## Verification

```shell
uv run ruff check .
uv run ruff format --check .
uv run pytest
git diff --check
```
