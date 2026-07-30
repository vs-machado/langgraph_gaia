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
available to the graph as internal `file_path` state. The graph does not send
answers to an evaluator submission endpoint.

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
   GAIA_EVALUATOR_URL=http://127.0.0.1:8000
   ATTACHMENT_WORK_DIR=.gaia_attachments
   ```

   `MODEL` is the LiteLLM model identifier used by the agent. `HF_TOKEN` is also
   required when starting the bundled evaluator against the gated GAIA dataset.

## Local evaluator mock

The repository includes a FastAPI development approximation of the evaluator.
It selects 20 GAIA 2023 Level 1 validation tasks at startup and provides
`GET /questions?limit=N` (from 1 to 20), `GET /random-question`,
`GET /files/{task_id}`, and `POST /submit`.

```shell
uv run uvicorn local_evaluator:app
```

Set `GAIA_SAMPLE_SEED` to reproduce its sampled questions. The agent currently
uses only the question and file endpoints; it does not call `POST /submit`.

## Run the agent

With the evaluator running and `.env` configured:

```shell
uv run python -m gaia_agent.main
```

The agent has a five-turn reasoning budget. On the fifth turn it synthesizes a
final answer without using more tools; a separate internal recursion limit
leaves room for graph finalization.

## Web interface

Run the local evaluator first, then launch the Gradio interface:

```shell
uv run python -m gaia_agent.app
```

Choose **Questions to load** (1 to 20; default 20), use **Load questions** to view
that many public evaluator tasks, choose one, and use **Run selected task** to
see its final agent answer in the table. The interface does not submit answers.

## Tools

The agent has bounded, read-only tools for:

- UTF-8 text plus Markdown source
- JSON, YAML, and HTML normalization/readable extraction
- PDF and DOCX text extraction
- CSV, TSV, and XLSX content extraction
- Image metadata and OCR when local Tesseract is available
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

Then run:

```shell
uv run python -m gaia_agent.main --trace
```

Without `--trace`, no Langfuse client or callback is initialized, even when
credentials are present. With `--trace`, both keys are required. Traces can
include model prompts/responses and tool inputs/outputs; use a development
instance you trust and do not place secrets or sensitive attachment content in
tasks you trace.

## Verification

```shell
uv run ruff check .
uv run ruff format --check .
uv run pytest
git diff --check
```
