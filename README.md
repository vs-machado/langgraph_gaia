# LangGraph GAIA

A clean workspace for building a GAIA submission agent with LangGraph. LangGraph
is intentionally not installed or initialized yet.

The repository includes a FastAPI approximation of the GAIA course scoring API
so the submission flow can be developed locally before using the official API.

## Setup

1. Accept the access conditions for the
   [GAIA dataset](https://huggingface.co/datasets/gaia-benchmark/GAIA).
2. Create and activate a virtual environment.
3. Install the project with `pip install -e ".[dev]"`.
4. Log in with `hf auth login`, or copy `.env.example` to `.env` and set
   `HF_TOKEN`.

## Local evaluator

Start the mock API:

```shell
uvicorn local_evaluator:app
```

It randomly selects 20 questions from the public GAIA 2023 Level 1 validation
set and prints the generated seed. Set `GAIA_SAMPLE_SEED` to reproduce a sample.
The API exposes `GET /questions`, `GET /random-question`,
`GET /files/{task_id}`, and `POST /submit`.

`submission.py` points to the local API. The official course endpoint is kept
there as a commented alternative for later use.

## Tests

```shell
pytest
```
