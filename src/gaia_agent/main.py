import argparse
import asyncio

from gaia_agent.config import settings
from gaia_agent.evaluator import GaiaEvaluatorAdapter
from gaia_agent.graph.builder import build_graph
from gaia_agent.observability import create_langfuse_tracing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one GAIA evaluator task.")
    parser.add_argument(
        "--trace",
        action="store_true",
        help="send this run's LangGraph trace to the configured Langfuse instance",
    )
    return parser.parse_args()


async def main(*, trace_enabled: bool = False) -> None:
    graph = build_graph()
    adapter = GaiaEvaluatorAdapter(
        settings.gaia_evaluator_url,
        settings.attachment_work_dir,
    )
    tracing = create_langfuse_tracing(settings, enabled=trace_enabled)
    try:
        result = await adapter.run(
            graph,
            recursion_limit=settings.graph_recursion_limit,
            max_agent_steps=settings.max_agent_steps,
            trace_enabled=trace_enabled,
            tracing=tracing,
        )
    finally:
        if tracing is not None:
            tracing.flush()
    print(result)


if __name__ == "__main__":
    asyncio.run(main(trace_enabled=parse_args().trace))
