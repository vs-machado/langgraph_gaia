import asyncio

from gaia_agent.config import settings
from gaia_agent.evaluator import GaiaEvaluatorAdapter
from gaia_agent.graph.builder import build_graph
from gaia_agent.observability import create_langfuse_tracing


async def main() -> None:
    graph = build_graph()
    adapter = GaiaEvaluatorAdapter(
        settings.gaia_evaluator_url,
        settings.attachment_work_dir,
    )
    tracing = create_langfuse_tracing(settings)
    try:
        result = await adapter.run(
            graph,
            recursion_limit=settings.max_super_steps,
            tracing=tracing,
        )
    finally:
        if tracing is not None:
            tracing.flush()
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
