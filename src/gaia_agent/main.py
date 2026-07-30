import asyncio

from gaia_agent.config import settings
from gaia_agent.evaluator import LocalEvaluatorAdapter
from gaia_agent.graph.builder import build_graph


async def main() -> None:
    graph = build_graph()
    adapter = LocalEvaluatorAdapter(
        settings.local_evaluator_url,
        settings.attachment_work_dir,
    )
    result = await adapter.run(graph, recursion_limit=settings.max_super_steps)
    print(result)


if __name__ == "__main__":
    asyncio.run(main())
