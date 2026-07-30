import asyncio

from gaia_agent.graph.builder import build_graph
from gaia_agent.config import settings


async def main() -> None:
    graph = build_graph()

    result = await graph.ainvoke(
        {"question": "test", "messages": []},
        config={"recursion_limit": settings.max_super_steps},
    )

    print(result)


if __name__ == "__main__":
    asyncio.run(main())
