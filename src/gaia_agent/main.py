import asyncio

from gaia_agent.graph.builder import build_graph

async def main() -> None:
  graph = build_graph()

  result = await graph.ainvoke({
      "question": "test",
      "messages": []
    }
  )

  print(result)

if __name__ == "__main__":
  asyncio.run(main())