from typing import Any, Sequence

from litellm import acompletion


class LLMClient:
    def __init__(self, default_model: str):
        self.default_model = default_model

    async def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        model: str | None = None,
        **kwargs: Any,
    ) -> str:
        response = await acompletion(
            model=model or self.default_model,
            messages=list(messages),
            **kwargs,
        )

        content = response.choices[0].message.content

        if content is None:
            raise RuntimeError("LLM returned no content.")

        return content
