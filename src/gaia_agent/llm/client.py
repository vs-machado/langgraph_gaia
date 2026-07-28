from litellm import acompletion


async def complete(
    messages: list[dict],
    *,
    model: str,
) -> str:
    response = await acompletion(
        model=model,
        messages=messages,
    )

    content = response.choices[0].message.content

    if not content:
        raise RuntimeError("Model returned an empty response.")

    return content