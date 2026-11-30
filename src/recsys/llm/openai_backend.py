"""OpenAI models through the OpenAI API (OPENAI_API_KEY and OPENAI_MODEL, billed per token)."""
from collections.abc import Callable


def openai_completer(model: str | None = None) -> tuple[Callable[[str], str], str]:
    from openai import OpenAI

    if not model:
        raise ValueError("set OPENAI_MODEL in .env to the OpenAI model you want to use")
    client = OpenAI()

    def complete(prompt: str) -> str:
        response = client.responses.create(model=model, input=prompt)
        return response.output_text

    return complete, "openai:%s" % model
