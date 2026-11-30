"""Claude through the Anthropic API (ANTHROPIC_API_KEY, billed per token)."""
from collections.abc import Callable

DEFAULT_MODEL = "claude-opus-5-5"
# Attribute extraction is a short, simple task, so low effort is enough. claude-haiku-5-5
# (set ANTHROPIC_MODEL) costs far less for the full catalog; choose after checking quality.
EFFORT = "low"
MAX_TOKENS = 4000          # room for adaptive thinking plus a short JSON reply
# On a policy decline, the API re-runs the request on this model. This uses the explicit
# (array) form of `fallbacks`, which SDK 1.13+ supports; the `fallbacks="default"` form needs
# SDK 1.17+, which some networks don't offer yet. Revisit this model when it is deprecated.
FALLBACK_MODEL = "claude-opus-4-8"
FALLBACK_BETA = "server-side-fallback-2026-06-01"   # the header that goes with the array form
# Haiku models have no server-side fallback; a refusal there simply comes back as an empty reply.
NO_FALLBACK_PREFIX = "claude-haiku"


def request(model: str, prompt: str) -> dict:
    """The Messages API parameters for one attribute-extraction prompt (also used for batches)."""
    return {"model": model, "max_tokens": MAX_TOKENS, "output_config": {"effort": EFFORT},
            "messages": [{"role": "user", "content": prompt}]}


def anthropic_completer(model: str | None = None) -> tuple[Callable[[str], str], str]:
    import anthropic

    model = model or DEFAULT_MODEL
    client = anthropic.Anthropic()

    def complete(prompt: str) -> str:
        if model.startswith(NO_FALLBACK_PREFIX):
            response = client.messages.create(**request(model, prompt))
        else:
            response = client.beta.messages.create(**request(model, prompt), betas=[FALLBACK_BETA],
                                                   fallbacks=[{"model": FALLBACK_MODEL}])
        if response.stop_reason == "refusal":
            return ""          # recorded by enrich.validate as an unparseable reply
        return "".join(block.text for block in response.content if block.type == "text")

    return complete, "anthropic:%s" % model
