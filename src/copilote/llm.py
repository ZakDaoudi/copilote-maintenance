"""Client Azure OpenAI partagé (point de terminaison compatible OpenAI /openai/v1)."""

from openai import OpenAI

from copilote.config import Settings


class LlmNotConfiguredError(RuntimeError):
    pass


def openai_client(settings: Settings) -> OpenAI:
    if not (settings.azure_openai_endpoint and settings.azure_openai_api_key):
        raise LlmNotConfiguredError("Azure OpenAI non configuré (AZURE_OPENAI_ENDPOINT / _API_KEY)")
    return OpenAI(
        base_url=settings.azure_openai_endpoint.rstrip("/") + "/openai/v1/",
        api_key=settings.azure_openai_api_key,
        timeout=30,
        max_retries=2,
    )
