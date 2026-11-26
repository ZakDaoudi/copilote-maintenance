"""Calcul des embeddings via Azure OpenAI (point de terminaison compatible OpenAI /openai/v1)."""

from typing import Protocol

from copilote.config import Settings

EMBEDDING_DIM = 1536  # text-embedding-3-small


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class AzureEmbedder:
    def __init__(self, settings: Settings, batch_size: int = 64):
        from openai import OpenAI

        if not (settings.azure_openai_endpoint and settings.azure_openai_api_key):
            raise RuntimeError("Azure OpenAI non configuré (AZURE_OPENAI_ENDPOINT / _API_KEY)")
        self.client = OpenAI(
            base_url=settings.azure_openai_endpoint.rstrip("/") + "/openai/v1/",
            api_key=settings.azure_openai_api_key,
        )
        self.model = settings.azure_openai_embedding_deployment
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            response = self.client.embeddings.create(
                model=self.model, input=texts[i : i + self.batch_size]
            )
            vectors.extend(item.embedding for item in response.data)
        return vectors
