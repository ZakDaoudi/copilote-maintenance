"""Calcul des embeddings via Azure OpenAI."""

from typing import Protocol

from copilote.config import Settings
from copilote.llm import openai_client

EMBEDDING_DIM = 1536  # text-embedding-3-small


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class AzureEmbedder:
    def __init__(self, settings: Settings, batch_size: int = 64):
        self.client = openai_client(settings)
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
