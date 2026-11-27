"""Route de l'assistant documentaire : POST /assistant/ask."""

import logging
from functools import lru_cache

import openai
import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, Field

from copilote.api.ratelimit import RateLimiter, client_ip
from copilote.config import get_settings
from copilote.llm import LlmNotConfiguredError, openai_client
from copilote.rag.assistant import Assistant
from copilote.rag.embeddings import AzureEmbedder
from copilote.rag.store import connect, search

logger = logging.getLogger("copilote.assistant")
router = APIRouter(prefix="/assistant", tags=["assistant"])

REQUESTS = Counter("assistant_requests_total", "Questions à l'assistant", ["outcome"])
TOKENS = Counter("assistant_tokens_total", "Jetons consommés par l'assistant", ["kind"])
LATENCY = Histogram(
    "assistant_latency_seconds", "Durée de réponse de l'assistant", buckets=(1, 2, 4, 8, 16, 32)
)

limiter = RateLimiter(per_ip=10, window_s=60, daily=300)


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3, max_length=500, examples=["Que signifie une hausse de T50 ?"]
    )


class SourceOut(BaseModel):
    ref: int
    source: str
    section: str
    fictional: bool
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    answerable: bool
    sources: list[SourceOut]
    model: str
    latency_ms: int


@lru_cache
def _build_assistant() -> Assistant:
    settings = get_settings()
    embedder = AzureEmbedder(settings)

    def retrieve(question: str, k: int):
        with connect(settings.database_url) as conn:
            return search(conn, question, embedder.embed([question])[0], k)

    return Assistant(
        retrieve,
        openai_client(settings),
        settings.azure_openai_chat_deployment,
        reasoning_effort=settings.azure_openai_reasoning_effort,
    )


def get_assistant() -> Assistant:
    try:
        return _build_assistant()
    except LlmNotConfiguredError as exc:
        raise HTTPException(status_code=503, detail="Assistant non configuré") from exc


@router.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request, assistant: Assistant = Depends(get_assistant)):  # noqa: B008
    """Répond à une question à partir de la documentation indexée, en citant ses sources.

    Si la documentation ne contient pas la réponse, l'assistant le dit (answerable = false).
    """
    allowed, retry_after = limiter.check(client_ip(request))
    if not allowed:
        REQUESTS.labels("rate_limited").inc()
        raise HTTPException(
            status_code=429,
            detail="Trop de questions, réessayez plus tard.",
            headers={"Retry-After": str(retry_after)},
        )
    try:
        result = assistant.ask(body.question.strip())
    except psycopg.Error as exc:
        REQUESTS.labels("db_error").inc()
        raise HTTPException(status_code=503, detail="Base documentaire indisponible") from exc
    except openai.APIError as exc:
        REQUESTS.labels("llm_error").inc()
        logger.warning("Erreur Azure OpenAI : %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Service de langage indisponible") from exc

    outcome = "answered" if result.answerable else "refused"
    REQUESTS.labels(outcome).inc()
    TOKENS.labels("prompt").inc(result.prompt_tokens)
    TOKENS.labels("completion").inc(result.completion_tokens)
    LATENCY.observe(result.latency_ms / 1000)
    # Journal d'audit sans contenu personnel : longueur de la question, sources, coût, durée.
    logger.info(
        "assistant outcome=%s question_chars=%d sources=%s tokens=%d/%d latency_ms=%d",
        outcome,
        len(body.question),
        [s.source for s in result.sources],
        result.prompt_tokens,
        result.completion_tokens,
        result.latency_ms,
    )
    return AskResponse(
        answer=result.answer,
        answerable=result.answerable,
        sources=[SourceOut(**vars(s)) for s in result.sources],
        model=assistant.model,
        latency_ms=result.latency_ms,
    )
