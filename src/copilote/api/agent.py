"""Routes de l'agent de diagnostic : POST /agent/diagnose et POST /agent/demo/{unit}."""

import logging
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from prometheus_client import Counter
from pydantic import BaseModel, Field

from copilote.agent.graph import build_graph
from copilote.api.ratelimit import RateLimiter, client_ip
from copilote.api.schemas import Cycle
from copilote.config import get_settings
from copilote.llm import LlmNotConfiguredError, openai_client
from copilote.ml.data import load_split, load_test_truth
from copilote.ml.predictor import ModelNotAvailableError, load_bundle, predict_rul
from copilote.monitoring.drift import record as record_drift

logger = logging.getLogger("copilote.agent")
router = APIRouter(prefix="/agent", tags=["agent"])
RUNS = Counter("agent_runs_total", "Diagnostics produits par l'agent", ["level", "writer"])
limiter = RateLimiter(per_ip=5, window_s=60, daily=200)


class DiagnoseRequest(BaseModel):
    engine_id: str | None = Field(default=None, max_length=50)
    cycles: list[Cycle] = Field(min_length=1, max_length=500)


class Graph:
    """Graphe compilé + nom du modèle de rédaction (pour la réponse)."""

    def __init__(self, compiled, writer: str):
        self.compiled = compiled
        self.writer = writer


@lru_cache
def _build() -> Graph:
    settings = get_settings()

    def predict(cycles: list[dict]) -> tuple[float, str]:
        bundle = load_bundle(settings.model_path)
        return predict_rul(bundle, cycles), bundle["model_name"]

    try:
        client = openai_client(settings)
    except LlmNotConfiguredError:
        client = None

    def search_many(queries: list[str], k: int):
        if client is None:
            return []
        from copilote.rag.embeddings import AzureEmbedder
        from copilote.rag.store import connect, search

        try:
            vectors = AzureEmbedder(settings).embed(queries)
            with connect(settings.database_url) as conn:
                return [h for q, v in zip(queries, vectors, strict=True)
                        for h in search(conn, q, v, k)]  # fmt: skip
        except Exception as exc:  # noqa: BLE001 — sans documentation, le diagnostic continue
            logger.warning("Recherche documentaire indisponible : %s", type(exc).__name__)
            return []

    model = settings.azure_openai_chat_deployment
    graph = build_graph(predict, search_many, client, model, settings.azure_openai_reasoning_effort)
    return Graph(graph, model)


def get_graph() -> Graph:
    return _build()


def _run(graph: Graph, cycles: list[dict], engine_id: str | None, request: Request) -> dict:
    allowed, retry_after = limiter.check(client_ip(request))
    if not allowed:
        raise HTTPException(429, "Trop de diagnostics, réessayez plus tard.",
                            headers={"Retry-After": str(retry_after)})  # fmt: skip
    try:
        record_drift(cycles, client_ip(request))
        state = graph.compiled.invoke({"cycles": cycles, "engine_id": engine_id or "", "trace": []})
    except ModelNotAvailableError as exc:
        raise HTTPException(503, "Modèle de prédiction non disponible") from exc

    report = state["report"]
    level = state.get("risk", {}).get("level", "indéterminé")
    RUNS.labels(level, "llm" if report["generated_by"] == graph.writer else "règles").inc()
    sensors = state.get("sensors", {})
    return {
        "engine_id": engine_id,
        "rul_cycles": round(state["rul"], 1) if "rul" in state else None,
        "model": state.get("model"),
        "risk": state.get("risk"),
        "quality": state["quality"],
        "sensors_out_of_range": [f for f in sensors.get("findings", []) if f["status"] != "normal"],
        "sensor_findings": sensors.get("findings", []),  # les 14 capteurs (tableau de l'interface)
        "sensor_fault_suspected": sensors.get("sensor_fault_suspected", False),
        "report": report,
        "trace": state["trace"],
    }


@router.post("/diagnose")
def diagnose(body: DiagnoseRequest, request: Request, graph: Graph = Depends(get_graph)):  # noqa: B008
    """Diagnostic complet d'un moteur à partir de son historique de cycles.

    Étapes : qualité des données → RUL (LSTM) → dérive des capteurs et niveau de risque
    (calculés par du code) → recherche documentaire → rapport rédigé avec sources.
    """
    cycles = [c.model_dump() for c in body.cycles]
    return _run(graph, cycles, body.engine_id, request)


@router.post("/demo/{unit}")
def demo(unit: int, request: Request, graph: Graph = Depends(get_graph)):  # noqa: B008
    """Démonstration sur un moteur du jeu de test NASA FD001 (1 à 100), avec la vraie RUL."""
    if not 1 <= unit <= 100:
        raise HTTPException(422, "Le moteur de démonstration doit être entre 1 et 100.")
    data_dir = Path(get_settings().demo_data_dir)
    try:
        test = load_split(data_dir, "FD001", "test")
        truth = load_test_truth(data_dir, "FD001")
    except FileNotFoundError as exc:
        raise HTTPException(503, "Données de démonstration non disponibles") from exc
    cycles = test[test["unit"] == unit].drop(columns="unit").to_dict("records")
    result = _run(graph, cycles, f"FD001-test-{unit}", request)
    result["true_rul"] = int(truth.loc[unit])
    return result
