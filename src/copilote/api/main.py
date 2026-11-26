from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel, ConfigDict, Field

from copilote import __version__
from copilote.api.assistant import router as assistant_router
from copilote.config import get_settings
from copilote.ml.predictor import ModelNotAvailableError, load_bundle, predict_rul

app = FastAPI(
    title="Copilote de maintenance",
    version=__version__,
    description="API de maintenance prédictive : santé des équipements, prédictions, assistant IA.",
    docs_url=None,
    redoc_url=None,
)

# Swagger UI servi par l'application elle-même (pas de CDN externe) : compatible avec une
# Content-Security-Policy stricte côté serveur (script-src 'self').
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/docs", include_in_schema=False)
def docs() -> HTMLResponse:
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} — documentation",
        swagger_js_url="/static/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui.css",
        swagger_favicon_url="/static/favicon-32x32.png",
    )


# Expose /metrics pour Prometheus (latence, nombre de requêtes, codes HTTP).
Instrumentator().instrument(app).expose(app, include_in_schema=False)
app.include_router(assistant_router)


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """En attendant l'interface (phase 5), la racine mène à la documentation de l'API."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["exploitation"])
def health() -> dict:
    """Liveness : le processus répond."""
    return {"status": "ok"}


@app.get("/ready", tags=["exploitation"])
def ready() -> JSONResponse:
    """Readiness : les dépendances (PostgreSQL) sont joignables."""
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
    except psycopg.Error:
        return JSONResponse(status_code=503, content={"status": "unavailable", "database": "down"})
    return JSONResponse(content={"status": "ready", "database": "up"})


@app.get("/version", tags=["exploitation"])
def version() -> dict:
    settings = get_settings()
    return {"version": __version__, "git_sha": settings.git_sha, "env": settings.app_env}


class Cycle(BaseModel):
    """Un cycle de fonctionnement : numéro de cycle et mesures des capteurs (s2, s3, ...)."""

    model_config = ConfigDict(extra="allow")
    cycle: int = Field(ge=1)


class RulRequest(BaseModel):
    cycles: list[Cycle] = Field(min_length=1, max_length=500)


def _bundle() -> dict:
    try:
        return load_bundle(get_settings().model_path)
    except ModelNotAvailableError as exc:
        raise HTTPException(status_code=503, detail="Modèle non disponible") from exc


@app.get("/model", tags=["prédiction"])
def model_info() -> dict:
    """Modèle en service : algorithme, date d'entraînement, performances sur le jeu de test."""
    b = _bundle()
    keys = ("model_name", "kind", "subset", "window", "metrics", "trained_at", "mlflow_run_id")
    return {k: b.get(k, "tabular" if k == "kind" else None) for k in keys}


@app.post("/predict/rul", tags=["prédiction"])
def predict(request: RulRequest) -> dict:
    """Durée de vie restante (en cycles) au dernier cycle fourni, à partir de l'historique."""
    b = _bundle()
    try:
        rul = predict_rul(b, [c.model_dump() for c in request.cycles])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "rul_cycles": round(rul, 1),
        "cycles_used": len(request.cycles),
        "model": b["model_name"],
    }
