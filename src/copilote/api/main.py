from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_fastapi_instrumentator import Instrumentator

from copilote import __version__
from copilote.api.agent import router as agent_router
from copilote.api.assistant import router as assistant_router
from copilote.api.demo import router as demo_router
from copilote.api.ratelimit import RateLimiter, client_ip
from copilote.api.schemas import RulRequest
from copilote.config import get_settings
from copilote.ml.predictor import ModelNotAvailableError, load_bundle, predict_rul
from copilote.monitoring.drift import get_monitor
from copilote.monitoring.drift import record as record_drift

# Prédiction sans LLM (peu coûteuse) mais limitée : protège le service et la fenêtre de
# surveillance de la dérive contre l'empoisonnement par un client unique.
predict_limiter = RateLimiter(per_ip=30, window_s=60, daily=5000)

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
app.include_router(agent_router)
app.include_router(demo_router)


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    """Interface de démonstration (HTML/JS sans dépendance externe, servie par l'API)."""
    return FileResponse(STATIC_DIR / "app" / "index.html")


@app.get("/monitoring/drift", tags=["exploitation"])
def drift() -> dict:
    """Dérive des données reçues par rapport à l'entraînement (domaine de validité du modèle).

    Capteurs comparés en phase saine (l'usure normale n'est pas une dérive), conditions
    d'exploitation et bornes physiques. Statuts : stable, dérive modérée, dérive forte,
    hors domaine.
    """
    return get_monitor().report()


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
def predict(body: RulRequest, request: Request) -> dict:
    """Durée de vie restante (en cycles) au dernier cycle fourni, à partir de l'historique."""
    client = client_ip(request)
    allowed, retry_after = predict_limiter.check(client)
    if not allowed:
        raise HTTPException(429, "Trop de requêtes, réessayez plus tard.",
                            headers={"Retry-After": str(retry_after)})  # fmt: skip
    b = _bundle()
    try:
        cycles = [c.model_dump() for c in body.cycles]
        rul = predict_rul(b, cycles)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    record_drift(cycles, client)
    return {
        "rul_cycles": round(rul, 1),
        "cycles_used": len(body.cycles),
        "model": b["model_name"],
    }
