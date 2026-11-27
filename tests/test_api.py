from fastapi.testclient import TestClient

from copilote import __version__
from copilote.api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_serves_self_contained_app():
    response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert '<script src="/static/app/app.js"' in html
    assert "https://cdn" not in html  # aucune dépendance externe (CSP du serveur)
    for asset in ("/static/app/app.js", "/static/app/app.css"):
        assert client.get(asset).status_code == 200


def test_app_never_injects_html():
    """Le texte des réponses (dont celui du LLM) doit être inséré en texte, jamais en HTML."""
    js = client.get("/static/app/app.js").text
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js


def test_docs_use_self_hosted_assets():
    html = client.get("/docs").text
    assert "/static/swagger-ui-bundle.js" in html
    assert "cdn.jsdelivr.net" not in html
    assert client.get("/static/swagger-ui-bundle.js").status_code == 200


def test_version():
    body = client.get("/version").json()
    assert body["version"] == __version__


def test_ready_without_database_returns_503(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://x:x@127.0.0.1:1/none")
    from copilote.config import get_settings

    get_settings.cache_clear()
    try:
        assert client.get("/ready").status_code == 503
    finally:
        get_settings.cache_clear()


def test_metrics_exposed():
    client.get("/health")
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text
