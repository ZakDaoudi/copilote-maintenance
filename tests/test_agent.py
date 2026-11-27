import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from copilote.agent.graph import build_graph
from copilote.agent.tools import HEALTHY, SIGNATURE, assess_risk, assess_sensors, check_quality
from copilote.api import agent as agent_api
from copilote.api.main import app
from copilote.api.ratelimit import RateLimiter
from copilote.rag.assistant import FICTIONAL_NOTICE
from copilote.rag.store import SearchHit


def engine(n: int = 40, shift: dict[str, float] | None = None, seed: int = 0) -> list[dict]:
    """Moteur synthétique autour des valeurs saines ; shift = décalage en écarts-types."""
    rng = np.random.default_rng(seed)
    shift = shift or {}
    rows = []
    for c in range(1, n + 1):
        row = {"cycle": c}
        for s, (mu, sd) in HEALTHY.items():
            row[s] = mu + sd * (shift.get(s, 0.0) + rng.normal(0, 0.3))
        rows.append(row)
    return rows


# --- Niveau de risque : la règle de prudence est appliquée par le code ---------------------


@pytest.mark.parametrize(
    ("rul", "level"),
    [(150, "vert"), (126, "vert"), (110, "jaune"), (80, "jaune"), (60, "orange"),
     (40, "orange"), (30, "rouge"), (10, "rouge")],
)  # fmt: skip
def test_risk_levels_with_prudence_margin(rul, level):
    assert assess_risk(rul).level == level


def test_sensor_fault_adds_measurement_check():
    actions = assess_risk(80, sensor_fault_suspected=True).actions
    assert "PRO-07" in actions[0]


# --- Capteurs ---------------------------------------------------------------------------


def test_healthy_engine_has_no_drift():
    a = assess_sensors(pd.DataFrame(engine()))
    assert a.drifting == [] and not a.sensor_fault_suspected


def test_degraded_engine_follows_signature():
    degraded = {s: 4.0 * d for s, d in SIGNATURE.items()}
    a = assess_sensors(pd.DataFrame(engine(shift=degraded)))
    assert len(a.drifting) == len(SIGNATURE)
    assert not a.sensor_fault_suspected


def test_isolated_sensor_is_suspected_fault():
    a = assess_sensors(pd.DataFrame(engine(shift={"s4": 6.0})))
    assert a.sensor_fault_suspected
    assert any("s4" in r for r in a.fault_reasons)


# --- Qualité des données ------------------------------------------------------------------


def test_quality_blocks_missing_sensors_and_warns_short_history():
    bad = pd.DataFrame([{"cycle": 1, "s2": 642.0}])
    assert not check_quality(bad).ok
    short = check_quality(pd.DataFrame(engine(n=12)))
    assert short.ok and any("Historique court" in w for w in short.warnings)


# --- Graphe complet -----------------------------------------------------------------------

HITS = [
    SearchHit("manuel_fictif/03.md", "Procédures", "Grille de décision", "RUL < 20 : rouge.",
              True, 0.03),
    SearchHit("manuel_fictif/01.md", "Capteurs", "T50", "T50 monte.", True, 0.02),
]  # fmt: skip


class FakeClient:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs["messages"])
        message = SimpleNamespace(content=json.dumps(self.payload))
        usage = SimpleNamespace(prompt_tokens=500, completion_tokens=100)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


REPORT = {
    "summary": "Moteur en niveau rouge.",
    "explanation": "La RUL est faible [1].",
    "actions": [{"action": "Immobiliser le moteur", "citations": [1, 9]}],
}


def run(rul=30.0, client=None, cycles=None, search=None):
    calls = {"predict": 0}

    def predict(c):
        calls["predict"] += 1
        return rul, "lstm"

    graph = build_graph(predict, search or (lambda qs, k: HITS), client, "gpt-test")
    state = graph.invoke({"cycles": cycles or engine(), "engine_id": "E1", "trace": []})
    return state, calls


def test_graph_full_run_with_llm():
    client = FakeClient(REPORT)
    state, _ = run(client=client)
    assert state["risk"]["level"] == "rouge"  # calculé par le code (30 -> rouge)
    report = state["report"]
    assert report["generated_by"] == "gpt-test"
    assert report["actions"][0]["sources"] == [1]  # citation 9 inexistante écartée
    assert report["explanation"].endswith(FICTIONAL_NOTICE)
    assert [t["step"] for t in state["trace"]] == [
        "qualité des données", "prédiction RUL", "capteurs et niveau de risque",
        "recherche documentaire", "rapport",
    ]  # fmt: skip
    facts = client.calls[0][1]["content"]
    assert "Niveau de risque : ROUGE" in facts


def test_graph_without_llm_uses_rules():
    state, _ = run(rul=110.0, client=None)
    assert state["risk"]["level"] == "jaune"
    assert state["report"]["generated_by"].startswith("règles")
    assert "PRO-02" in state["report"]["actions"][0]["action"]


def test_graph_stops_on_unusable_data():
    state, calls = run(cycles=[{"cycle": 1, "s2": 642.0}], client=FakeClient(REPORT))
    assert calls["predict"] == 0
    assert "rul" not in state
    assert state["report"]["summary"].startswith("Diagnostic impossible")


def test_graph_survives_llm_error():
    class Broken:
        chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **k: 1 / 0))

    state, _ = run(client=Broken())
    assert "indisponible" in state["report"]["generated_by"]


def test_diagnose_endpoint(monkeypatch):
    graph = agent_api.Graph(
        build_graph(lambda c: (45.0, "lstm"), lambda qs, k: HITS, FakeClient(REPORT), "gpt-test"),
        "gpt-test",
    )
    app.dependency_overrides[agent_api.get_graph] = lambda: graph
    monkeypatch.setattr(agent_api, "limiter", RateLimiter(per_ip=5, window_s=60, daily=10))
    try:
        response = TestClient(app).post(
            "/agent/diagnose", json={"engine_id": "E1", "cycles": engine()}
        )
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    body = response.json()
    assert body["rul_cycles"] == 45.0
    assert body["risk"]["level"] == "orange"
    assert body["report"]["generated_by"] == "gpt-test"
    assert len(body["trace"]) == 5


def test_references_in_text_are_listed_and_invalid_ones_removed():
    report = {
        "summary": "Synthèse [9].",
        "explanation": "T50 monte [2].",
        "actions": [{"action": "Immobiliser", "citations": [1]}],
    }
    state, _ = run(client=FakeClient(report))
    out = state["report"]
    assert [s["ref"] for s in out["sources"]] == [1, 2]  # [2] cité seulement dans le texte
    assert "[9]" not in out["summary"]  # référence inexistante retirée
