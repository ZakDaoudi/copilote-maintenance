import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from copilote.api.main import app
from copilote.ml.data import OPERATING_SETTINGS
from copilote.ml.features import USED_SENSORS
from copilote.monitoring.drift import DriftMonitor, build_reference, deciles, psi


def fleet(n_units=20, n_cycles=60, offset=None, settings=None, seed=0) -> pd.DataFrame:
    """Flotte synthétique : capteurs bruités qui « s'usent » (dérive linéaire avec les cycles)."""
    rng = np.random.default_rng(seed)
    offset = offset or {}
    rows = []
    for unit in range(1, n_units + 1):
        for c in range(1, n_cycles + 1):
            row = {"unit": unit, "cycle": c}
            row.update({s: settings or 0.0 for s in OPERATING_SETTINGS})
            row["op3"] = 100.0 if settings is None else settings
            for i, s in enumerate(USED_SENSORS):
                row[s] = 100 + i + 0.05 * c + rng.normal(0, 1) + offset.get(s, 0.0)
            rows.append(row)
    return pd.DataFrame(rows)


# Comme dans C-MAPSS : les moteurs d'entraînement tournent jusqu'à la panne (150 cycles).
REF = build_reference(fleet(n_cycles=150))


def monitor_for(df: pd.DataFrame) -> dict:
    m = DriftMonitor(REF, min_samples=100)
    m.observe(df.to_dict("records"))
    return m.report()


def test_psi_is_zero_on_identical_distribution():
    values = np.random.default_rng(1).normal(0, 1, 5000)
    ref = build_reference(pd.DataFrame({"cycle": 1, **{s: values for s in USED_SENSORS},
                                        **{s: values for s in OPERATING_SETTINGS}}))  # fmt: skip
    assert psi(ref["sensors"]["s2"], values) < 0.01


def test_wear_is_not_mistaken_for_drift():
    # Moteurs en service arrêtés avant la panne (80 cycles) : distribution globale différente
    # de l'entraînement, mais même domaine. Un PSI naïf sur tous les cycles alerterait.
    observed = fleet(n_cycles=80, seed=2)
    naive_ref = deciles(fleet(n_cycles=150)["s2"].to_numpy())
    assert psi(naive_ref, observed["s2"].to_numpy()) > 0.1  # fausse alerte de l'approche naïve
    assert monitor_for(observed)["overall"] == "stable"


def test_calibration_offset_is_detected_on_the_right_sensor():
    report = monitor_for(fleet(offset={"s4": 2.0}, seed=3))
    assert report["sensors_healthy_phase"]["s4"]["status"] == "dérive forte"
    assert report["sensors_healthy_phase"]["s2"]["status"] == "stable"


def test_other_operating_conditions_are_out_of_domain():
    report = monitor_for(fleet(settings=35.0, seed=4))
    assert report["overall"] == "hors domaine"
    assert report["out_of_range_ratio"] > 0.5


def test_drift_endpoint():
    body = TestClient(app).get("/monitoring/drift").json()
    assert body["overall"] in {"données insuffisantes", "stable", "dérive modérée",
                               "dérive forte", "hors domaine"}  # fmt: skip
    assert set(body["sensors_healthy_phase"]) == set(USED_SENSORS)


def test_one_client_cannot_fill_the_window(monkeypatch):
    from copilote.monitoring import drift

    monkeypatch.setattr(drift, "_monitor", DriftMonitor(REF, min_samples=100))
    monkeypatch.setattr(drift, "_quota", {})
    rows = fleet(n_units=30, n_cycles=50).to_dict("records")  # 1 500 cycles
    assert drift.record(rows, "attaquant") == drift.CLIENT_QUOTA
    assert drift.record(rows[:10], "attaquant") == 0  # quota horaire épuisé
    assert drift.record(rows[:10], "autre client") == 10
    assert drift.get_monitor().report()["samples"] == drift.CLIENT_QUOTA + 10


def test_metrics_are_computed_at_scrape_time(monkeypatch):
    from prometheus_client import REGISTRY, generate_latest

    from copilote.monitoring import drift

    monitor = DriftMonitor(REF, min_samples=100)
    monitor.observe(fleet().to_dict("records"))
    monkeypatch.setattr(drift, "_monitor", monitor)
    text = generate_latest(REGISTRY).decode()
    assert 'input_drift_psi{group="settings",variable="op1"}' in text
    assert "input_drift_samples 1200.0" in text
