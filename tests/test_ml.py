import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from copilote.api.main import app
from copilote.config import get_settings
from copilote.ml.data import add_train_rul
from copilote.ml.features import USED_SENSORS, build_features, feature_columns, last_cycle_rows
from copilote.ml.metrics import nasa_score, rmse
from copilote.ml.predictor import load_bundle


def synthetic_engines(n_units: int = 3, n_cycles: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for unit in range(1, n_units + 1):
        for cycle in range(1, n_cycles + 1):
            row = {"unit": unit, "cycle": cycle}
            row.update({s: 100 + cycle * 0.5 + rng.normal(0, 0.1) for s in USED_SENSORS})
            rows.append(row)
    return pd.DataFrame(rows)


def test_rul_target_is_capped_and_reaches_zero():
    df = add_train_rul(synthetic_engines(n_cycles=200), cap=125)
    assert df["rul"].max() == 125
    assert (df.groupby("unit")["rul"].min() == 0).all()


def test_features_are_computed_per_unit_without_leakage():
    df = synthetic_engines()
    feats = build_features(df, window=5)
    assert set(feature_columns(5)) <= set(feats.columns)
    assert not feats[feature_columns(5)].isna().any().any()
    # Le premier cycle de chaque moteur ne voit que lui-même.
    first = feats[feats["cycle"] == 1]
    assert (first["s2_std5"] == 0).all()
    assert len(last_cycle_rows(feats)) == 3


def test_metrics():
    assert rmse([10, 20], [10, 20]) == 0
    assert nasa_score([50], [60]) > nasa_score([50], [40])  # trop tard est plus pénalisé


@pytest.fixture
def model_file(tmp_path, monkeypatch):
    df = build_features(add_train_rul(synthetic_engines()), 5)
    cols = feature_columns(5)
    model = LinearRegression().fit(df[cols], df["rul"])
    path = tmp_path / "model.joblib"
    joblib.dump(
        {
            "model": model,
            "model_name": "test",
            "features": cols,
            "window": 5,
            "subset": "SYN",
            "metrics": {},
            "trained_at": "now",
            "mlflow_run_id": "x",
        },
        path,
    )
    monkeypatch.setenv("MODEL_PATH", str(path))
    get_settings.cache_clear()
    load_bundle.cache_clear()
    yield path
    get_settings.cache_clear()
    load_bundle.cache_clear()


def test_model_info(model_file):
    body = TestClient(app).get("/model").json()
    assert body["model_name"] == "test"


def test_predict_endpoint(model_file):
    cycles = synthetic_engines(n_units=1, n_cycles=12).drop(columns="unit").to_dict("records")
    response = TestClient(app).post("/predict/rul", json={"cycles": cycles})
    assert response.status_code == 200
    assert response.json()["rul_cycles"] >= 0


def test_predict_rejects_missing_sensors(model_file):
    response = TestClient(app).post("/predict/rul", json={"cycles": [{"cycle": 1, "s2": 1.0}]})
    assert response.status_code == 422


def test_predict_without_model_returns_503(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "absent.joblib"))
    get_settings.cache_clear()
    load_bundle.cache_clear()
    try:
        response = TestClient(app).post("/predict/rul", json={"cycles": [{"cycle": 1}]})
        assert response.status_code == 503
    finally:
        get_settings.cache_clear()
