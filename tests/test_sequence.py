import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_ml import synthetic_engines

from copilote.api.main import app
from copilote.config import get_settings
from copilote.ml.data import add_train_rul
from copilote.ml.predictor import load_bundle
from copilote.ml.sequence import fit_scaler, last_windows, make_windows, scale
from copilote.ml.train import split_units


def test_windows_one_per_cycle_with_left_padding():
    df = add_train_rul(synthetic_engines(n_units=2, n_cycles=12))
    sc = fit_scaler(df)
    x, y = make_windows(df, sc, seq_len=5)
    assert x.shape == (24, 5, len(sc["sensors"]))
    assert len(y) == 24
    unit1 = scale(df[df["unit"] == 1], sc)
    # Premier cycle : l'historique est complété en répétant ce cycle.
    assert np.allclose(x[0], np.repeat(unit1[:1], 5, axis=0))
    # Dernier cycle du moteur 1 : les 5 derniers cycles réels, dans l'ordre.
    assert np.allclose(x[11], unit1[-5:])
    assert y[11] == 0


def test_last_windows_pads_short_history():
    df = synthetic_engines(n_units=1, n_cycles=3)
    sc = fit_scaler(df)
    w = last_windows(df, sc, seq_len=10)
    assert w.shape == (1, 10, len(sc["sensors"]))
    assert np.allclose(w[0, :8], w[0, 0])


def test_split_is_by_unit():
    df = add_train_rul(synthetic_engines(n_units=10, n_cycles=5))
    fit, val = split_units(df, fraction=0.2)
    assert set(fit["unit"]).isdisjoint(val["unit"])
    assert val["unit"].nunique() == 2


def test_lstm_onnx_served_by_api(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from copilote.ml.lstm import LstmConfig, export_onnx, predict, train_lstm

    df = add_train_rul(synthetic_engines(n_units=4, n_cycles=40))
    sc = fit_scaler(df)
    cfg = LstmConfig(seq_len=8, hidden=8, layers=1, dropout=0.0, max_epochs=2)
    x, y = make_windows(df, sc, cfg.seq_len)
    model, _ = train_lstm(x, y, x, y, cfg)

    path = tmp_path / "lstm.joblib"
    bundle = {
        "kind": "sequence",
        "onnx_model": export_onnx(model, cfg.seq_len, x.shape[2]),
        "scaler": sc,
        "seq_len": cfg.seq_len,
        "window": cfg.seq_len,
        "model_name": "lstm",
        "subset": "SYN",
        "metrics": {},
        "trained_at": "now",
        "mlflow_run_id": "x",
    }
    joblib.dump(bundle, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    get_settings.cache_clear()
    load_bundle.cache_clear()
    try:
        engine = synthetic_engines(n_units=1, n_cycles=20)
        cycles = engine.drop(columns="unit").to_dict("records")
        client = TestClient(app)
        response = client.post("/predict/rul", json={"cycles": cycles})
        assert response.status_code == 200
        expected = float(predict(model, last_windows(engine, sc, cfg.seq_len))[0])
        assert response.json()["rul_cycles"] == pytest.approx(expected, abs=0.1)
        assert client.get("/model").json()["kind"] == "sequence"
    finally:
        get_settings.cache_clear()
        load_bundle.cache_clear()
