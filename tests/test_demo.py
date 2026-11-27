import numpy as np
import pytest
from fastapi.testclient import TestClient

from copilote.api import demo
from copilote.api.main import app
from copilote.config import get_settings
from copilote.ml.data import COLUMNS


@pytest.fixture
def demo_data(tmp_path, monkeypatch):
    """Mini jeu de test au format NASA : 2 moteurs (5 et 8 cycles)."""
    rng = np.random.default_rng(0)
    rows = []
    for unit, n in ((1, 5), (2, 8)):
        for cycle in range(1, n + 1):
            rows.append([unit, cycle, *rng.normal(0, 1, len(COLUMNS) - 2)])
    (tmp_path / "test_FD001.txt").write_text(
        "\n".join(
            " ".join(f"{v:.4f}" if i > 1 else str(int(v)) for i, v in enumerate(r)) for r in rows
        )  # fmt: skip
    )
    (tmp_path / "RUL_FD001.txt").write_text("112\n98\n")
    monkeypatch.setenv("DEMO_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    demo._test_data.cache_clear()
    yield
    get_settings.cache_clear()
    demo._test_data.cache_clear()


def test_engines_list(demo_data):
    body = TestClient(app).get("/demo/engines").json()
    assert body == [
        {"unit": 1, "n_cycles": 5, "true_rul": 112},
        {"unit": 2, "n_cycles": 8, "true_rul": 98},
    ]


def test_engine_sensors(demo_data):
    body = TestClient(app).get("/demo/engines/2/sensors").json()
    assert body["cycles"] == list(range(1, 9))
    assert len(body["sensors"]) == 14
    s4 = next(s for s in body["sensors"] if s["sensor"] == "s4")
    assert s4["label"].startswith("T50") and len(s4["values"]) == 8
    assert s4["direction"] == 1 and s4["healthy_std"] > 0


def test_engine_out_of_range(demo_data):
    assert TestClient(app).get("/demo/engines/101/sensors").status_code == 422
