"""Données de démonstration pour l'interface : moteurs du jeu de test NASA FD001."""

from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi import Path as PathParam

from copilote.agent.tools import HEALTHY, LABELS, SIGNATURE
from copilote.config import get_settings
from copilote.ml.data import load_split, load_test_truth
from copilote.ml.features import USED_SENSORS

router = APIRouter(prefix="/demo", tags=["démo"])


@lru_cache
def _test_data(data_dir: str):
    path = Path(data_dir)
    return load_split(path, "FD001", "test"), load_test_truth(path, "FD001")


def _data():
    try:
        return _test_data(get_settings().demo_data_dir)
    except FileNotFoundError as exc:
        raise HTTPException(503, "Données de démonstration non disponibles") from exc


@router.get("/engines")
def engines() -> list[dict]:
    """Les 100 moteurs de test : nombre de cycles observés et vraie RUL (pour comparaison)."""
    test, truth = _data()
    counts = test.groupby("unit")["cycle"].count()
    return [
        {"unit": int(u), "n_cycles": int(counts[u]), "true_rul": int(truth.loc[u])}
        for u in counts.index
    ]


@router.get("/engines/{unit}/sensors")
def sensors(unit: int = PathParam(ge=1, le=100)) -> dict:
    """Historique des 14 capteurs de diagnostic d'un moteur, avec la référence « sain »."""
    test, _ = _data()
    df = test[test["unit"] == unit].sort_values("cycle")
    return {
        "unit": unit,
        "cycles": df["cycle"].astype(int).tolist(),
        "sensors": [
            {
                "sensor": s,
                "label": LABELS[s],
                "healthy_mean": HEALTHY[s][0],
                "healthy_std": HEALTHY[s][1],
                "direction": SIGNATURE[s],
                "values": [round(float(v), 4) for v in df[s]],
            }
            for s in USED_SENSORS
        ],
    }
