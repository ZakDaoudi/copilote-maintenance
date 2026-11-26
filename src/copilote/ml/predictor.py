"""Chargement du modèle exporté et prédiction de la RUL d'un moteur."""

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from copilote.ml.features import USED_SENSORS, build_features


class ModelNotAvailableError(RuntimeError):
    pass


@lru_cache
def load_bundle(path: str) -> dict:
    if not Path(path).is_file():
        raise ModelNotAvailableError(f"Modèle introuvable : {path}")
    return joblib.load(path)  # fichier produit par notre propre pipeline d'entraînement


def predict_rul(bundle: dict, cycles: list[dict]) -> float:
    """Prédit la RUL au dernier cycle fourni, à partir de l'historique récent du moteur."""
    df = pd.DataFrame(cycles)
    missing = {"cycle", *USED_SENSORS} - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    df["unit"] = 0
    feats = build_features(df, bundle["window"]).sort_values("cycle").tail(1)
    return max(0.0, float(bundle["model"].predict(feats[bundle["features"]])[0]))
