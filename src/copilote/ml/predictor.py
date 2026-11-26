"""Chargement du modèle exporté et prédiction de la RUL d'un moteur.

Deux familles de modèles sont servies de façon transparente :
- « tabular » : modèle scikit-learn / XGBoost sur features glissantes ;
- « sequence » : LSTM exporté en ONNX, exécuté par onnxruntime (pas de PyTorch en prod).
"""

from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from copilote.ml.features import USED_SENSORS, build_features
from copilote.ml.sequence import last_windows


class ModelNotAvailableError(RuntimeError):
    pass


@lru_cache
def load_bundle(path: str) -> dict:
    if not Path(path).is_file():
        raise ModelNotAvailableError(f"Modèle introuvable : {path}")
    bundle = joblib.load(path)  # fichier produit par notre propre pipeline d'entraînement
    if bundle.get("kind") == "sequence":
        import onnxruntime as ort

        bundle["session"] = ort.InferenceSession(
            bundle["onnx_model"], providers=["CPUExecutionProvider"]
        )
    return bundle


def predict_rul(bundle: dict, cycles: list[dict]) -> float:
    """Prédit la RUL au dernier cycle fourni, à partir de l'historique récent du moteur."""
    df = pd.DataFrame(cycles)
    missing = {"cycle", *USED_SENSORS} - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    df["unit"] = 0
    if bundle.get("kind") == "sequence":
        window = last_windows(df, bundle["scaler"], bundle["seq_len"])
        value = bundle["session"].run(None, {"window": window})[0][0]
    else:
        feats = build_features(df, bundle["window"]).sort_values("cycle").tail(1)
        value = bundle["model"].predict(feats[bundle["features"]])[0]
    return max(0.0, float(value))
