"""Préparation des séquences pour les modèles récurrents (LSTM).

Module sans dépendance à PyTorch : il est utilisé à l'entraînement ET dans l'API, ce qui
garantit que la normalisation et le découpage en fenêtres sont strictement identiques.
"""

import numpy as np
import pandas as pd

from copilote.ml.features import USED_SENSORS

DEFAULT_SEQ_LEN = 30


def fit_scaler(df: pd.DataFrame) -> dict:
    """Min-max par capteur, appris sur le jeu d'entraînement uniquement."""
    return {
        "min": df[USED_SENSORS].min().to_list(),
        "max": df[USED_SENSORS].max().to_list(),
        "sensors": list(USED_SENSORS),
    }


def scale(df: pd.DataFrame, scaler: dict) -> np.ndarray:
    lo = np.asarray(scaler["min"], dtype=np.float32)
    span = np.asarray(scaler["max"], dtype=np.float32) - lo
    span[span == 0] = 1.0
    return ((df[scaler["sensors"]].to_numpy(dtype=np.float32) - lo) / span).astype(np.float32)


def _pad_left(x: np.ndarray, length: int) -> np.ndarray:
    """Complète un historique trop court en répétant le premier cycle (moteur « neuf »)."""
    if len(x) >= length:
        return x[len(x) - length :]
    return np.concatenate([np.repeat(x[:1], length - len(x), axis=0), x], axis=0)


def make_windows(
    df: pd.DataFrame, scaler: dict, seq_len: int = DEFAULT_SEQ_LEN
) -> tuple[np.ndarray, np.ndarray]:
    """Une fenêtre se terminant à chaque cycle de chaque moteur (cible = RUL à ce cycle).

    Les fenêtres des premiers cycles sont complétées à gauche, comme en production
    lorsqu'un moteur n'a encore que quelques cycles d'historique.
    """
    xs, ys = [], []
    for _, unit in df.sort_values(["unit", "cycle"]).groupby("unit"):
        x = scale(unit, scaler)
        full = _pad_left(x, len(x) + seq_len - 1)
        windows = np.lib.stride_tricks.sliding_window_view(full, seq_len, axis=0)
        xs.append(windows.transpose(0, 2, 1))  # (n, seq_len, capteurs)
        ys.append(unit["rul"].to_numpy(dtype=np.float32))
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys)


def last_windows(df: pd.DataFrame, scaler: dict, seq_len: int = DEFAULT_SEQ_LEN) -> np.ndarray:
    """Fenêtre finale de chaque moteur (par identifiant croissant) : point de prédiction."""
    out = [
        _pad_left(scale(unit, scaler), seq_len)
        for _, unit in df.sort_values(["unit", "cycle"]).groupby("unit")
    ]
    return np.stack(out).astype(np.float32)
