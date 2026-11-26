"""Construction des features de séries temporelles, par moteur."""

import pandas as pd

# Capteurs informatifs sur FD001 : les autres sont constants (aucune information).
USED_SENSORS = [
    "s2", "s3", "s4", "s7", "s8", "s9", "s11",
    "s12", "s13", "s14", "s15", "s17", "s20", "s21",
]  # fmt: skip
DEFAULT_WINDOW = 10


def feature_columns(window: int = DEFAULT_WINDOW) -> list[str]:
    cols = ["cycle"]
    for s in USED_SENSORS:
        cols += [s, f"{s}_mean{window}", f"{s}_std{window}", f"{s}_slope{window}"]
    return cols


def build_features(df: pd.DataFrame, window: int = DEFAULT_WINDOW) -> pd.DataFrame:
    """Ajoute, pour chaque capteur et chaque moteur : moyenne, écart-type et pente glissants.

    Les fenêtres sont calculées moteur par moteur (pas de fuite entre moteurs) et ne
    regardent que le passé : utilisable tel quel en production, cycle après cycle.
    """
    out = df.sort_values(["unit", "cycle"]).copy()
    grouped = out.groupby("unit", group_keys=False)
    for s in USED_SENSORS:
        rolling = grouped[s].rolling(window, min_periods=1)
        out[f"{s}_mean{window}"] = rolling.mean().reset_index(level=0, drop=True)
        out[f"{s}_std{window}"] = rolling.std().reset_index(level=0, drop=True).fillna(0.0)
        # Pente moyenne sur la fenêtre : (valeur actuelle - valeur il y a `window` cycles) / window
        first = grouped[s].shift(window - 1)
        first = first.fillna(grouped[s].transform("first"))
        out[f"{s}_slope{window}"] = (out[s] - first) / window
    return out


def last_cycle_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Dernière ligne de chaque moteur (point de prédiction en test et en production)."""
    return df.sort_values(["unit", "cycle"]).groupby("unit").tail(1).set_index("unit")
