"""Chargement du jeu de données NASA C-MAPSS (dégradation de turboréacteurs).

Chaque ligne = un cycle de fonctionnement d'un moteur : identifiant, numéro de cycle,
3 réglages opérationnels et 21 capteurs. En entraînement, chaque moteur tourne jusqu'à
la panne ; en test, la série s'arrête avant la panne et RUL_FDxxx.txt donne la vraie
durée de vie restante (RUL) au dernier cycle observé.
"""

from pathlib import Path

import pandas as pd

OPERATING_SETTINGS = ["op1", "op2", "op3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *OPERATING_SETTINGS, *SENSORS]

# Plafond de RUL : en début de vie, la dégradation n'est pas observable. Plafonner la cible
# (approche « piecewise linear » classique sur C-MAPSS) stabilise l'apprentissage.
RUL_CAP = 125


def load_split(data_dir: str | Path, subset: str = "FD001", split: str = "train") -> pd.DataFrame:
    path = Path(data_dir) / f"{split}_{subset}.txt"
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS, engine="python")
    return df.sort_values(["unit", "cycle"]).reset_index(drop=True)


def add_train_rul(df: pd.DataFrame, cap: int | None = RUL_CAP) -> pd.DataFrame:
    """Ajoute la cible RUL = (dernier cycle du moteur) - (cycle courant), plafonnée."""
    out = df.copy()
    last_cycle = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = last_cycle - out["cycle"]
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


def load_test_truth(data_dir: str | Path, subset: str = "FD001") -> pd.Series:
    """RUL réelle au dernier cycle observé de chaque moteur de test (index = unit)."""
    path = Path(data_dir) / f"RUL_{subset}.txt"
    values = pd.read_csv(path, header=None, names=["rul"])["rul"]
    values.index = range(1, len(values) + 1)
    values.index.name = "unit"
    return values
