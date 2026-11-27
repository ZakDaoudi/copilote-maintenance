"""Surveillance de la dérive des données d'entrée (domaine de validité du modèle).

Piège évité : les capteurs dérivent *normalement* avec l'usure du moteur (c'est le signal que
le modèle exploite). Un PSI naïf sur tous les cycles confondrait usure et changement de
domaine, et alerterait en permanence. Trois contrôles distincts sont donc faits :

1. capteurs en **phase saine** (cycles 1 à 30 de chaque moteur) comparés à la même phase des
   données d'entraînement : l'usure n'y est pas visible, un décalage d'étalonnage ou un autre
   type de moteur l'est ;
2. **conditions d'exploitation** (réglages op1 à op3 : altitude, Mach, poussée) sur tous les
   cycles : c'est le domaine de validité du modèle (FD001 = une seule condition de vol) ;
3. **bornes physiques** : part des cycles dont une valeur sort de la plage vue à l'entraînement.

Indicateur : PSI (Population Stability Index) sur les déciles de la référence,
    PSI = Σ (p_récent − p_réf) × ln(p_récent / p_réf)
< 0,1 stable ; 0,1 – 0,25 dérive modérée ; > 0,25 dérive forte.

Générer la référence (après l'entraînement) :
    python -m copilote.monitoring.drift data/raw/cmapss
"""

import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from prometheus_client.core import REGISTRY, GaugeMetricFamily

from copilote.ml.data import OPERATING_SETTINGS
from copilote.ml.features import USED_SENSORS

REFERENCE_PATH = Path(__file__).with_name("reference_fd001.json")
HEALTHY_CYCLES = 30  # cycles initiaux considérés comme « phase saine »
WINDOW = 5000
MIN_SAMPLES = 200
MODERATE, SEVERE = 0.1, 0.25
OUT_OF_RANGE_ALERT = 0.01  # plus de 1 % de cycles hors bornes => hors domaine
EPS = 1e-4
RANGE_VARS = [*OPERATING_SETTINGS, *USED_SENSORS]

CLIENT_QUOTA = 1000  # cycles retenus par client et par heure (anti-empoisonnement)
QUOTA_WINDOW_S = 3600


def deciles(values: np.ndarray, bins: int = 10) -> dict:
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
    counts = np.histogram(values, bins=[-np.inf, *edges, np.inf])[0]
    return {"edges": edges.round(6).tolist(), "proportions": (counts / len(values)).tolist()}


def build_reference(train) -> dict:
    healthy = train[train["cycle"] <= HEALTHY_CYCLES]
    return {
        "healthy_cycles": HEALTHY_CYCLES,
        "sensors": {s: deciles(healthy[s].to_numpy()) for s in USED_SENSORS},
        "settings": {s: deciles(train[s].to_numpy()) for s in OPERATING_SETTINGS},
        "ranges": {v: [float(train[v].min()), float(train[v].max())] for v in RANGE_VARS},
    }


def psi(reference: dict, values: np.ndarray) -> float:
    expected = np.asarray(reference["proportions"]) + EPS
    counts = np.histogram(values, bins=[-np.inf, *reference["edges"], np.inf])[0]
    actual = counts / max(len(values), 1) + EPS
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def status(value: float | None) -> str:
    if value is None:
        return "données insuffisantes"
    if value < MODERATE:
        return "stable"
    return "dérive modérée" if value < SEVERE else "dérive forte"


class DriftMonitor:
    def __init__(self, reference: dict, window: int = WINDOW, min_samples: int = MIN_SAMPLES):
        self.ref = reference
        self.min_samples = min_samples
        self.healthy_cycles = reference["healthy_cycles"]
        self._sensors = {s: deque(maxlen=window) for s in reference["sensors"]}
        self._settings = {s: deque(maxlen=window) for s in reference["settings"]}
        self._out_of_range: deque[bool] = deque(maxlen=window)
        lo_hi = {v: np.asarray(r, dtype=float) for v, r in reference["ranges"].items()}
        # Tolérance : 10 % de l'étendue (bruit de mesure), avec un plancher pour les constantes.
        self._bounds = {
            v: (lo - (tol := 0.1 * (hi - lo) + 1e-6 * abs(hi) + 1e-9), hi + tol)
            for v, (lo, hi) in lo_hi.items()
        }
        self._lock = threading.Lock()

    def observe(self, cycles: list[dict]) -> None:
        with self._lock:
            for row in cycles:
                for s, buffer in self._settings.items():
                    if isinstance(row.get(s), int | float):
                        buffer.append(float(row[s]))
                if (
                    isinstance(row.get("cycle"), int | float)
                    and row["cycle"] <= self.healthy_cycles
                ):
                    for s, buffer in self._sensors.items():
                        if isinstance(row.get(s), int | float):
                            buffer.append(float(row[s]))
                outside = any(
                    isinstance(row.get(v), int | float) and not lo <= row[v] <= hi
                    for v, (lo, hi) in self._bounds.items()
                )
                self._out_of_range.append(outside)

    def _group(self, name: str, buffers: dict) -> dict:
        out = {}
        for var, buffer in buffers.items():
            values = np.fromiter(buffer, float)
            value = psi(self.ref[name][var], values) if len(values) >= self.min_samples else None
            out[var] = {"psi": None if value is None else round(value, 4),
                        "status": status(value), "samples": len(values)}  # fmt: skip
        return out

    def report(self) -> dict:
        with self._lock:
            sensors = self._group("sensors", self._sensors)
            settings = self._group("settings", self._settings)
            n = len(self._out_of_range)
            oor = sum(self._out_of_range) / n if n else 0.0
        psis = [v["psi"] for g in (sensors, settings) for v in g.values() if v["psi"] is not None]
        worst = max(psis, default=None)
        if n and oor > OUT_OF_RANGE_ALERT:
            overall = "hors domaine"
        else:
            overall = status(worst)
        return {
            "overall": overall,
            "max_psi": worst,
            "out_of_range_ratio": round(oor, 4),
            "samples": n,
            "thresholds": {
                "moderate": MODERATE,
                "severe": SEVERE,
                "out_of_range": OUT_OF_RANGE_ALERT,
            },  # fmt: skip
            "sensors_healthy_phase": sensors,
            "operating_settings": settings,
        }


_monitor: DriftMonitor | None = None
_monitor_lock = threading.Lock()


def get_monitor() -> DriftMonitor:
    global _monitor
    with _monitor_lock:
        if _monitor is None:
            _monitor = DriftMonitor(json.loads(REFERENCE_PATH.read_text(encoding="utf-8")))
    return _monitor


_quota: dict[str, deque] = {}
_quota_lock = threading.Lock()


def _allowed(client: str, n: int) -> int:
    """Nombre de cycles qu'un client peut encore verser dans la fenêtre (quota horaire)."""
    now = time.monotonic()
    with _quota_lock:
        if len(_quota) > 10_000:
            for key in [k for k, h in _quota.items() if not h or now - h[-1][0] > QUOTA_WINDOW_S]:
                del _quota[key]
        history = _quota.setdefault(client, deque())
        while history and now - history[0][0] > QUOTA_WINDOW_S:
            history.popleft()
        granted = max(0, min(n, CLIENT_QUOTA - sum(c for _, c in history)))
        if granted:
            history.append((now, granted))
        return granted


def record(cycles: list[dict], client: str = "inconnu") -> int:
    """Verse des cycles reçus dans la fenêtre de surveillance, dans la limite du quota du client.

    Un client ne peut pas remplir seul la fenêtre (5 000 cycles) avec des données fabriquées
    pour déclencher ou masquer une dérive. Ne fait jamais échouer la requête.
    """
    try:
        granted = _allowed(client, len(cycles))
        if granted:
            get_monitor().observe(cycles[-granted:])
        return granted
    except Exception as exc:  # noqa: BLE001 — la surveillance ne doit pas casser le service
        import logging

        logging.getLogger("copilote.monitoring").warning("Surveillance indisponible : %s", exc)
        return 0


class DriftCollector:
    """Métriques Prometheus calculées au moment de la collecte (toutes les 15 s), et non à
    chaque requête : le coût de calcul ne dépend pas du trafic."""

    def collect(self):
        report = get_monitor().report()
        psi_family = GaugeMetricFamily(
            "input_drift_psi",
            "PSI des données reçues vs entraînement",
            labels=["group", "variable"],
        )
        for group, key in (
            ("sensors", "sensors_healthy_phase"),
            ("settings", "operating_settings"),
        ):
            for var, item in report[key].items():
                if item["psi"] is not None:
                    psi_family.add_metric([group, var], item["psi"])
        yield psi_family
        yield GaugeMetricFamily(
            "input_out_of_range_ratio",
            "Part des cycles reçus hors des bornes d'entraînement",
            value=report["out_of_range_ratio"],
        )
        yield GaugeMetricFamily(
            "input_drift_samples",
            "Cycles reçus dans la fenêtre de surveillance",
            value=report["samples"],
        )


REGISTRY.register(DriftCollector())


def main() -> None:
    from copilote.ml.data import load_split

    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/raw/cmapss"
    train = load_split(data_dir, "FD001")
    REFERENCE_PATH.write_text(json.dumps(build_reference(train), indent=1), encoding="utf-8")
    print(f"Référence écrite : {REFERENCE_PATH} ({len(train)} cycles)")


if __name__ == "__main__":
    main()
