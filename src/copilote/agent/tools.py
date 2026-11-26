"""Outils déterministes de l'agent : qualité des données, dérive des capteurs, niveau de risque.

Principe : tout ce qui est calculable l'est par du code testé. Le modèle de langage ne fait
que rédiger le rapport à partir de ces faits ; il ne calcule ni la RUL ni le niveau de risque
(lors des essais, il appliquait mal la règle de prudence chiffrée).
"""

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from copilote.ml.features import USED_SENSORS

# Référence « moteur sain » : moyenne et écart-type par capteur, calculés sur FD001
# (5 607 cycles de moteurs à plus de 150 cycles de la panne).
HEALTHY: dict[str, tuple[float, float]] = {
    "s2": (642.3736, 0.3730), "s3": (1586.9156, 4.6505), "s4": (1402.6792, 5.8608),
    "s7": (553.9629, 0.6153), "s8": (2388.0558, 0.0538), "s9": (9057.0073, 8.2240),
    "s11": (47.3499, 0.1734), "s12": (521.9181, 0.4976), "s13": (2388.0548, 0.0546),
    "s14": (8138.2914, 7.7830), "s15": (8.4179, 0.0263), "s17": (392.2559, 1.1383),
    "s20": (38.9328, 0.1289), "s21": (23.3599, 0.0782),
}  # fmt: skip

# Sens de variation attendu lors d'une dégradation du compresseur HP (+1 hausse, -1 baisse).
SIGNATURE = {
    "s2": 1, "s3": 1, "s4": 1, "s7": -1, "s8": 1, "s9": 1, "s11": 1,
    "s12": -1, "s13": 1, "s14": 1, "s15": 1, "s17": 1, "s20": -1, "s21": -1,
}  # fmt: skip

LABELS = {
    "s2": "T24 (sortie compresseur BP)", "s3": "T30 (sortie compresseur HP)",
    "s4": "T50 (sortie turbine BP)", "s7": "P30 (pression sortie compresseur HP)",
    "s8": "Nf (vitesse fan)", "s9": "Nc (vitesse corps)", "s11": "Ps30 (pression statique HP)",
    "s12": "phi (débit carburant / Ps30)", "s13": "NRf (vitesse fan corrigée)",
    "s14": "NRc (vitesse corps corrigée)", "s15": "BPR (taux de dilution)",
    "s17": "htBleed (enthalpie de prélèvement)", "s20": "W31 (refroidissement turbine HP)",
    "s21": "W32 (refroidissement turbine BP)",
}  # fmt: skip

DRIFT_Z = 2.0  # écart (en écarts-types sains) à partir duquel un capteur est en dérive
RECENT = 10  # nombre de derniers cycles moyennés
MIN_HISTORY = 30  # en dessous, la prédiction du LSTM est moins fiable (fenêtre de 30 cycles)
PRUDENCE_MARGIN = 15  # cycles, ≈ RMSE du modèle

# Grille de décision (manuel TF-100, procédures d'intervention) : niveau, seuil bas, actions.
LEVELS = [
    ("vert", 100, ["Surveillance standard, aucune action."]),
    ("jaune", 50, ["Surveillance renforcée : analyse des tendances tous les 5 cycles (PRO-02)."]),
    ("orange", 20, ["Inspection boroscopique du compresseur HP (PRO-03).",
                    "Lavage compresseur si encrassement sans dommage (PRO-04).",
                    "Planifier la dépose au prochain créneau atelier."]),
    ("rouge", 0, ["Immobiliser le moteur : aucun nouveau cycle (PRO-05).",
                  "Informer le responsable de flotte et l'atelier moteur."]),
]  # fmt: skip


@dataclass
class QualityReport:
    ok: bool
    n_cycles: int
    issues: list[str] = field(default_factory=list)  # bloquants
    warnings: list[str] = field(default_factory=list)


@dataclass
class SensorFinding:
    sensor: str
    label: str
    recent_mean: float
    z: float
    status: str  # normal | dérive | sens inattendu


@dataclass
class SensorAssessment:
    findings: list[SensorFinding]
    drifting: list[str]
    sensor_fault_suspected: bool
    fault_reasons: list[str] = field(default_factory=list)


@dataclass
class RiskAssessment:
    level: str
    base_level: str
    reason: str
    actions: list[str]


def check_quality(df: pd.DataFrame) -> QualityReport:
    missing = sorted({"cycle", *USED_SENSORS} - set(df.columns))
    if missing:
        return QualityReport(False, len(df), [f"Capteurs ou colonnes manquants : {missing}"])
    report = QualityReport(True, len(df))
    if df[USED_SENSORS].isna().any().any():
        report.ok = False
        report.issues.append("Valeurs manquantes dans les mesures capteurs.")
    cycles = df["cycle"].to_numpy()
    if len(np.unique(cycles)) != len(cycles):
        report.ok = False
        report.issues.append("Numéros de cycle en double.")
    if not report.ok:
        return report

    gaps = int((np.diff(np.sort(cycles)) > 1).sum())
    if gaps:
        report.warnings.append(f"{gaps} interruption(s) dans la numérotation des cycles.")
    if len(df) < MIN_HISTORY:
        report.warnings.append(
            f"Historique court ({len(df)} cycles < {MIN_HISTORY}) : prédiction moins fiable."
        )
    ordered = df.sort_values("cycle")
    for s in USED_SENSORS:
        sd = HEALTHY[s][1]
        values = ordered[s].to_numpy(dtype=float)
        if len(values) >= RECENT and np.ptp(values[-RECENT:]) == 0 and s != "s17":
            report.warnings.append(f"{s} figé sur les {RECENT} derniers cycles (capteur bloqué ?).")
        if len(values) > 1 and np.abs(np.diff(values)).max() > 8 * sd:
            report.warnings.append(f"{s} : saut brutal d'un cycle à l'autre.")
    return report


def assess_sensors(df: pd.DataFrame) -> SensorAssessment:
    recent = df.sort_values("cycle").tail(RECENT)
    findings: list[SensorFinding] = []
    z: dict[str, float] = {}
    for s in USED_SENSORS:
        mu, sd = HEALTHY[s]
        mean = float(recent[s].mean())
        z[s] = (mean - mu) / sd
        if abs(z[s]) < DRIFT_Z:
            status = "normal"
        elif np.sign(z[s]) == SIGNATURE[s]:
            status = "dérive"
        else:
            status = "sens inattendu"
        findings.append(SensorFinding(s, LABELS[s], round(mean, 4), round(z[s], 2), status))

    drifting = [f.sensor for f in findings if f.status == "dérive"]
    reasons = []
    for a, b in (("s8", "s13"), ("s9", "s14")):
        if abs(z[a] - z[b]) > 4:
            reasons.append(f"{a} et {b} (mesures redondantes) divergent.")
    strong = [f.sensor for f in findings if abs(f.z) >= 3]
    if len(strong) == 1 and len(drifting) <= 2:
        reasons.append(f"{strong[0]} s'écarte seul, sans les capteurs physiquement liés.")
    unexpected = [f.sensor for f in findings if f.status == "sens inattendu"]
    if unexpected:
        reasons.append(f"Évolution contraire à la signature attendue : {unexpected}.")
    return SensorAssessment(findings, drifting, bool(reasons), reasons)


def _base_index(rul: float) -> int:
    if rul > 100:
        return 0
    if rul >= 50:
        return 1
    if rul >= 20:
        return 2
    return 3


def assess_risk(rul: float, sensor_fault_suspected: bool = False) -> RiskAssessment:
    """Niveau de risque selon la grille du manuel, règle de prudence comprise."""
    base = _base_index(rul)
    index = base
    lower = LEVELS[base][1]
    reason = f"RUL estimée {rul:.0f} cycles : niveau de base {LEVELS[base][0]}."
    if base < 3 and rul - lower < PRUDENCE_MARGIN:
        index = base + 1
        reason += (
            f" À {rul - lower:.0f} cycles seulement au-dessus du seuil de {lower} "
            f"(marge de prudence {PRUDENCE_MARGIN}) : relevé au niveau {LEVELS[index][0]}."
        )
    if rul >= 120:
        reason += " Le modèle plafonne à 125 : dégradation pas encore observable."
    actions = list(LEVELS[index][2])
    if sensor_fault_suspected:
        actions.insert(0, "Vérifier la chaîne de mesure avant toute décision (PRO-07).")
    return RiskAssessment(LEVELS[index][0], LEVELS[base][0], reason, actions)


def as_dict(obj) -> dict:
    return asdict(obj)
