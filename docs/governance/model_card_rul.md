# Fiche modèle — prédiction de durée de vie restante (RUL)

| | |
|---|---|
| Modèle en service | LSTM (PyTorch), exporté en ONNX, exécuté par onnxruntime |
| Version | registre MLflow `rul-fd001`, version 2 |
| Tâche | régression : cycles restants avant défaillance d'un turboréacteur |
| Statut | démonstration (projet de portfolio), **pas d'usage opérationnel** |

## Usage prévu

- **Prévu** : estimer, à partir des 30 derniers cycles de 14 capteurs, le nombre de cycles de
  fonctionnement restants d'un moteur du type et des conditions d'exploitation du jeu NASA
  C-MAPSS FD001 (une condition de vol, dégradation du compresseur haute pression).
- **Rôle** : aide à la décision. La décision d'intervention appartient au responsable maintenance
  (grille de décision et règle de prudence appliquées par du code, voir l'agent).
- **Hors périmètre** : moteurs réels, autres conditions de vol (FD002, FD004), autres modes de
  défaillance (dégradation du fan, FD003/FD004), toute décision de navigabilité.

## Données

- **Source** : NASA Prognostics Center of Excellence, C-MAPSS, sous-ensemble FD001 (données
  simulées, publiques). 100 moteurs en entraînement (jusqu'à la panne), 100 en test.
- **Cible** : RUL plafonnée à 125 cycles (en début de vie, la dégradation n'est pas observable).
- **Variables** : 14 capteurs informatifs (7 capteurs constants écartés), normalisation min-max
  apprise sur l'entraînement uniquement.
- **Découpage** : 80 moteurs pour l'apprentissage, 20 pour la validation, **par moteur** (aucun
  moteur des deux côtés). Le jeu de test NASA ne sert qu'à mesurer les performances finales.
- **Données personnelles** : aucune.

## Performances (jeu de test NASA FD001, dernier cycle observé de chaque moteur)

| Modèle | RMSE | MAE | Score PHM08 |
|---|---|---|---|
| Ridge (référence) | 22,6 | 17,8 | 1 286 |
| Random Forest | 20,1 | 14,9 | 1 294 |
| XGBoost | 19,5 | 13,8 | 1 059 |
| **LSTM (en service)** | **15,1** | **11,2** | **430** |

Le modèle est choisi sur la validation (RMSE 13,8), jamais sur le test. Le score PHM08 pénalise
davantage les prédictions trop tardives (panne non anticipée).

## Limites connues

- **Erreur** : environ 11 cycles en moyenne, 15 en RMSE ; certaines erreurs individuelles sont
  bien plus grandes. D'où la marge de prudence de 15 cycles appliquée par l'agent.
- **Plafond** : prédictions limitées à 125 cycles ; au-delà, le modèle indique seulement que la
  dégradation n'est pas encore visible (ex. moteur 39 : 124 prédits pour 142 réels).
- **Historique court** : moins de 30 cycles, la fenêtre est complétée et la prédiction moins
  fiable (signalé par le contrôle qualité de l'agent).
- **Domaine** : une seule condition de vol ; hors domaine, les prédictions ne sont pas garanties
  (détecté par la surveillance de dérive, voir ci-dessous).
- **Données simulées** : aucune validation sur moteur réel.

## Surveillance en production

- Dérive des données d'entrée (`GET /monitoring/drift`, tableau de bord Grafana) : capteurs en
  phase saine, conditions d'exploitation, bornes physiques. Validé sur les données NASA : FD001
  stable, FD002 détecté hors domaine, décalage d'étalonnage de 0,4 % détecté.
- Métriques de service (latence, erreurs) et décisions de risque par niveau.

## Reproductibilité

- Entraînement conteneurisé (`docker compose --profile train run --rm trainer`), graines fixées,
  versions de scikit-learn et XGBoost figées, paramètres et courbes d'apprentissage dans MLflow.
- Le même module de prétraitement sert à l'entraînement et à l'API ; un test vérifie que la
  prédiction ONNX est identique à celle de PyTorch.
