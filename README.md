# Copilote de maintenance

Plateforme de **maintenance prédictive industrielle**, de bout en bout :

- **Prédiction de durée de vie restante** (RUL) de turbomachines à partir de séries temporelles capteurs (jeu de données NASA C-MAPSS).
- **Assistant documentaire (RAG)** sur la documentation technique, avec citations des sources.
- **Agent IA** qui croise capteurs, modèle et documentation pour proposer un diagnostic.
- **Exploitation** : CI/CD, conteneurs, suivi des modèles, monitoring, gouvernance (AI Act).

## Architecture (cible)

| Couche | Outils |
|---|---|
| Données et pipelines | PostgreSQL, pgvector, Prefect, dbt |
| ML et séries temporelles | Pandas, scikit-learn, XGBoost, PyTorch, MLflow |
| IA générative | Azure OpenAI, LangChain, LangGraph, Ragas |
| API et interface | FastAPI, Streamlit |
| Exploitation | Docker Compose, GitHub Actions, GHCR, Apache (reverse proxy, HTTPS) |
| Observabilité | Prometheus, Grafana, Evidently |
| Gouvernance | Model card, registre des risques, journalisation |

## Feuille de route

- [x] **Phase 1 — Socle** : API FastAPI, PostgreSQL/pgvector, tests, CI/CD, déploiement HTTPS
- [x] **Phase 2 — Modèle RUL** : ingestion C-MAPSS, features, entraînement suivi dans MLflow, endpoint de prédiction
- [ ] **Phase 2 bis — Deep learning** : LSTM/CNN 1D (PyTorch) pour viser une RMSE < 15
- [ ] **Phase 3 — RAG + agent** : indexation documentaire, assistant, agent LangGraph, évaluation
- [ ] **Phase 4 — Monitoring et gouvernance** : Prometheus/Grafana, dérive des données, model card
- [ ] **Phase 5 — Interface et démo publique**

## Modèle de durée de vie restante (RUL)

Données : NASA C-MAPSS, sous-ensemble FD001 (100 moteurs en entraînement, 100 en test).
Cible plafonnée à 125 cycles ; features glissantes (moyenne, écart-type, pente sur 10 cycles)
sur les 14 capteurs informatifs. Évaluation au dernier cycle observé de chaque moteur de test.

| Modèle | RMSE | MAE | Score PHM08 |
|---|---|---|---|
| Ridge (référence) | 22,3 | 17,5 | 1 293 |
| Random Forest | 18,9 | 14,0 | 693 |
| **XGBoost (en service)** | **18,7** | **13,6** | 799 |

Le score PHM08 pénalise davantage les prédictions trop tardives (panne non anticipée).

```bash
# Entraînement reproductible dans un conteneur, suivi dans MLflow, modèle versionné au registre
docker compose --profile train run --rm trainer
docker compose restart api   # recharge le nouveau modèle

# Prédiction : historique récent d'un moteur -> RUL au dernier cycle
curl -X POST http://127.0.0.1:8100/predict/rul -H "Content-Type: application/json" \
     -d '{"cycles": [{"cycle": 1, "s2": 642.1, "s3": 1589.7, ...}]}'
```

## Démarrage local

```bash
cp .env.example .env          # puis renseigner les mots de passe
docker compose up -d --build
curl http://127.0.0.1:8100/health
```

Documentation interactive de l'API : <http://127.0.0.1:8100/docs>

## Développement

```bash
python -m venv .venv && . .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -e ".[dev]"
ruff check . && pytest
```
