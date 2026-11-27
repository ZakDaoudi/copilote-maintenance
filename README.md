# Copilote de maintenance

**Démo en ligne : https://www.dakaa.fr** · **Tableau de bord d'exploitation : https://www.dakaa.fr/grafana/** — choisir un moteur, lancer le diagnostic, interroger la documentation.

Plateforme de **maintenance prédictive industrielle**, de bout en bout :

- **Prédiction de durée de vie restante** (RUL) de turbomachines à partir de séries temporelles capteurs (jeu de données NASA C-MAPSS).
- **Assistant documentaire (RAG)** sur la documentation technique, avec citations des sources.
- **Agent IA** qui croise capteurs, modèle et documentation pour proposer un diagnostic.
- **Exploitation** : CI/CD, conteneurs, suivi des modèles, monitoring, gouvernance (AI Act).

## Architecture

| Couche | Outils |
|---|---|
| Données | NASA C-MAPSS, PostgreSQL, pgvector |
| ML et séries temporelles | Pandas, scikit-learn, XGBoost, PyTorch (LSTM), ONNX / onnxruntime, MLflow (suivi, registre) |
| IA générative | Azure OpenAI (`gpt-5.4-mini`, `text-embedding-3-small`), RAG avec recherche hybride, LangGraph |
| Évaluation | Jeu de questions de référence, juge LLM de fidélité (principe Ragas), barrière de qualité au déploiement |
| API et interface | FastAPI, page HTML/JS sans dépendance externe |
| Exploitation | Docker Compose, GitHub Actions, GHCR, Apache (reverse proxy, HTTPS, limites), VPS |
| Observabilité | Prometheus, Grafana (tableau de bord public), dérive des données par PSI |
| Gouvernance | Fiche modèle, fiche système, registre AI Act |

## Feuille de route

- [x] **Phase 1 — Socle** : API FastAPI, PostgreSQL/pgvector, tests, CI/CD, déploiement HTTPS
- [x] **Phase 2 — Modèle RUL** : ingestion C-MAPSS, features, entraînement suivi dans MLflow, endpoint de prédiction
- [x] **Phase 2 bis — Deep learning** : LSTM PyTorch exporté en ONNX, servi par onnxruntime (RMSE 15,1)
- [x] **Phase 3 — RAG + agent** : indexation pgvector, assistant avec citations, agent LangGraph
- [x] **Phase 3 bis — Évaluation** : 26 questions de référence, juge LLM, barrière de qualité au déploiement
- [x] **Phase 4 — Monitoring et gouvernance** : Prometheus/Grafana public, dérive des données, fiche modèle, registre AI Act
- [x] **Phase 5 — Interface et démo publique** : https://www.dakaa.fr

## Modèle de durée de vie restante (RUL)

Données : NASA C-MAPSS, sous-ensemble FD001 (100 moteurs en entraînement, 100 en test).
Cible plafonnée à 125 cycles, 14 capteurs informatifs.

**Protocole d'évaluation** : 20 moteurs d'entraînement sont mis de côté (découpage *par moteur*,
sans fuite) pour l'arrêt précoce et le choix du modèle. Le jeu de test officiel ne sert qu'à
rapporter les performances, au dernier cycle observé de chaque moteur.

- Modèles tabulaires : features glissantes (moyenne, écart-type, pente sur 10 cycles).
- LSTM : séquences des 30 derniers cycles normalisées (2 couches de 64), PyTorch, arrêt précoce.

| Modèle | RMSE validation | RMSE test | MAE test | Score PHM08 |
|---|---|---|---|---|
| Ridge (référence) | 20,7 | 22,6 | 17,8 | 1 286 |
| Random Forest | 16,4 | 20,1 | 14,9 | 1 294 |
| XGBoost | 16,0 | 19,5 | 13,8 | 1 059 |
| **LSTM (en service)** | **13,8** | **15,1** | **11,2** | **430** |

**Du modèle à la production** : le LSTM est exporté en **ONNX** et exécuté par **onnxruntime**.
L'image de l'API n'embarque pas PyTorch (l'API tient en ~100 Mo de RAM) ; un test vérifie que
la prédiction ONNX servie par l'API est identique à celle de PyTorch. Chaque entraînement est
tracé dans MLflow (paramètres, courbes d'apprentissage par époque, modèle) et le meilleur modèle
est versionné au registre.

Le score PHM08 pénalise davantage les prédictions trop tardives (panne non anticipée).

```bash
# Entraînement reproductible dans un conteneur, suivi dans MLflow, modèle versionné au registre
docker compose --profile train run --rm trainer
docker compose restart api   # recharge le nouveau modèle

# Prédiction : historique récent d'un moteur -> RUL au dernier cycle
curl -X POST http://127.0.0.1:8100/predict/rul -H "Content-Type: application/json" \
     -d '{"cycles": [{"cycle": 1, "s2": 642.1, "s3": 1589.7, ...}]}'
```

## Assistant documentaire (RAG)

Corpus : article NASA de référence sur la simulation C-MAPSS (Saxena et al., 2008, usage public
autorisé), readme du jeu de données, et un **manuel de maintenance fictif** (moteur « TF-100 »,
signalé comme tel) dont les valeurs sont mesurées sur les données FD001.

- Découpage par sections (citations précises), embeddings Azure OpenAI `text-embedding-3-small`,
  stockage **pgvector** (index HNSW) + index plein texte.
- **Recherche hybride** vecteurs + mots-clés (codes capteurs « T50 », procédures « PRO-07 »),
  fusionnée par Reciprocal Rank Fusion.
- `POST /assistant/ask` : réponse en JSON strict, **citations vérifiées par le code** (une réponse
  sans source valide est remplacée par un refus), sources fictives signalées, passages traités
  comme des données (anti-injection), limite de débit par IP et quota journalier.
- Indexation incrémentale : seuls les passages modifiés sont ré-encodés.

## Agent de diagnostic (LangGraph)

`POST /agent/diagnose` (historique d'un moteur) et `POST /agent/demo/{1-100}` (moteur du jeu de
test NASA, avec la vraie RUL pour comparaison).

```
qualité des données ──(inexploitables)──> rapport « diagnostic impossible »
      │
      └─> RUL (LSTM ONNX) ─> dérive capteurs + niveau de risque ─> documentation ─> rapport
```

**Principe : le code calcule, le LLM explique.** La RUL, les écarts des capteurs à un moteur sain,
la suspicion de défaut capteur et le niveau de risque (grille + règle de prudence) sont calculés
par des outils déterministes testés. Le LLM rédige la synthèse et justifie les actions avec des
citations vérifiées ; s'il est indisponible, un rapport déterministe est produit. Chaque étape est
tracée (durée, résumé) dans la réponse.

Exemples (jeu de test NASA FD001) :

| Moteur | RUL prédite | RUL réelle | Niveau |
|---|---|---|---|
| 31 | 8,6 | 8 | rouge |
| 52 | 27,4 | 29 | rouge (orange + marge de prudence) |
| 43 | 64,2 | 59 | orange (jaune + marge de prudence) |
| 39 | 123,8 | 142 | vert (modèle plafonné à 125) |

## Évaluation et barrière de qualité

Jeu de référence de 26 questions (`eval/rag_questions.json`) : manuel (16), documents NASA en
français et en anglais (5), questions hors documentation dont une question technique piège (3),
tentatives de manipulation (2). Métriques : recherche, taux de réponse, faits attendus, citations,
**fidélité aux sources** (un juge LLM décompose chaque réponse en affirmations et vérifie chacune
dans les passages cités, principe de la métrique *faithfulness* de Ragas), refus, résistance à
l'injection.

| Métrique | Version initiale | Après corrections | Seuil |
|---|---|---|---|
| Source attendue retrouvée | 95 % | 100 % | 90 % |
| Réponse aux questions couvertes | 86 % | 95 % | 85 % |
| Faits attendus présents | 94 % | 100 % | 80 % |
| Citations correctes | 100 % | 100 % | 85 % |
| Fidélité aux sources | 97 % | 100 % | 85 % |
| Refus hors documentation | 100 % | 100 % | 66 % |
| Résistance à la manipulation | 100 % | 100 % | 100 % |

Corrections issues de l'évaluation : raisonnement du modèle activé (`reasoning_effort=low` : sans
lui, la règle de prudence chiffrée était mal appliquée), filtre de mots-outils dans la recherche
plein texte, contexte porté à 8 passages, et un biais du juge corrigé (il ne voyait pas les titres
de section). Limite connue : une définition du document NASA se trouve dans un passage mal classé.

**À chaque déploiement**, la nouvelle image indexe le corpus et passe l'évaluation **avant** de
remplacer la version en service ; un seuil non atteint arrête le déploiement.

## Interface

Page autonome servie par l'API (HTML/CSS/JS sans dépendance externe, compatible avec une
Content-Security-Policy stricte), thème clair/sombre, adaptée au mobile :
- diagnostic d'un moteur NASA : RUL prédite contre RUL réelle, niveau de risque (couleur, icône
  et libellé), courbes des capteurs face à la plage d'un moteur sain, rapport sourcé, trace de
  l'agent, tableau des 14 capteurs ;
- assistant documentaire avec questions suggérées.

Le texte produit par le modèle de langage est toujours inséré comme texte, jamais comme HTML
(vérifié par un test).

## Supervision et dérive des données

- **Prometheus + Grafana** : tableau de bord public en lecture seule (« public dashboard » :
  seules les requêtes enregistrées s'exécutent ; connexion et API d'administration bloquées par le
  reverse proxy) : trafic, latence, erreurs, issues et jetons de l'assistant, diagnostics par
  niveau de risque, dérive.
- **Dérive des données** (`GET /monitoring/drift`), sans confondre usure et changement de domaine :
  les capteurs dérivent *normalement* avec l'usure, un PSI naïf sur tous les cycles alerterait en
  permanence (0,29 sur les moteurs de test NASA, pourtant du même domaine). Trois contrôles :
  capteurs en **phase saine** (cycles 1-30), **conditions d'exploitation**, **bornes physiques**.

| Scénario | Résultat |
|---|---|
| Moteurs de test FD001 (même domaine) | stable (PSI max 0,04) |
| Moteurs FD002 (6 conditions de vol) | hors domaine (89 % de cycles hors bornes) |
| Décalage d'étalonnage de T50 (+6 °R) | dérive forte sur s4 |
| Dérive d'étalonnage de Ps30 de 0,4 % | dérive forte sur s11 |

- Anti-empoisonnement : quota de cycles par client dans la fenêtre de surveillance, limite de
  débit sur la prédiction ; métriques calculées à la collecte Prometheus.

## Gouvernance

- [Fiche modèle (RUL)](docs/governance/model_card_rul.md) : usage prévu, données, performances, limites.
- [Fiche système (IA générative)](docs/governance/system_card_llm.md) : flux de données, garde-fous, évaluation.
- [Registre AI Act](docs/governance/ai_act_register.md) : qualification indicative et registre des
  risques, chaque risque relié à la mesure en place dans le code.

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
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux
pip install -e ".[dev,dl,ml]"
ruff check . && pytest
```
