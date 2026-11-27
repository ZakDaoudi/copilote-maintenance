# Registre de conformité — règlement européen sur l'IA (AI Act)

> Analyse indicative réalisée dans le cadre d'un projet de démonstration, **pas un avis
> juridique**. Référence : règlement (UE) 2024/1689.

## 1. Description du système

Plateforme de maintenance prédictive composée de trois briques :

| Brique | Technique | Rôle |
|---|---|---|
| Prédiction de RUL | LSTM (apprentissage automatique) | estimer les cycles restants |
| Assistant documentaire | modèle de langage (Azure OpenAI) + recherche documentaire | répondre aux questions en citant la documentation |
| Agent de diagnostic | outils déterministes + modèle de langage | produire un rapport de diagnostic |

Données : simulées (NASA C-MAPSS) et documentation publique ou fictive ; aucune donnée personnelle
n'est traitée par les modèles.

## 2. Qualification

| Question | Analyse |
|---|---|
| Système d'IA au sens de l'article 3 ? | Oui (inférence à partir de données, sorties de type prédiction et recommandation). |
| Pratique interdite (article 5) ? | Non. |
| Haut risque ? | **Le démonstrateur : non** (pas de mise sur le marché ni de mise en service réelle). **Un déploiement réel** sur des moteurs d'aéronefs serait à analyser comme *composant de sécurité* d'un produit relevant de la législation d'harmonisation de l'annexe I (aviation civile, règlement (UE) 2018/1139) : les exigences s'appliqueraient alors au travers du cadre sectoriel (EASA), avec une évaluation de la conformité. |
| Transparence (article 50) | Oui pour l'assistant et l'agent : l'utilisateur doit savoir qu'il interagit avec une IA et que les textes sont générés. |
| Modèle d'IA à usage général | Les obligations du fournisseur du modèle de langage incombent à son fournisseur (OpenAI / Microsoft), pas à ce projet, qui en est utilisateur (déployeur). |

## 3. Registre des risques et mesures en place

| # | Risque | Gravité | Mesures en place (vérifiables dans le code) |
|---|---|---|---|
| R1 | Prédiction de RUL trop optimiste → panne non anticipée | Élevée | Choix du modèle sur validation ; score PHM08 suivi ; **marge de prudence de 15 cycles** appliquée par du code (`agent/tools.py`, testée) ; décision finale humaine |
| R2 | Utilisation hors domaine (autre condition de vol, autre moteur) | Élevée | Surveillance de dérive en 3 contrôles (`monitoring/drift.py`) ; statut « hors domaine » ; tableau de bord |
| R3 | Le modèle de langage invente une information (hallucination) | Élevée | Réponses limitées aux passages fournis ; **citations vérifiées par le code** ; refus si aucune source valide ; évaluation automatique de la fidélité (juge LLM, 26 questions) **bloquante au déploiement** |
| R4 | Le modèle de langage applique mal une règle chiffrée | Élevée | RUL, niveau de risque et dérive **calculés par des outils déterministes** ; le modèle de langage ne fait que rédiger ; raisonnement activé ; cas couvert par l'évaluation |
| R5 | Confusion avec une documentation réelle | Moyenne | Manuel signalé **fictif** dans chaque fichier, mention ajoutée par le code à toute réponse qui s'en sert, bandeau dans l'interface |
| R6 | Injection de prompt (via la question ou les documents) | Moyenne | Passages traités comme données ; refus testés ; questions de manipulation dans l'évaluation ; texte du modèle inséré comme texte dans l'interface (pas d'injection HTML, testé) |
| R7 | Abus et coûts (appels massifs au modèle de langage) | Moyenne | Limites par IP et quotas journaliers ; IP client fiable derrière le proxy (contournement corrigé) ; plafonds de débit Azure ; budget avec alertes |
| R8 | Empoisonnement de la surveillance (données fabriquées) | Faible | Quota de cycles par client et par heure ; limite de débit sur la prédiction |
| R9 | Indisponibilité du modèle de langage | Faible | Rapport déterministe de repli ; trace d'exécution |
| R10 | Traitement de données hors UE | Faible | Données stockées en Suède ; traitement « Global Standard » possible hors UE (offre d'essai sans zone de données UE) ; aucune donnée personnelle envoyée. En production : déploiement « Data Zone EU » |

## 4. Exigences d'un système à haut risque : où en serait le projet

| Exigence (articles 9 à 15) | État dans le projet |
|---|---|
| Gestion des risques | Registre ci-dessus, à maintenir à chaque évolution |
| Données et gouvernance des données | Origine et découpage documentés (fiche modèle), pas de fuite entre moteurs |
| Documentation technique | README, fiche modèle, fiche système, code et historique Git |
| Journalisation | Journal d'audit de l'assistant (sans contenu personnel), trace d'exécution de l'agent, métriques |
| Transparence | Interface et réponses indiquant le caractère généré, les sources et les limites |
| Contrôle humain | Décision finale au responsable maintenance, rappelée dans chaque rapport |
| Exactitude, robustesse, cybersécurité | Métriques publiées, évaluation bloquante, tests automatisés, revue de sécurité, limites de débit |

## 5. Points ouverts

- Validation sur données réelles et par des experts métier.
- Procédure de gestion des incidents et de retour d'expérience.
- Revue périodique de l'évaluation (jeu de questions enrichi, juge humain sur échantillon).
