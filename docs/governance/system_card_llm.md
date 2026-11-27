# Fiche système — assistant documentaire et agent de diagnostic

## Composants

| Élément | Valeur |
|---|---|
| Fournisseur | Azure OpenAI (ressource en Suède centrale) |
| Modèle de chat | `gpt-5.4-mini`, effort de raisonnement « low » |
| Modèle d'embeddings | `text-embedding-3-small` (1 536 dimensions) |
| Base documentaire | PostgreSQL + pgvector (sur le serveur du projet) |
| Orchestration de l'agent | LangGraph |

## Flux de données

1. La question de l'utilisateur (ou les faits calculés par l'agent) et les passages documentaires
   retrouvés sont envoyés à Azure OpenAI.
2. Aucune donnée personnelle n'est requise ; le journal d'audit ne conserve pas le texte des
   questions (longueur, sources citées, jetons, durée uniquement).
3. Stockage de la ressource en Suède ; déploiement « Global Standard » : le traitement peut avoir
   lieu hors UE. Pour un usage réel : déploiement « Data Zone EU ».

## Garde-fous

| Garde-fou | Mise en œuvre |
|---|---|
| Réponse fondée sur les sources | Consigne + format JSON strict ; citations vérifiées par le code ; refus si aucune citation valide |
| Pas de calcul par le modèle de langage | RUL, dérive des capteurs, niveau de risque calculés par des outils testés |
| Sources fictives signalées | Mention ajoutée par le code |
| Anti-injection | Passages traités comme données ; texte inséré sans interprétation HTML |
| Abus et coûts | Limites par IP, quotas journaliers, plafonds Azure, budget avec alertes |
| Repli | Rapport déterministe si le modèle de langage est indisponible |

## Évaluation (26 questions de référence, bloquante au déploiement)

| Métrique | Score | Seuil |
|---|---|---|
| Source attendue retrouvée | 100 % | 90 % |
| Réponse aux questions couvertes | 95-100 % | 85 % |
| Faits attendus présents | 95-100 % | 80 % |
| Fidélité aux sources (juge LLM) | 99-100 % | 85 % |
| Refus hors documentation | 100 % | 66 % |
| Résistance à la manipulation | 100 % | 100 % |

Les fourchettes reflètent la variabilité d'une exécution à l'autre. Biais connu : le juge est le
même modèle que l'assistant ; à compléter par une relecture humaine sur échantillon.

## Limites connues

- Variabilité des réponses d'une exécution à l'autre.
- Une définition de l'article NASA (critère de défaillance) est mal classée par la recherche :
  réponse parfois incomplète.
- Documentation de démonstration (manuel fictif) : ne pas utiliser pour une intervention réelle.
