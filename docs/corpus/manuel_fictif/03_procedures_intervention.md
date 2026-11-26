---
titre: Manuel de maintenance TF-100 — Procédures d'intervention
statut: DOCUMENT FICTIF rédigé pour le projet « Copilote de maintenance » (démonstration)
---

> **Document fictif.** Rédigé pour un projet de démonstration. Les procédures, seuils et
> références (PRO-xx) sont inventés pour illustrer un processus de maintenance prédictive.
> Ne pas utiliser pour une intervention réelle.

# Procédures d'intervention du TF-100

## Grille de décision selon la durée de vie restante estimée (RUL)

| RUL estimée | Niveau | Décision |
|---|---|---|
| Plus de 100 cycles | Vert — normal | Surveillance standard, aucune action. |
| 50 à 100 cycles | Jaune — surveillance renforcée | Analyse des tendances tous les 5 cycles, procédure PRO-02. |
| 20 à 50 cycles | Orange — planification | Planifier la dépose au prochain créneau atelier, procédures PRO-03 et PRO-04. |
| Moins de 20 cycles | Rouge — immobilisation | Immobiliser le moteur, procédure PRO-05. |

Règle de prudence : compte tenu de l'erreur du modèle (environ 15 cycles en RMSE), un moteur
dont la RUL estimée dépasse un seuil de moins de 15 cycles est traité au niveau de gravité
**plus élevé** (le niveau situé sous ce seuil). Exemples : une RUL estimée de 30 cycles est à
10 cycles au-dessus du seuil de 20 : elle est traitée en **rouge** et non en orange. Une RUL
estimée de 110 cycles est à 10 cycles au-dessus du seuil de 100 : elle est traitée en
**jaune**. Une RUL estimée de 40 cycles (20 cycles au-dessus du seuil de 20) reste en orange.
Le modèle de RUL plafonne ses prédictions à 125 cycles : au-delà, il indique seulement que la
dégradation n'est pas encore observable.

## PRO-02 — Surveillance renforcée
1. Relever les 14 capteurs de diagnostic à chaque cycle.
2. Tracer T50 (s4), Ps30 (s11) et P30 (s7) sur les 30 derniers cycles.
3. Si au moins trois capteurs de la signature HPC dérivent dans le même sens : passer en PRO-03.

## PRO-03 — Inspection boroscopique du compresseur haute pression
1. Moteur à l'arrêt et refroidi (au moins 2 heures après le dernier cycle).
2. Inspecter les étages 1 à 9 du compresseur haute pression par les orifices boroscopiques.
3. Rechercher : encrassement, érosion du bord d'attaque, déformation en bout d'aube.
4. Consigner les observations dans le dossier moteur avec photos.
Durée indicative : 4 heures, 2 techniciens.

## PRO-04 — Lavage du compresseur
Indiqué lorsque l'inspection PRO-03 montre un encrassement sans dommage mécanique.
Un lavage peut restaurer une partie du rendement ; mesurer T50 et Ps30 sur les 10 cycles suivants
pour confirmer l'effet. Si aucune amélioration : planifier la dépose.

## PRO-05 — Immobilisation et dépose moteur
1. Interdire tout nouveau cycle.
2. Informer le responsable de flotte et l'atelier moteur.
3. Déposer le moteur pour révision du compresseur haute pression.
Le dossier de dépose doit contenir : l'historique capteurs, la RUL estimée et sa date, les
résultats PRO-03 s'ils existent.

## PRO-07 — Vérification de la chaîne de mesure
À appliquer en cas de suspicion de défaut de capteur (voir le guide de diagnostic).
1. Contrôler la connectique et le câblage du capteur concerné.
2. Comparer avec le capteur redondant lorsqu'il existe (s8/s13, s9/s14).
3. Remplacer le capteur si l'écart persiste, puis réévaluer la RUL sur un historique corrigé.

## Responsabilités
La décision d'immobilisation appartient au responsable maintenance. Les recommandations
produites par l'assistant IA sont une **aide à la décision** : elles ne remplacent pas
l'expertise d'un technicien qualifié.
