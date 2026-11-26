---
titre: Manuel de maintenance TF-100 — Guide de diagnostic
statut: DOCUMENT FICTIF rédigé pour le projet « Copilote de maintenance » (démonstration)
---

> **Document fictif.** Rédigé pour un projet de démonstration à partir des données simulées
> NASA C-MAPSS. Le moteur TF-100, ses procédures et ses références n'existent pas.
> Ne pas utiliser pour une intervention réelle.

# Guide de diagnostic du TF-100

## Modes de défaillance couverts

### Dégradation du compresseur haute pression (HPC)
Mode de défaillance unique des jeux FD001 et FD002, présent aussi dans FD003 et FD004.
Causes typiques sur un moteur réel : encrassement des aubes, érosion, augmentation des jeux en
bout d'aube. Effet : perte de rendement et de débit du compresseur.
Signature capteurs : voir le document « Capteurs et symptômes », section « Lecture d'ensemble ».
Évolution : lente au début, puis accélération dans les 50 derniers cycles environ.

### Dégradation du fan
Présente dans FD003 et FD004 uniquement (en plus de la dégradation HPC).
Signature attendue : évolution anormale des vitesses du fan (s8, s13) et du taux de dilution
(s15) sans hausse marquée des températures du corps haute pression (s3).
Le modèle de prédiction actuellement en service est entraîné sur FD001 : il ne couvre **pas**
la dégradation du fan. Toute suspicion de dégradation fan doit être traitée par un expert.

## Démarche de diagnostic en quatre étapes

1. **Vérifier la qualité des données** : cycles manquants, valeurs constantes anormales, sauts
   brusques. Un historique de moins de 30 cycles réduit la fiabilité de la prédiction.
2. **Comparer chaque capteur à sa valeur saine** (document « Capteurs et symptômes »). Compter
   les capteurs qui s'écartent dans le sens de la signature HPC.
3. **Consulter la durée de vie restante estimée (RUL)** fournie par le modèle, en cycles.
   L'erreur moyenne du modèle est d'environ 11 cycles (RMSE 15 cycles sur le jeu de test) :
   toujours raisonner avec une marge.
4. **Décider** selon la grille du document « Procédures d'intervention ».

## Défaut de capteur

Suspecter un défaut de capteur plutôt qu'une dégradation lorsque :
- un seul capteur dérive alors que les capteurs physiquement liés restent stables
  (exemple : T50 en hausse mais T30, Ps30 et Nc stables) ;
- s8 et s13 (ou s9 et s14) divergent l'un de l'autre ;
- la valeur saute brutalement d'un cycle à l'autre puis reste figée.
Action : demander une vérification de la chaîne de mesure (procédure PRO-07) avant toute
décision de dépose moteur.

## Erreurs fréquentes

- Conclure sur la vitesse du corps (Nc) seule : capteur bruité, faible corrélation avec la RUL.
- Ignorer la marge d'erreur du modèle : une RUL estimée à 25 cycles peut correspondre à une RUL
  réelle de 10 cycles.
- Appliquer le modèle FD001 à un moteur exploité en conditions variables (FD002, FD004) :
  hors domaine de validité.
