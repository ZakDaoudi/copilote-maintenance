---
titre: Manuel de maintenance TF-100 — Capteurs et symptômes de dégradation
statut: DOCUMENT FICTIF rédigé pour le projet « Copilote de maintenance » (démonstration)
---

> **Document fictif.** Ce manuel a été rédigé pour un projet de démonstration. Le turboréacteur
> « TF-100 » n'existe pas : il sert de support aux données simulées NASA C-MAPSS. Les valeurs
> « sain » et « fin de vie » ci-dessous sont des moyennes mesurées sur le jeu FD001
> (moteurs à plus de 150 cycles de la panne, et à 10 cycles ou moins de la panne).
> Ne pas utiliser pour une intervention réelle.

# Capteurs du TF-100 et symptômes de dégradation

Le TF-100 est un turboréacteur double flux à deux arbres. La surveillance repose sur 21 capteurs.
Sept d'entre eux sont constants en régime de croisière au niveau de la mer et ne portent aucune
information de santé (T2, P2, P15, epr, farB, Nf_dmd, PCNfR_dmd). Les 14 capteurs ci-dessous
sont utilisés pour le diagnostic.

## Températures

### T24 — température en sortie du compresseur basse pression (capteur s2)
- Unité : °R (degrés Rankine). Valeur saine : environ 642,4. Fin de vie : environ 643,6.
- Symptôme : **hausse progressive** (+3 écarts-types en fin de vie).
- Interprétation : un compresseur moins efficace chauffe davantage l'air pour un même taux de
  compression.

### T30 — température en sortie du compresseur haute pression (capteur s3)
- Valeur saine : environ 1586,9 °R. Fin de vie : environ 1601,3 °R.
- Symptôme : **hausse** (+3 écarts-types). C'est un indicateur direct de la perte de rendement du
  compresseur haute pression (HPC).

### T50 — température en sortie de la turbine basse pression (capteur s4)
- Valeur saine : environ 1402,7 °R. Fin de vie : environ 1427,1 °R.
- Symptôme : **forte hausse** (+4,2 écarts-types), l'un des signaux les plus nets.
- Interprétation : le moteur consomme plus d'énergie pour fournir la même poussée ; les gaz
  sortent plus chauds. Une T50 élevée réduit la marge de température avant les limites
  d'exploitation.

## Pressions

### P30 — pression totale en sortie du compresseur haute pression (capteur s7)
- Unité : psia. Valeur saine : environ 554,0. Fin de vie : environ 551,6.
- Symptôme : **baisse** (-3,8 écarts-types). Le compresseur dégradé ne parvient plus à atteindre
  la pression de refoulement nominale.

### Ps30 — pression statique en sortie du compresseur haute pression (capteur s11)
- Valeur saine : environ 47,35 psia. Fin de vie : environ 48,09 psia.
- Symptôme : **hausse** (+4,3 écarts-types). C'est le capteur le plus corrélé à la durée de vie
  restante sur FD001 (corrélation -0,70 avec la RUL).

## Vitesses de rotation

### Nf — vitesse physique du fan (capteur s8) et NRf — vitesse corrigée du fan (capteur s13)
- Unité : tr/min. Valeur saine : environ 2388,06. Fin de vie : environ 2388,22.
- Symptôme : **légère hausse** (+3 écarts-types). Les deux mesures évoluent de façon quasi
  identique ; une divergence entre s8 et s13 doit faire suspecter un défaut de capteur.

### Nc — vitesse physique du corps (capteur s9) et NRc — vitesse corrigée du corps (capteur s14)
- Valeurs saines : environ 9057 (s9) et 8138 (s14) tr/min. Fin de vie : environ 9095 et 8165.
- Symptôme : **hausse** (+4,6 et +3,4 écarts-types). La régulation accélère le corps haute
  pression pour compenser la perte de rendement.
- Attention : ces deux capteurs sont plus bruités ; leur corrélation avec la RUL est plus faible
  (-0,39 et -0,31). Ne jamais conclure sur Nc seul.

## Débits et rapports

### phi — rapport débit carburant / Ps30 (capteur s12)
- Valeur saine : environ 521,9. Fin de vie : environ 520,0.
- Symptôme : **baisse** (-3,9 écarts-types).

### BPR — taux de dilution (capteur s15)
- Valeur saine : environ 8,42. Fin de vie : environ 8,51.
- Symptôme : **hausse** (+3,7 écarts-types).

### htBleed — enthalpie de prélèvement (capteur s17)
- Valeur saine : environ 392. Fin de vie : environ 396.
- Symptôme : **hausse** (+3,3 écarts-types). Valeur entière, varie par paliers.

### W31 — débit de refroidissement turbine haute pression (capteur s20)
- Unité : lbm/s. Valeur saine : environ 38,93. Fin de vie : environ 38,48.
- Symptôme : **baisse** (-3,5 écarts-types).

### W32 — débit de refroidissement turbine basse pression (capteur s21)
- Valeur saine : environ 23,36 lbm/s. Fin de vie : environ 23,09 lbm/s.
- Symptôme : **baisse** (-3,5 écarts-types).

## Lecture d'ensemble

La signature typique d'une dégradation du compresseur haute pression combine :
**hausse de T24, T30, T50, Ps30, BPR et htBleed**, **baisse de P30, phi, W31 et W32**,
et **accélération du corps (Nc)**. Un seul capteur hors tendance, sans les autres, évoque plutôt
un défaut de mesure qu'une dégradation mécanique (voir le guide de diagnostic, section
« Défaut de capteur »).
