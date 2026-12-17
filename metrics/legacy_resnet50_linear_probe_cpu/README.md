# Résultats historiques (ancien protocole)

ResNet50 ImageNet gelé + couche linéaire, entraîné sur l'ancien CPU 2 cœurs, **sans augmentation**
(features pré-calculées une seule fois), Adam, 30 epochs sans early stopping, run MLflow
`3c0522e9491d4c19a541fb702346b18f` (base MLflow de l'ancienne machine, non conservée).

Ces fichiers ne sont plus produits par le pipeline. Ils ne sont **pas comparables** aux
4 configurations du protocole actuel (augmentation D4, AdamW, early stopping, MPS) :
ils sont gardés uniquement comme trace historique.
