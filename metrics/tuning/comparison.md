# Recherche d'hyperparamètres (dégel partiel, split fixe, validation uniquement)

F1 macro de validation (4 051 images) au meilleur epoch. Écarts en points, calculés sur les valeurs non arrondies, par
rapport à la référence de la même seed. Le test n'a pas été lu.

| Modèle | Essai | Seed | F1 macro val | Écart avec la référence (points) | Best epoch / arrêt |
|---|---|---|---|---|---|
| ResNet50 | référence (1e-5) | 42 | 0,9772 | – | 7 / 10 |
| ResNet50 | 3e-6 | 42 | 0,9751 | −0,21 | 11 / 14 |
| **ResNet50** | **3e-5** | 42 | **0,9826** | **+0,54** | 12 / 15 |
| ResNet50 | 3e-5 + warm-up/cosine | 42 | 0,9824 | +0,51 | 7 / 10 |
| ViT-B/16 | référence (1e-5) | 42 | 0,9780 | – | 8 / 11 |
| ViT-B/16 | 3e-6 | 42 | 0,9747 | −0,34 | 6 / 9 |
| ViT-B/16 | 3e-5 | 42 | 0,9771 | −0,09 | 4 / 7 |
| **ViT-B/16** | **1e-5 + warm-up/cosine** | 42 | **0,9811** | **+0,30** | 12 / 15 |
| ResNet50 | référence (1e-5) | 43 | 0,9749 | – | 4 / 7 |
| **ResNet50** | **3e-5** | 43 | **0,9815** | **+0,66** | 6 / 9 |
| ViT-B/16 | référence (1e-5) | 43 | 0,9773 | – | 9 / 12 |
| **ViT-B/16** | **1e-5 + warm-up/cosine** | 43 | **0,9794** | **+0,21** | 10 / 13 |

Confirmation (règle : gain positif sur les deux seeds et moyenne supérieure à 0,23 point) :

| Modèle | Réglage retenu | Gain seed 42 | Gain seed 43 | Gain moyen | Décision |
|---|---|---|---|---|---|
| ResNet50 | 3e-5, sans scheduler | +0,54 | +0,66 | +0,60 | confirmé |
| ViT-B/16 | 1e-5 + warm-up/cosine | +0,30 | +0,21 | +0,26 | confirmé, de justesse |

Sources : `seed42/` et `seed43/` (`results.json` et `train_history.csv` de chaque run, `decision.json`,
`confirmation.json`) ; références : `metrics/<config>/` (seed 42) et `metrics/seeds/<config>_seed43/` (seed 43). Runs
MLflow : expérience `EuroSAT-Tuning`, `run_id` dans chaque `results.json`. Scripts : `src/models/tune.py` et
`experiments/tuning/confirm_seed43.py`. Poids des réglages retenus : `experiments/tuning/*.pt.dvc`.
