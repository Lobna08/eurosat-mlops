# Recherche d'hyperparamètres (dégel partiel, split fixe)

F1 macro de validation (4 051 images) au meilleur epoch. Écarts en points, calculés sur les valeurs non arrondies, par
rapport à la référence de la même seed. Aucun choix n'a utilisé le test.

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

## Test final des réglages retenus

Le choix des réglages était figé (commit `d075c6b`) avant cette mesure. Chaque fichier de poids a été évalué une seule fois
(4 050 images). **Ce test n'est pas vierge** : il avait déjà servi à évaluer les modèles de référence.

| Modèle | Seed | F1 macro test, référence → réglé | Écart (points) | Accuracy test, référence → réglé | Erreurs, référence → réglé |
|---|---|---|---|---|---|
| ResNet50 (3e-5) | 42 | 0,9727 → 0,9803 | +0,75 | 0,9736 → 0,9807 | 107 → 78 |
| ResNet50 (3e-5) | 43 | 0,9734 → 0,9783 | +0,48 | 0,9743 → 0,9788 | 104 → 86 |
| ViT-B/16 (1e-5 + warm-up/cosine) | 42 | 0,9776 → 0,9788 | +0,12 | 0,9783 → 0,9795 | 88 → 83 |
| ViT-B/16 (1e-5 + warm-up/cosine) | 43 | 0,9763 → 0,9788 | +0,26 | 0,9770 → 0,9795 | 93 → 83 |

McNemar exact bilatéral, correction de Bonferroni pour 6 tests, seuil de 5 % :

| Seed | A | B | A seul correct | B seul correct | p | p corrigée | Significatif |
|---|---|---|---|---|---|---|---|
| 42 | ViT réglé | ResNet50 réglé | 45 | 50 | 0,6817 | 1,0000 | non |
| 42 | ViT réglé | ViT référence | 21 | 16 | 0,5114 | 1,0000 | non |
| 42 | ResNet50 réglé | ResNet50 référence | 47 | 18 | 0,0004 | 0,0025 | **oui** |
| 43 | ViT réglé | ResNet50 réglé | 51 | 48 | 0,8408 | 1,0000 | non |
| 43 | ViT réglé | ViT référence | 27 | 17 | 0,1742 | 1,0000 | non |
| 43 | ResNet50 réglé | ResNet50 référence | 51 | 33 | 0,0630 | 0,3778 | non |

- **ViT réglé / ResNet50 réglé : aucune différence significative**, et l'ordre change avec la seed (ResNet50 fait moins
  d'erreurs avec la seed 42, le ViT avec la seed 43).
- **ResNet50 réglé / référence :** gain significatif avec la seed 42, pas avec la seed 43 après correction. Le sens est le même
  sur les deux seeds.
- **ViT réglé / référence :** gain non significatif sur les deux seeds.

## Sources

Test final : `test/` (run MLflow `ae994f5b1a724cf08f248a6a31b4e7da`). Validation : `seed42/` et `seed43/` (`results.json` et `train_history.csv` de chaque run, `decision.json`,
`confirmation.json`) ; références : `metrics/<config>/` (seed 42) et `metrics/seeds/<config>_seed43/` (seed 43). Runs
MLflow : expérience `EuroSAT-Tuning`, `run_id` dans chaque `results.json`. Scripts : `src/models/tune.py`,
`experiments/tuning/confirm_seed43.py` et `experiments/tuning/final_test.py`. Poids des réglages retenus : `experiments/tuning/*.pt.dvc`.
