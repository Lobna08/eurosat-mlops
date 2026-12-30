# Seed 42 / seed 43 (dégel partiel, split fixe)

Meilleur epoch de validation ; test : 4 050 images. Seule la seed d'entraînement change (tête, ordre des batchs,
augmentation) ; le split reste celui de la seed 42.

| Modèle | Seed | Best epoch / arrêt | F1 macro val | Accuracy val | F1 macro test | Accuracy test | Erreurs test |
|---|---|---|---|---|---|---|---|
| ResNet50 | 42 | 7 / 10 | 0,9772 | 0,9785 | 0,9727 | 0,9736 | 107 |
| ResNet50 | 43 | 4 / 7 | 0,9749 | 0,9761 | 0,9734 | 0,9743 | 104 |
| ViT-B/16 | 42 | 8 / 11 | 0,9780 | 0,9795 | 0,9776 | 0,9783 | 88 |
| ViT-B/16 | 43 | 9 / 12 | 0,9773 | 0,9783 | 0,9763 | 0,9770 | 93 |

McNemar exact bilatéral, ViT-B/16 vs ResNet50 (sans correction) :

| Seed | ViT seul correct | ResNet50 seul correct | p |
|---|---|---|---|
| 42 | 69 | 50 | 0,0985 |
| 43 | 70 | 59 | 0,3787 |

Sources : seed 42 = `metrics/<config>/` (accuracy val : `train_history.csv`) ; seed 43 = `metrics/seeds/<config>_seed43/`,
runs MLflow `f6b1ac596fa6485dafe32caf4a182863` (ResNet50) et `2b76826a904d48b99f6758cc6675bf31` (ViT-B/16), expérience
`EuroSAT-Seeds`. Script : `src/models/train_seed.py`. Poids : `experiments/seeds/*.pt.dvc`.
