# Détail des expériences et des choix techniques

Ce document complète le [README](../README.md) : tous les essais, les tests statistiques, les règles de décision et le détail
technique. Bibliothèques principales : torch 2.15.0, torchvision 0.29.2, ONNX 1.23.2, ONNX Runtime 1.32.0, scikit-learn 1.9.1,
MLflow 2.22.5, DVC 3.67.1 (toutes figées dans `poetry.lock`).

- [Choix techniques](#choix-techniques)
- [Installation pour le développement](#installation-pour-le-développement)
- [Données (DVC)](#données-dvc)
- [Pipeline et protocole](#pipeline-et-protocole)
- [Résultats des 4 configurations](#résultats-des-4-configurations)
- [Effet de la seed](#effet-de-la-seed)
- [Recherche d'hyperparamètres](#recherche-dhyperparamètres)
- [Test final des réglages retenus](#test-final-des-réglages-retenus)
- [Analyse d'erreurs](#analyse-derreurs)
- [Export ONNX et quantification](#export-onnx-et-quantification)
- [Latence FP32 et INT8](#latence-fp32-et-int8)
- [Temps d'entraînement par epoch](#temps-dentraînement-par-epoch)
- [API](#api)
- [Docker](#docker)
- [Stratégie de déploiement](#stratégie-de-déploiement)
- [Frontend](#frontend)
- [Suivi avec MLflow](#suivi-avec-mlflow)
- [Orchestration et drift](#orchestration-et-drift)
- [Qualité du code](#qualité-du-code)
- [Structure du dépôt](#structure-du-dépôt)

## Choix techniques

- **Python 3.11 + Poetry** (`.venv` dans le projet, `poetry.lock`) : convention des TPs, qui acceptent Python 3.10 à 3.13.
- **Entraînement sur GPU (backend MPS), inférence CPU** : détection du device dans l'ordre mps → cuda → cpu ; PyTorch vient de PyPI pour l'entraînement, des wheels `pytorch-cpu` sur Linux (CI, Docker). L'API sert un modèle ONNX via ONNX Runtime CPU.
- **CNN vs Transformer** : ResNet50 et ViT-B/16 pré-entraînés ImageNet, comparés dans les mêmes conditions (linear probe et dégel partiel du dernier quart).
- **Modèle servi** : le ViT-B/16, parce que le projet porte sur l'axe 4 (Vision Transformers) et pour sa carte d'attention. Les écarts de F1 avec le ResNet50 ne sont pas significatifs. L'application affiche la classe, les probabilités, les temps de réponse et la carte.
- **Anti-fuite** : split stratifié 70/15/15 (seed 42) avant toute transformation, normalisation ImageNet, sélection sur la validation, test lu uniquement par `evaluate`, arrêt du pipeline si une image est présente dans deux partitions.
- **Limite du découpage** : les images EuroSAT sont des tuiles découpées dans des scènes plus grandes. Avec un découpage aléatoire, des tuiles voisines peuvent se retrouver à la fois dans l'entraînement et dans le test, ce qui peut rendre le score optimiste. Cet effet n'a pas été mesuré.

## Installation pour le développement

Prérequis : Python 3.11, Poetry ≥ 2, Git. Ne pas utiliser le Python système : toujours passer par `poetry run` ou `.venv/bin/python`.

```zsh
poetry config virtualenvs.in-project true --local
poetry env use python3.11
poetry install
poetry run python -c "import torch; print(torch.backends.mps.is_available())"  # GPU compatible MPS : True
```

## Données (DVC)

```zsh
poetry run dvc pull                     # remote par défaut myremote (stockage local, non partagé)
poetry run dvc pull -r b2               # ou depuis Backblaze B2 (voir ci-dessous)
# ou, depuis zéro :
poetry run python -m src.data.download  # télécharge EuroSAT RGB dans data/raw/EuroSAT_RGB
```

### Remote Backblaze B2 (`b2`)

Le remote `b2` (S3-compatible) est déclaré dans `.dvc/config` (URL `s3://eurosat-dvc-lobna` et endpoint `https://s3.eu-central-003.backblazeb2.com`), ce qui n'a rien de secret. Les clés vont dans `.dvc/config.local`, qui est ignoré par Git :

```zsh
read -s "B2_KEY_ID?keyID B2 : " && echo
read -s "B2_APP_KEY?applicationKey B2 : " && echo
poetry run dvc remote modify --local b2 access_key_id "$B2_KEY_ID"
poetry run dvc remote modify --local b2 secret_access_key "$B2_APP_KEY"
unset B2_KEY_ID B2_APP_KEY
```

**Contournement des sommes de contrôle (obligatoire).** Depuis boto3 1.36, le client S3 ajoute par défaut des sommes de contrôle d'intégrité (CRC) que B2 ne prend pas en charge, et les envois échouent. On force le client à ne les utiliser que si l'opération l'exige. Ces deux lignes sont à mettre dans le profil du shell (nécessaires pour `dvc push` ; `dvc pull` a été testé sans) :

```zsh
export AWS_REQUEST_CHECKSUM_CALCULATION=when_required
export AWS_RESPONSE_CHECKSUM_VALIDATION=when_required
```

**Astuce de parallélisme (`-j`) :**

```zsh
poetry run dvc push -r b2 -j 1  train export  # gros fichiers (model.pt, .onnx) : un envoi à la fois
poetry run dvc push -r b2 -j 16 data/raw.dvc  # données (27 000 petites images) : 16 envois en parallèle
poetry run dvc status -c -r b2            # vérification : "Cache and remote 'b2' are in sync."
```

## Pipeline et protocole

```bash
poetry run dvc repro        # prepare -> train / evaluate / export (x4) -> compare
poetry run dvc dag          # graphe du pipeline
poetry run dvc metrics show # metrics/<config>/scores.json, export.json, comparison.json
```

Toujours passer par `poetry run` : les stages appellent `python src/...py`, qui doit être le Python du `.venv`
(où `src/` est installé en package éditable).

**4 configurations** (`params.yaml`, section `grid`, stages DVC en `matrix`) : ResNet50 et ViT-B/16 pré-entraînés
ImageNet, chacun en *linear probe* (backbone gelé) et en *dégel partiel* du dernier quart (ResNet50 : `layer4` + `fc` ;
ViT-B/16 : blocs 10-12 + norme finale + tête).

Protocole commun (`params.yaml`, section `train`) : split stratifié 70/15/15 (seed 42, test isolé), normalisation
ImageNet, augmentation D4 (flips + rotations de 90°) en train seulement, AdamW (LR tête 1e-3, LR backbone 1e-5,
weight decay 1e-4, sans scheduler), batch 32, `max_epochs` commun (15) et early stopping de même patience (3) sur le
F1 macro de **validation**. `best_epoch` et `stopped_epoch` sont loggés dans MLflow.

Ordre des stages, par configuration :
- `prepare` : split stratifié, contrôle des doublons (une seule fois) ;
- `train@<arch>-<strategy>` : entraînement sur MPS, run MLflow (params, courbes, temps/epoch, mémoire MPS, modèle) ;
- `evaluate@...` : métriques sur le test isolé, prédictions par image, matrice de confusion, puis nouvelle version
  du modèle `EuroSAT-Classifier` en **Staging** ;
- `export@...` : ONNX FP32 + INT8 dynamique, équivalence avec PyTorch, F1 test et latence CPU ; INT8 retenu
  seulement si perte de F1 macro < 1 point et gain de latence ≥ 10 % (sinon FP32) ;
- `compare` : tableau des 4 configurations, sélection du meilleur modèle **sur la validation**, prédictions test
  consolidées, tests de McNemar entre configurations (`metrics/comparison.json`).

### Promotion d'un modèle

La promotion en **Production** n'est pas automatique : c'est une décision humaine, après lecture de
`metrics/comparison.json`.

```bash
poetry run python src/models/promote.py            # simulation
poetry run python src/models/promote.py --confirm  # transition -> Production
```

## Résultats des 4 configurations

Protocole commun décrit plus haut (split stratifié, seed 42, un seul entraînement par configuration). Scores des modèles
PyTorch, avant export ONNX. La sélection se fait sur la F1 macro de **validation** ; le test (4 050 images) reste isolé.

| Configuration | F1 macro val | F1 macro test | Accuracy test | Best epoch | Paramètres entraînables |
|---|---|---|---|---|---|
| ResNet50 linear probe | 0,9633 | 0,9681 | 0,9691 | 10 | 20 490 |
| ResNet50 partial | 0,9772 | 0,9727 | 0,9736 | 7 | 14 985 226 |
| ViT-B/16 linear probe | 0,9675 | 0,9659 | 0,9674 | 9 | 7 690 |
| **ViT-B/16 partial** | 0,9780 | 0,9776 | 0,9783 | 8 | 21 272 842 |

En gras : la configuration sélectionnée. Sources : `metrics/comparison.json` ; les paramètres entraînables, absents de
`metrics/`, viennent du paramètre `params_trainable` des runs MLflow.

**Tests de McNemar** (exacts, bilatéraux, sur les mêmes 4 050 images du test ; correction de Bonferroni pour 6 paires,
seuil de 5 %) :

| A | B | A seul correct | B seul correct | p | p corrigée | Significatif |
|---|---|---|---|---|---|---|
| ResNet50 linear probe | ResNet50 partial | 51 | 69 | 0,1203 | 0,7220 | non |
| ResNet50 linear probe | ViT-B/16 linear probe | 87 | 80 | 0,6426 | 1,0000 | non |
| ResNet50 linear probe | ViT-B/16 partial | 51 | 88 | 0,0021 | 0,0129 | oui |
| ResNet50 partial | ViT-B/16 linear probe | 92 | 67 | 0,0567 | 0,3399 | non |
| ResNet50 partial | ViT-B/16 partial | 50 | 69 | 0,0985 | 0,5911 | non |
| ViT-B/16 linear probe | ViT-B/16 partial | 20 | 64 | 1,6 × 10⁻⁶ | 9,5 × 10⁻⁶ | oui |

**ViT-B/16 partial vs ResNet50 partial : la différence n'est pas significative** (p = 0,0985 ; 0,5911 après
correction). Le ViT partial a les meilleurs scores, mais ces données ne permettent pas de conclure qu'il est supérieur au
ResNet50 partial. Il est en revanche significativement meilleur que les deux linear probes.

Résultats historiques de l'ancien protocole (ResNet50 linear probe sans augmentation, autre CPU) :
`metrics/legacy_resnet50_linear_probe_cpu/`. Ils ne sont pas comparables au protocole actuel.

## Effet de la seed

ResNet50 partial et ViT-B/16 partial ont été réentraînés avec la seed 43 (`src/models/train_seed.py`, hors pipeline DVC).
Le split reste fixe : seuls changent l'initialisation de la tête, l'ordre des batchs et l'augmentation.

| Configuration | F1 macro val (seed 42 / 43) | F1 macro test (seed 42 / 43) |
|---|---|---|
| ResNet50 partial | 0,9772 / 0,9749 | 0,9727 / 0,9734 |
| ViT-B/16 partial | 0,9780 / 0,9773 | 0,9776 / 0,9763 |

Le classement est le même avec les deux seeds, mais **l'écart ViT / ResNet50 reste non significatif** (McNemar, sans
correction : p = 0,0985 avec la seed 42, p = 0,3787 avec la seed 43). **Deux seeds n'estiment pas une variance** : ce contrôle donne
un ordre de grandeur, pas un intervalle de confiance. Détail : `metrics/seeds/comparison.md` ; poids :
`experiments/seeds/` (DVC). Le modèle servi ne change pas.

## Recherche d'hyperparamètres

Recherche hors pipeline DVC (`src/models/tune.py`), sur ResNet50 partial et ViT-B/16 partial, avec le même budget pour les
deux (15 epochs au plus, patience 3). Tous les choix se font sur la **validation** ; le test n'est lu qu'à la fin, une fois les
réglages figés.

**Grille.** Phase A : `lr_backbone` à 3e-6 et 3e-5, la référence étant le run existant à 1e-5. Phase B : meilleur
`lr_backbone` de la phase A, avec un warm-up linéaire d'1 epoch puis un cosine decay jusqu'à l'epoch 15.

**Règle, fixée avant les calculs.** Avec la seed 42, on garde la référence si le gain de F1 macro val est inférieur à
0,23 point (écart maximal observé entre les seeds 42 et 43). Le réglage retenu est ensuite relancé avec la seed 43 et comparé à la
référence de la même seed : le gain est confirmé s'il est positif sur les deux seeds et si sa moyenne dépasse 0,23 point.

Tous les essais (en gras : les réglages retenus) :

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

Confirmation (gains en points de F1 macro val) :

| Modèle | Réglage retenu | Gain seed 42 | Gain seed 43 | Gain moyen | Décision |
|---|---|---|---|---|---|
| ResNet50 | 3e-5, sans scheduler | +0,54 | +0,66 | +0,60 | confirmé |
| ViT-B/16 | 1e-5 + warm-up/cosine | +0,30 | +0,21 | +0,26 | confirmé, de justesse |

**Limites :**
- **deux seeds** n'estiment pas une variance ;
- **même validation** pour choisir les réglages et mesurer leur gain : les gains sont probablement optimistes, surtout ceux
  de la seed 42, qui a servi au choix. Pour le ViT, le gain de la seed 43 seule (0,21 point) est sous le seuil ;
- **ResNet50 est au bord de la grille** : 3e-5 est la plus grande valeur testée, l'optimum peut être au-delà ;
- avec ces réglages, ResNet50 a une F1 val un peu plus haute que le ViT sur les deux seeds (0,15 et 0,21 point), un écart
  inférieur à 0,23 point : on ne peut pas en conclure qu'il est meilleur ;
- **le modèle servi reste la v4**, entraînée avec les réglages de référence.

Détail : `metrics/tuning/comparison.md` ; poids des réglages retenus (seeds 42 et 43) : `experiments/tuning/` (DVC).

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

**Comparaison avec l'article d'EuroSAT** ([Helber et al.](https://arxiv.org/abs/1709.00029)) : il annonce 98,57 % d'accuracy avec
un ResNet-50 en RGB. Le ResNet50 réglé obtient ici 98,07 % (seed 42) et 97,88 % (seed 43). Les protocoles diffèrent : l'article
sépare les données en 80/20 et réentraîne tout le réseau, alors que ce projet utilise 70 % des images pour l'entraînement et
réentraîne seulement le dernier quart. Ce n'est donc qu'un repère.

Script : `experiments/tuning/final_test.py` ; scores, prédictions par image et tests : `metrics/tuning/test/`.

## Analyse d'erreurs

Prédictions utilisées : test final des réglages retenus (`metrics/tuning/test/`), seeds 42 et 43 additionnées, soit 8 100
prédictions par modèle. Une confusion compte dans les deux sens.

| Classes confondues | ResNet50 | ViT-B/16 |
|---|---|---|
| AnnualCrop / PermanentCrop | 31 | 28 |
| HerbaceousVegetation / PermanentCrop | 25 | 21 |
| Highway / River | 18 | 17 |
| HerbaceousVegetation / Pasture | 14 | 15 |
| Industrial / Residential | 14 | 5 |
| AnnualCrop / Pasture | 7 | 11 |
| AnnualCrop / River | 6 | 6 |
| Forest / HerbaceousVegetation | 8 | 4 |
| AnnualCrop / SeaLake | 3 | 9 |
| Pasture / River | 4 | 6 |
| AnnualCrop / Highway | 5 | 4 |
| Highway / Industrial | 2 | 6 |
| Forest / Pasture | 3 | 4 |
| Pasture / PermanentCrop | 5 | 2 |
| River / SeaLake | 2 | 4 |
| AnnualCrop / HerbaceousVegetation | 3 | 2 |
| HerbaceousVegetation / SeaLake | 2 | 2 |
| HerbaceousVegetation / River | 1 | 3 |
| Pasture / SeaLake | 1 | 3 |
| Forest / River | 3 | 0 |
| Highway / PermanentCrop | 1 | 2 |
| Highway / Residential | 0 | 3 |
| Forest / Highway | 2 | 0 |
| HerbaceousVegetation / Highway | 2 | 0 |
| Forest / SeaLake | 1 | 1 |
| Highway / Pasture | 0 | 2 |
| PermanentCrop / River | 0 | 2 |
| PermanentCrop / Residential | 0 | 2 |
| HerbaceousVegetation / Residential | 1 | 0 |
| Residential / River | 0 | 1 |
| Industrial / River | 0 | 1 |
| Total | 164 | 166 |

Les quatre premières paires regroupent 169 des 330 erreurs, soit environ la moitié, pour les deux modèles réunis. Le ResNet50
confond plus souvent les zones industrielles et résidentielles (14 erreurs contre 5). Le ViT rate plus d'images « Route /
autoroute », et le ResNet50 plus de rivières. Ces écarts portent sur peu d'images.

Erreurs par classe réelle (seed 42 / seed 43) :

| Classe | Images | ResNet50 | ViT-B/16 |
|---|---|---|---|
| AnnualCrop | 450 | 16 / 14 | 17 / 18 |
| Forest | 450 | 5 / 4 | 3 / 5 |
| HerbaceousVegetation | 450 | 14 / 9 | 9 / 10 |
| Highway | 375 | 2 / 7 | 9 / 9 |
| Industrial | 375 | 2 / 1 | 2 / 5 |
| Pasture | 300 | 8 / 4 | 9 / 4 |
| PermanentCrop | 375 | 11 / 20 | 16 / 16 |
| Residential | 450 | 5 / 7 | 4 / 3 |
| River | 375 | 12 / 15 | 8 / 8 |
| SeaLake | 450 | 3 / 5 | 6 / 5 |

28 images du test sont mal classées par les quatre modèles (2 architectures × 2 seeds). Pour 24 d'entre elles, les quatre
modèles donnent la même mauvaise classe.

Choix des six images de la première figure du README, parmi ces 28 :

1. garder les 24 images pour lesquelles les quatre modèles donnent la même mauvaise classe, pour n'avoir qu'une prédiction à
   afficher par image ;
2. les trier par chemin de fichier ;
3. en tirer six au hasard (`pandas.Series.sample`, `random_state=42`), sans équilibrer les classes.

Le tirage donne `Pasture_1481`, `PermanentCrop_982`, `AnnualCrop_1613`, `River_1366`, `PermanentCrop_477` et
`PermanentCrop_149`. Les 4 images écartées à l'étape 1 sont aussi ratées par les quatre modèles, mais avec des classes prédites
différentes. Script : `experiments/error_analysis/plot_errors.py`.

### Exemples avec Grad-CAM et Attention Rollout

Deuxième figure du README : modèles réglés, seed 42. Règle de choix, écrite et commitée avant la première exécution du script :

1. trois groupes d'images du test : ratées par les deux modèles (33), par le ViT-B/16 seul (50), par le ResNet50 seul (45) ;
2. dans chaque groupe, tri par chemin puis tirage de deux images au hasard (`random_state=42`).

Il n'y a aucun autre filtre et un seul tirage. Prédictions et confiances du test final :

| Image | Vraie classe | ResNet50 | ViT-B/16 |
|---|---|---|---|
| `River_867` | River | AnnualCrop (81,6 %) | AnnualCrop (97,6 %) |
| `Pasture_1750` | Pasture | HerbaceousVegetation (93,8 %) | HerbaceousVegetation (86,1 %) |
| `HerbaceousVegetation_2359` | HerbaceousVegetation | HerbaceousVegetation (99,6 %) | Pasture (85,7 %) |
| `PermanentCrop_536` | PermanentCrop | PermanentCrop (99,0 %) | HerbaceousVegetation (71,3 %) |
| `River_2216` | River | Pasture (54,9 %) | River (89,5 %) |
| `Pasture_1385` | Pasture | AnnualCrop (65,0 %) | Pasture (92,4 %) |

Lecture de ces exemples :
- fait : sur `River_867`, les deux modèles prennent une rivière pour des cultures annuelles, et leurs cartes sont plus fortes sur
  les champs que sur l'eau ;
- fait : quand un seul modèle se trompe, sa confiance va ici de 55 à 86 %, contre 82 à 98 % quand les deux se trompent ;
- hypothèse : le décor pèse parfois plus que l'objet lui-même, mais six images et des cartes ne suffisent pas à le prouver.

La Grad-CAM du ResNet50 (`layer4`) est calculée pour la classe prédite. L'Attention Rollout du ViT ne dépend pas de la classe.
Les couleurs sont relatives à chaque carte : deux cartes ne se comparent pas en intensité. Le script vérifie que les poids
redonnent les classes du test final. Script : `experiments/error_analysis/plot_xai_examples.py`.

## Export ONNX et quantification

Le stage `export` échoue si le modèle ONNX FP32 n'est pas équivalent au modèle PyTorch (CPU), vérifié sur **tout le
test** (4 050 images, mêmes tenseurs d'entrée) :
- logits, élément par élément, au sens de `np.allclose` (référence PyTorch) :
  `|onnx − torch| ≤ atol + rtol·|torch|`, avec `atol = rtol = 1e-4` ;
- 100 % d'accord de classe prédite, et F1 macro ONNX = F1 macro PyTorch ;
- sortie XAI (features ResNet / attentions ViT) à `1e-4` près, relativement à son maximum.

Ce critère remplace une tolérance **absolue seule** (`max |Δlogit| ≤ 1e-4`) vérifiée sur 100 images, qui
faisait échouer `export@vit_b_16-partial`. Une tolérance absolue ignore l'échelle des logits (jusqu'à ~36 en valeur
absolue ici) alors que l'erreur d'arrondi float32 (ordre des opérations différent entre PyTorch et ONNX Runtime) est
proportionnelle à cette échelle. Mesuré sur tout le test : l'écart absolu maximal atteint 1,4-1,5e-4 pour 3
configurations sur 4 (ResNet50 partiel, ViT-B/16 linear probe et partiel), sans **aucune** prédiction différente ;
le rapport `|Δ| / (atol + rtol·|ref|)` reste ≤ 0,81. `atol + rtol·|ref|` est la forme standard (`np.allclose`,
`torch.testing.assert_close`) ; les conditions sur les classes et le F1 garantissent ce qui compte pour l'API.
L'accord avec les prédictions du stage `evaluate` (PyTorch sur MPS) est rapporté à titre informatif.

Quantification **dynamique** INT8 (ONNX Runtime, pas de quantification statique) :
- `model_int8.onnx` : tous les opérateurs supportés (pour ResNet50, les convolutions deviennent des `ConvInteger`) ;
- `model_int8_matmul.onnx` (ResNet50 seulement) : `op_types_to_quantize=["MatMul", "Gemm"]`, convolutions en FP32.

Chaque variante passe la même règle ; le format retenu (`retained_format` dans `export.json`) est la variante
acceptée la plus rapide, ou FP32 si aucune ne l'est.

Mesures du stage `export` sur les modèles de référence (seed 42, F1 macro test en batch 8, latence CPU ARM en batch 1). La taille et
la latence des modèles réglés n'ont pas été mesurées.

| Modèle | F1 macro test | Taille | Latence | Format |
|---|---|---|---|---|
| ResNet50 partial, FP32 | 0,9727 | 94,3 Mo | 13,0 ms | retenu |
| ResNet50 partial, INT8 | 0,8335 | 23,8 Mo | 16,8 ms | refusé |
| ResNet50 partial, INT8 MatMul seulement | 0,9728 | 94,2 Mo | 13,6 ms | refusé |
| ViT-B/16 partial, FP32 | 0,9776 | 343,9 Mo | 41,5 ms | – |
| ViT-B/16 partial, INT8 | 0,9766 | 87,3 Mo | 31,7 ms | retenu |


Les seuils de la règle INT8 (perte de F1 macro < 1 point, gain de latence ≥ 10 %) sont des choix d'ingénierie. Leurs
valeurs ont été fixées avant l'entraînement des 4 configurations ; celle de 10 %, alors notée « à valider »,
a été confirmée sans changement après les premières mesures. Nous avons constaté ensuite que les latences
variaient de 5 à 12 % entre deux sessions de mesure (3 configurations) : 10 % est donc du même ordre que ce
bruit et ne suffirait pas, seul, à garantir un gain réel. Mais le gain mesuré sur les ViT (23,7 à 24,9 % hors Docker)
vaut environ le double du bruit maximal observé. La décision serait la même avec un seuil de 20 %. Elle a d'abord été
prise sur le test ; la validation est un contrôle après coup (batch 1, F1 macro 0.978047 en FP32 et 0.977805 en INT8,
soit 0,024 point de perte).

## Latence FP32 et INT8

Le modèle servi (`vit_b_16_partial`) a été mesuré en batch 1 sur ONNX Runtime 1.32.0 (CPUExecutionProvider, options par défaut). Machine : CPU ARM. Docker Desktop 29.9.3, sans limite par conteneur. Pour Docker, les valeurs données sont les plages min–max de 3 séries de 200 images du test (seed 42, chauffe de 20 inférences par modèle).

| Mesure | FP32 médiane (p95) | INT8 médiane (p95) | Gain INT8 médiane (p95) |
|---|---|---|---|
| Hors Docker, stage `export` (1 image × 50) | 41,5 ms (—) | 31,7 ms (—) | 23,7 % (—) |
| Docker, un modèle par processus | 92,4–99,5 ms (126,1–140,8) | 33,7–40,4 ms (42,7–53,8) | 58,8–63,6 % (61,8–66,1) |
| Docker, FP32 et INT8 alternés dans un processus | 97,0–103,4 ms (114,8–127,0) | 47,5–51,7 ms (60,5–65,1) | 50,0–51,2 % (44,0–49,6) |

Via l'API dans Docker (`POST /predict`, les 4 050 images du test), l'INT8 servi donne la même F1 macro (0.976031) et la même accuracy (0.976790) que hors Docker, sans aucune prédiction changée. La latence d'inférence serveur a une médiane de 29,4 ms (p95 31,3 ms).

La règle INT8 (perte de F1 < 1 pt et gain médian ≥ 10 %) est aussi respectée dans Docker. Ce résultat vaut pour Docker sur CPU ARM, avec la sortie `logits` seule et en batch 1. Limites :
- Le gain de 23,7 % hors Docker (stage `export`) inclut le calcul des sorties d'attention (`session.run(None)`), alors que le benchmark Docker ne calcule que les `logits`. Les deux gains ne sont donc pas directement comparables.
- Le FP32 est bien plus lent dans Docker (92 à 100 ms) que hors Docker (41,5 ms). La cause n'a pas été vérifiée.
- L'INT8 du benchmark (34 à 40 ms, un modèle par processus) dépasse les 29,4 ms mesurés via l'API. Cet écart n'est pas expliqué.
- Avec deux sessions dans le même processus (protocole alterné), l'INT8 ralentit nettement et le FP32 très peu.
- **Rien n'a été mesuré sur x86.**

Scripts : `src/models/measure_container.py` (mesure via l'API) et `src/models/bench_onnx_latency.py` (benchmark exécuté dans l'image `eurosat-api`, avec `--only fp32|int8` pour un modèle par processus). Les métriques sont loggées dans le run MLflow `b1229c57…` sans écraser les métriques existantes : suffixe `_docker` pour la mesure via l'API, `_docker_bench` pour la médiane des 3 séries en processus séparés. Les tags `docker_*` décrivent la plateforme, et tous les JSON sont dans l'artefact `docker_measures/`.

## Temps d'entraînement par epoch

`src/models/benchmark_training.py` re-mesure les temps/epoch avec la même boucle que `train.py` (1 à 3 epochs,
débit stabilisé hors warm-up, epoch 1 rapportée à part), **sans réentraîner** : rien n'est écrit dans `models/`, ni
dans MLflow. Il refuse de tourner sur batterie.

```bash
poetry run python src/models/benchmark_training.py --configs vit_b_16_linear_probe vit_b_16_partial --epochs 2
```

Résultats : `metrics/benchmark_training/<config>.json`.

Mesure sur les 4 configurations, sur secteur, backend PyTorch MPS, 2 epochs. Le temps « stabilisé »
est celui d'**une seule** epoch (la 2e) : pas de variance estimée. Comparaison avec les temps loggés pendant
l'entraînement (`metrics/<config>/train_history.csv`) :

| Config | Entraînement : epoch 1 | Entraînement : moyenne hors epoch 1 | Benchmark : epoch 1 | Benchmark : epoch 2 | Débit train epoch 2 | Mémoire MPS max |
|---|---|---|---|---|---|---|
| ResNet50 linear probe | 125,9 s | 118,9 s (epochs 2-13) | 128,5 s | 114,7 s | 200,3 img/s | 1,22 Go |
| ResNet50 partiel | 169,3 s | 167,3 s (epochs 2-10) | 169,1 s | 152,3 s | 143,7 img/s | 1,23 Go |
| ViT-B/16 linear probe | 388,8 s | 547,5 s (epochs 2-12) ; 392,8 s (epochs 2-8) | 342,8 s | 360,7 s | 64,3 img/s | 1,51 Go |
| ViT-B/16 partiel | 651,6 s | 550,5 s (epochs 2-11) | 567,6 s | 580,7 s | 37,2 img/s | 3,66 Go |

Pendant l'entraînement, le ViT linear probe a été ralenti à partir de l'epoch 9 (jusqu'à 1 060 s/epoch, validation comprise :
la cause, côté machine, n'est pas mesurée) ; ses epochs 2-8 sont la référence stable.

## API

L'API sert le modèle **en Production** dans le Model Registry : `EuroSAT-Classifier` v4 (`vit_b_16_partial`, ViT-B/16 dégel partiel), au format **ONNX INT8** et via ONNX Runtime CPU (sans PyTorch). Elle est décrite par `backend/serving.json` (versionné dans Git), que génère `src/models/serving_manifest.py` à partir de MLflow et des sorties DVC. Ce fichier est à regénérer et à commiter après chaque promotion.

**Contrôle d'intégrité :** au démarrage, l'API compare le MD5 du `.onnx` à `serving_md5`. S'ils diffèrent, elle **refuse de démarrer**. Si le modèle est absent (`models/` non récupéré ou non monté), elle démarre et répond `503`.

```zsh
poetry run dvc pull                                   # models/vit_b_16_partial/onnx/model_int8.onnx
cd backend
../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Swagger : http://127.0.0.1:8000/docs

- `GET /health` : état du service, modèle chargé, MD5 vérifié, version du Registry, GPU disponible (503 si le modèle n'est pas chargé).
- `GET /model/metadata` : version du Registry, stage, `run_id`, artefact servi et son MD5, classes, F1 macro et accuracy du format servi sur le test (stage export en batch 8, et mode servi en batch 1), F1 macro et accuracy de **validation** avec le format mesuré (`validation_metrics` : PyTorch 0,978047 / 0,979511, mesure qui a servi au choix du modèle ; INT8 en batch 1 0,977805 / 0,979264, contrôle fait après coup), latence CPU (batch 1), avec la source et la date des mesures.
- `POST /predict` : image → classe prédite, probabilités des 10 classes, latences serveur en ms (400 si le fichier est vide ou n'est pas une image, 413 au-delà de 10 Mo).
- `POST /predict/visualize` : image → PNG de l'image avec la carte d'attention 14 × 14 superposée (Attention Rollout du ViT). Mêmes erreurs que `/predict`.

**Carte d'attention :** elle est calculée par `backend/app/attention.py` à partir de la sortie `attentions` du modèle INT8 servi. C'est un portage NumPy, sans torch, de `src/utils/attention_rollout.py` ; `tests/test_xai.py` vérifie que les deux donnent la même carte. Sur 50 images du test (5 par classe, seed 42), la corrélation de Pearson par image entre le rollout INT8 et le rollout FP32 a une médiane de 0,9989 et un minimum de 0,9905. Limites :
- la carte montre les zones regardées par le modèle, pas une preuve de son raisonnement : le rollout ignore les MLP et la tête, et ne dépend pas de la classe prédite ;
- les couleurs sont étirées entre le minimum et le maximum de chaque image, donc deux cartes ne se comparent pas entre elles ;
- la carte est lissée (bilinéaire) à l'affichage : sa résolution réelle reste de 14 × 14 patches.

```zsh
curl -X POST http://127.0.0.1:8000/predict -F "file=@data/raw/EuroSAT_RGB/AnnualCrop/AnnualCrop_10.jpg"
```

Image Docker seule (inférence CPU) : `docker build -t eurosat-api backend && docker run -p 8000:8000 -v "$PWD/models:/models:ro" eurosat-api`. Avec le frontend : voir le [README](../README.md).

**Prétraitement :** la référence est `build_transforms(train=False)` (`src/data/dataset.py`, torchvision), utilisée par `evaluate` et `export`. L'API n'embarque pas torch : elle en garde une réimplémentation NumPy/PIL (`backend/app/inference.py`). C'est une duplication assumée, dont l'équivalence est testée de deux façons. D'abord, les tenseurs sont identiques sur les 4 050 images du test (`tests/test_export.py`). Ensuite, de bout en bout, la chaîne de l'API redonne exactement la F1 et l'accuracy du stage `export` (`tests/test_serving.py`).

**Quantification dynamique et taille de batch :** l'INT8 dynamique calcule l'échelle des activations sur tout le batch, donc la prédiction d'une image dépend légèrement des autres images du batch. `/model/metadata` expose donc deux jeux de métriques sur le même test. `test_metrics` vient du stage `export` (batch 8 : F1 macro 0.976552). `served_metrics` correspond au mode servi par l'API, qui prédit image par image (batch 1 : F1 macro 0.976031, accuracy 0.976790 ; 5 images sur 4 050 changent de prédiction). Ces dernières sont mesurées par `src/models/measure_serving.py` avec le code de l'API, puis loggées dans le run MLflow (`test_f1_macro_int8_b1`, `test_accuracy_int8_b1`). La règle INT8 (perte < 1 pt vs FP32 0.977583) reste respectée, ce que vérifie `tests/test_serving.py`.

Après une promotion : `poetry run python src/models/measure_serving.py`, puis `poetry run python src/models/serving_manifest.py`, puis commit de `backend/serving.json`.

## Docker

Le frontend appelle l'API par l'URL relative `/api`, que nginx relaie au service `api` en retirant le préfixe. Le dossier `./models` est monté en lecture seule sur `/models` dans le conteneur `api`. Un autre dossier peut être monté avec la variable `MODEL_HOST_DIR`, par exemple `MODEL_HOST_DIR=/chemin/vers/models docker compose up`.

**Si `dvc pull` n'a pas été fait :** les deux conteneurs démarrent. L'API répond `503` (« Le modèle n'est pas chargé. »), message affiché par l'interface dans l'encadré « Modèle » et à chaque classification. `docker compose ps` montre l'API `unhealthy` après environ 1 min 30 (3 sondes `/health` échouées à 30 s d'intervalle). Faire le `dvc pull`, puis `docker compose restart api`.

**Si le modèle ne correspond pas au MD5 de `backend/serving.json` :** l'API refuse de démarrer. `docker compose logs api` affiche `ModelIntegrityError` avec les deux MD5. Le conteneur est relancé 3 fois au plus (`restart: on-failure:3`), puis reste arrêté ; l'interface affiche « API injoignable ».

**Choix de docker-compose et écarts avec le TP4 :**
- `restart: on-failure:3` pour l'API, au lieu de `unless-stopped` : un modèle non conforme ferait sinon redémarrer l'API en boucle. Le frontend garde `unless-stopped`.
- `depends_on: condition: service_started` et non `service_healthy` : sans modèle, l'API est `unhealthy` ; le frontend doit quand même démarrer pour afficher le 503.
- Modèle monté en volume au lieu de `COPY models/` dans l'image : il est versionné par DVC, jamais par Git.
- Dockerfiles multi-stage (backend : venv puis runtime ; frontend : build Node 26 puis nginx). Le TP4 n'a qu'un seul stage et pas de frontend.
- Pas de clé `version:` (obsolète avec Compose v2) ni de `container_name` fixe.
- Le healthcheck reste `curl -f http://localhost:8000/health`, comme au TP4. curl n'est pas dans `python:3.11-slim` : il est installé par `backend/Dockerfile`.

## Stratégie de déploiement

**Aujourd'hui : remplacement avec redémarrage.** Le modèle est monté en volume et chargé une seule fois, au démarrage de l'API. Changer de modèle consiste à promouvoir une version dans le Registry, regénérer `backend/serving.json`, reconstruire l'image de l'API, puis relancer le conteneur (`docker compose up --build`). Il n'y a qu'une instance de l'API : elle est indisponible pendant le redémarrage, et revenir en arrière demande de refaire la même opération avec l'ancienne version.

**Choix pour la production : Blue/Green. Non implémenté dans ce projet.** Deux instances de l'API tourneraient côte à côte : Blue (version en service) et Green (nouvelle version). Green ne recevrait aucun trafic avant d'avoir passé les contrôles : `/health` avec MD5 vérifié, `/model/metadata` conforme à la version attendue, prédictions sur un lot d'images de référence. nginx basculerait alors tout le trafic de Blue vers Green. Blue resterait démarrée pour un retour arrière immédiat.

| Stratégie | Principe | Pourquoi ce choix ici |
|---|---|---|
| **Blue/Green** (retenue) | bascule de tout le trafic après contrôle | pas de coupure, retour arrière en rebasculant, une seule version répond à la fois ; coût : deux instances en mémoire pendant la bascule |
| Canary | une petite part du trafic va d'abord à la nouvelle version | utile avec beaucoup de trafic et un monitoring par version. Ici, il n'y a ni l'un ni l'autre, et les écarts entre nos modèles (moins d'un point de F1) seraient invisibles sur peu de requêtes sans étiquettes |
| Shadow | la nouvelle version reçoit une copie du trafic, ses réponses ne sont pas renvoyées | double le calcul CPU à chaque requête et mesure seulement les désaccords entre modèles, pas leurs erreurs : les images reçues n'ont pas d'étiquette. La comparaison sur le test isolé répond déjà mieux à cette question |

Limite de Blue/Green : si un défaut échappe aux contrôles, tous les utilisateurs le subissent jusqu'au retour arrière. Avec plus de trafic et un monitoring, un Canary avant la bascule complète deviendrait pertinent.

## Frontend

Interface en français (Tailwind CSS). Deux modes d'entrée : **glisser-déposer** (ou bouton « Choisir une image », utilisable au clavier) et **galerie d'exemples**. Après la prédiction, l'image originale et la carte d'attention renvoyée par l'API sont affichées côte à côte. La webcam est volontairement écartée, **avec l'accord de l'enseignant** (donné à l'oral) : elle n'a pas de sens pour de l'imagerie satellite Sentinel-2. Le frontend appelle toujours l'API via l'URL relative `/api` : en dev, le proxy Vite la relaie vers `127.0.0.1:8000`. La validation des fichiers reste du ressort de l'API (400, 413, 503).

```zsh
# API démarrée au préalable (section API)
cd frontend
npm install          # première fois
npm run dev          # http://localhost:5173
npm run lint         # ESLint, 0 avertissement toléré
```

### Galerie d'exemples

- **Contenu :** 10 images, une par classe, tirées du **split test** par `src/data/make_gallery.py` (`DataFrame.sample(n=1, random_state=42)` par classe). La règle est fixée sans regarder les prédictions : une image mal classée resterait dans la galerie. Le script vérifie par MD5 qu'aucune image n'est dans train ou val. Il écrit les images dans `frontend/public/examples/` et le manifeste (fichier, vraie classe, chemin d'origine, MD5) dans `frontend/src/examples.json`. L'interface affiche la vraie classe à côté de la prédiction.
- **Pourquoi dans Git et pas dans DVC :** ces fichiers font partie du code source du frontend. Ils doivent être présents pour `npm run build` et la construction de l'image Docker, y compris en CI, qui n'a pas accès au remote DVC. Ils sont petits (10 fichiers, **34 537 octets** au total) et ne changent que si le split change. Le dataset complet reste versionné par DVC et n'est jamais dans Git.
- **Licence :** EuroSAT (Helber, Bischke, Dengel, Borth) est distribué sous **licence MIT** par ses auteurs ([GitHub phelber/EuroSAT](https://github.com/phelber/EuroSAT), [Zenodo, DOI 10.5281/zenodo.7711810](https://zenodo.org/records/7711810)). Nos données viennent du miroir [torchgeo/eurosat](https://huggingface.co/datasets/torchgeo/eurosat) (licence MIT, « redistributed without modification » depuis le dépôt des auteurs), à un commit figé dans `src/data/download.py`. Les images sont issues de Sentinel-2 : les *Copernicus Sentinel Data Terms and Conditions* s'appliquent aussi (rappel des auteurs). Les auteurs demandent de citer :
  - P. Helber, B. Bischke, A. Dengel, D. Borth. *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IEEE JSTARS, 2019.
  - P. Helber, B. Bischke, A. Dengel, D. Borth. *Introducing EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification.* IGARSS 2018, p. 204-207.

## Suivi avec MLflow

```bash
poetry run mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

Interface : http://127.0.0.1:5000 (expérience `EuroSAT-Classification`, modèle `EuroSAT-Classifier`).
Ouvrir `127.0.0.1` et non `localhost` : un autre service peut déjà écouter sur le port 5000.

## Orchestration et drift

### Flow Prefect

`src/pipeline.py` contient un flow Prefect 3 de cinq tâches, plus une sixième (`dvc repro`) qui ne tourne que si on l'autorise :

1. vérification des données : `data/raw` doit correspondre à `data/raw.dvc` (3 nouvelles tentatives, espacées de 10 s, car DVC
   peut être verrouillé un instant par une autre commande) ;
2. `dvc status` : si une étape a changé, le flow s'arrête avec un message ;
3. lecture du F1 macro de validation du format servi (ONNX INT8) dans `backend/serving.json` : 0,9778 ;
4. quality gate : `ValueError` si ce F1 est inférieur à 0,95 ;
5. contrôle du drift : une alerte dans les logs, sans arrêter le flow.

```bash
poetry run python src/pipeline.py

# avec le tableau de bord (http://127.0.0.1:4200) : le serveur dans un premier terminal
poetry run prefect server start
# puis le flow dans un second
PREFECT_API_URL=http://127.0.0.1:4200/api poetry run python src/pipeline.py
```

L'option `--allow-training` autorise `dvc repro` quand une étape a changé. Cette commande peut réentraîner des modèles, les
évaluer sur le test et remplacer les fichiers de `models/`. Le flow ne met jamais un modèle en Production : c'est une décision
manuelle (`src/models/promote.py`). Il n'est pas planifié : on le lance à la main.

Prefect est dans un groupe Poetry séparé (`orchestration`), absent de l'image Docker de l'API. L'envoi de statistiques d'usage à
son éditeur est désactivé dans `pyproject.toml`.

### Détection de drift

`src/monitoring/drift.py` calcule cinq valeurs par image (pixels de 0 à 255) : la luminosité et le contraste (moyenne et
écart-type du niveau de gris), et la moyenne de chaque canal R, V et B. La référence est le train (18 899 images). Le test
n'est pas utilisé et aucun modèle n'est chargé.

Le PSI (Population Stability Index) compare la répartition d'un lot à celle du train, sur 10 classes délimitées par les déciles
du train : `PSI = somme de (p_lot − p_train) × ln(p_lot / p_train)`. Les classes extrêmes sont ouvertes, et une classe vide
compte pour une proportion de 0,0001 afin d'éviter un logarithme infini.

| PSI | Statut |
|---|---|
| < 0,1 | stable |
| 0,1 à 0,25 | à surveiller |
| > 0,25 | drift |

Le statut d'un lot est celui de sa variable la plus touchée. Les deux lots sont disjoints : 500 images de validation chacun,
tirées au hasard (seed 42). Le second est **simulé** : ses pixels sont multipliés par 0,6. Ce n'est pas un drift observé. Seuils,
lots et facteur ont été commités avant le premier calcul.

| Variable | Moyenne train | Lot normal | PSI | Lot assombri (simulé) | PSI |
|---|---|---|---|---|---|
| Luminosité | 95,1 | 97,3 | 0,035 | 57,4 | 2,448 |
| Contraste | 18,1 | 18,7 | 0,018 | 10,7 | 1,043 |
| Moyenne R | 87,9 | 91,0 | 0,030 | 53,0 | 1,437 |
| Moyenne V | 97,0 | 99,0 | 0,017 | 58,6 | 3,009 |
| Moyenne B | 104,1 | 105,1 | 0,041 | 62,6 | 4,653 |
| **Statut** | | | **stable** | | **drift** |

Le rapport est dans `metrics/monitoring/drift_report.json`. Chaque exécution ajoute deux runs dans l'expérience MLflow
`EuroSAT-Monitoring`, un par lot, avec le tag `simulated`.

Limites :
- les images envoyées à l'API ne sont ni enregistrées ni surveillées ;
- l'assombrissement choisi est fort : ce résultat montre que l'alerte se déclenche, pas qu'un changement léger serait détecté ;
- le PSI mesure un changement des images, pas une baisse du F1, qui demanderait des images étiquetées.

## Qualité du code

```zsh
poetry run black --check src tests
poetry run isort --check-only src tests
poetry run flake8 src tests
poetry run pytest -v
```

GitHub Actions lance le lint (Python et frontend), les tests et la construction des images Docker à chaque pull request. La CI n'a
pas accès au modèle : les tests qui en ont besoin y sont ignorés et tournent en local.

## Structure du dépôt

```
src/data/dataset.py            split stratifié (stage prepare), augmentation D4, Dataset PyTorch
src/data/download.py           téléchargement unique du dataset brut
src/data/make_gallery.py       galerie du frontend : 1 image du test par classe (seed 42)
src/models/architecture.py     ResNet50 / ViT-B/16, gel et dégel partiel, groupes de LR
src/models/train.py            entraînement + early stopping + tracking MLflow
src/models/train_seed.py       effet de la seed d'entraînement (hors DVC)
src/models/tune.py             recherche d'hyperparamètres sur la validation (hors DVC)
experiments/tuning/confirm_seed43.py  confirmation des réglages retenus avec la seed 43
experiments/tuning/final_test.py  test final des réglages retenus et McNemar
experiments/error_analysis/plot_errors.py  figure des erreurs du README
experiments/error_analysis/plot_xai_examples.py  six exemples avec Grad-CAM et Attention Rollout
src/models/evaluate.py         métriques sur le test isolé + version du Registry (Staging)
src/models/export_onnx.py      ONNX FP32 / INT8, équivalence, latence CPU, règle INT8
src/models/benchmark_training.py  re-mesure des temps/epoch (hors DVC, sans réentraîner)
src/models/compare.py          comparaison des 4 configurations, sélection (validation), McNemar
src/models/promote.py          promotion manuelle en Production (hors pipeline)
src/models/measure_serving.py  F1 / accuracy du modèle servi en batch 1 (mode API), loggées dans MLflow
src/models/measure_container.py   même mesure via l'API dans Docker (POST /predict, 4 050 images)
src/models/bench_onnx_latency.py  latence FP32 vs INT8 dans l'image eurosat-api (hors DVC)
src/models/serving_manifest.py génère backend/serving.json (modèle servi, MD5, métriques)
src/pipeline.py                flow Prefect : données, étapes DVC, quality gate, drift
src/monitoring/drift.py        PSI de cinq statistiques d'image par rapport au train
src/utils/gradcam.py           Grad-CAM (ResNet50) et sa forme fermée CAM (analyse seulement, non servis par l'API)
src/utils/attention_rollout.py Attention Rollout (ViT-B/16), référence du portage NumPy de l'API
backend/app/attention.py       Attention Rollout en NumPy et superposition PNG (/predict/visualize)
params.yaml / dvc.yaml         hyperparamètres et DAG DVC
```
