# EuroSAT MLOps — Vision Transformer vs CNN

Classification de l'occupation des sols (EuroSAT RGB, 27 000 images Sentinel-2, 10 classes),
Axe 4 (Vision Transformers) du projet Deep Learning Avancé & MLOps.

## Installation (Windows, convention des TPs)

Prérequis : Python 3.11, Poetry ≥ 2, Git.

```powershell
poetry config virtualenvs.in-project true --local
poetry env use py -3.11
poetry install
```

## Décisions clés

- **Python 3.11 + Poetry** (`.venv` dans le projet, `poetry.lock`) : convention des TPs, qui acceptent Python 3.10 à 3.13.
- **Entraînement sur GPU Apple (MPS), inférence CPU** : PyTorch PyPI sur macOS (backend MPS, détection mps → cuda → cpu), wheels `pytorch-cpu` sur Linux (CI, Docker). L'API sert un modèle ONNX via ONNX Runtime CPU.
- **CNN vs Transformer** : ResNet50 et ViT-B/16 pré-entraînés ImageNet, comparés dans les mêmes conditions (linear probe et dégel partiel du dernier quart).
- **Anti-fuite** : split stratifié 70/15/15 (seed 42) avant toute transformation, normalisation ImageNet, sélection sur la validation, test lu uniquement par `evaluate`, arrêt du pipeline si une image est présente dans deux partitions.

## Données (DVC)

```powershell
poetry run dvc pull                     # récupère data/raw depuis le remote (C:/tmp/dvc_remote_eurosat)
# ou, depuis zéro :
poetry run python -m src.data.download  # télécharge EuroSAT RGB dans data/raw/EuroSAT_RGB
```

## Pipeline reproductible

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
  seulement si perte de F1 macro < 1 point et gain de latence ≥ 10 % ;
- `compare` : tableau des 4 configurations, sélection du meilleur modèle **sur la validation**, prédictions test
  consolidées, tests de McNemar entre configurations (`metrics/comparison.json`).

La promotion en **Production** n'est pas automatique : c'est une décision humaine, après lecture de
`metrics/comparison.json`.

```bash
poetry run python src/models/promote.py            # simulation
poetry run python src/models/promote.py --confirm  # transition -> Production
```

## Résultats

Les résultats des 4 configurations seront reportés ici après le `dvc repro` complet.

Résultats historiques de l'ancien protocole (ResNet50 linear probe sans augmentation, ancien CPU 2 cœurs) :
`metrics/legacy_resnet50_linear_probe_cpu/`. Ils ne sont pas comparables au protocole actuel.

## API

```powershell
cd backend
..\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Swagger : http://127.0.0.1:8000/docs

- `GET /health` : état du service, modèle chargé, version du Registry, GPU disponible (503 si le modèle n'est pas chargé).
- `GET /model/metadata` : nom, architecture, version du Registry, classes, métriques sur le test.
- `POST /predict` : image → classe prédite, probabilités des 10 classes, latence serveur en ms (400 si le fichier n'est pas une image).
- `POST /predict/visualize` : image → PNG de la carte d'activation (CAM) de la classe prédite.

```powershell
curl.exe -X POST http://127.0.0.1:8000/predict -F "file=@data/raw/EuroSAT_RGB/AnnualCrop/AnnualCrop_10.jpg"
```

Par défaut, l'API charge encore le modèle de l'ancien protocole (`models/resnet50.onnx`, ResNet50 linear probe) ; elle sera branchée sur le modèle mis en Production après la comparaison des 4 configurations. Un modèle ResNet50 du nouveau pipeline peut déjà être servi avec `MODEL_PATH=models/<config>/onnx/model.onnx`.

## Suivi des expériences (MLflow)

```bash
poetry run mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 127.0.0.1 --port 5000
```

Interface : http://127.0.0.1:5000 (expérience `EuroSAT-Classification`, modèle `EuroSAT-Classifier`).
Sur macOS, ouvrir `127.0.0.1` et non `localhost` : le récepteur AirPlay écoute aussi sur le port 5000.

## Qualité

```powershell
poetry run black --check src tests
poetry run isort --check-only src tests
poetry run flake8 src tests
poetry run pytest -v
```

## Structure

```
src/data/dataset.py            split stratifié (stage prepare), augmentation D4, Dataset PyTorch
src/data/download.py           téléchargement unique du dataset brut
src/models/architecture.py     ResNet50 / ViT-B/16, gel et dégel partiel, groupes de LR
src/models/train.py            entraînement + early stopping + tracking MLflow
src/models/evaluate.py         métriques sur le test isolé + version du Registry (Staging)
src/models/export_onnx.py      ONNX FP32 / INT8, équivalence, latence CPU, règle INT8
src/models/compare.py          comparaison des 4 configurations, sélection (validation), McNemar
src/models/promote.py          promotion manuelle en Production (hors pipeline)
src/utils/gradcam.py           Grad-CAM (ResNet50) et sa forme fermée CAM servie par l'API
src/utils/attention_rollout.py Attention Rollout (ViT-B/16)
params.yaml / dvc.yaml         hyperparamètres et DAG DVC
```
