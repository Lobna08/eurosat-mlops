# Classification d'images satellite EuroSAT : ResNet50 et ViT-B/16

Ce projet reconnaît le type d'occupation du sol sur une image satellite : forêt, rivière, zone industrielle, etc. Il utilise
EuroSAT RGB, 27 000 images Sentinel-2 réparties en 10 classes.

Il compare un CNN, ResNet50, et un Vision Transformer, ViT-B/16. Les deux atteignent environ 0,98 de F1 macro après réglage, sans
écart significatif. Le ResNet50 est plus léger et plus rapide ; le ViT apporte une carte d'attention.

L'application sert le ViT : on dépose une image, et elle affiche la classe, les probabilités et la carte d'attention.

## Lancer l'application

Il faut Git, Docker avec Compose v2, Python 3.11 et Poetry 2 ou plus. Le modèle n'est pas dans Git : il est versionné avec DVC et
stocké sur Backblaze B2. Son téléchargement demande des clés d'accès. Sans elles, `dvc pull` échoue. Sans le fichier du modèle,
l'API démarre mais répond 503 ; si son empreinte MD5 est fausse, elle refuse de démarrer.

```bash
git clone https://github.com/Lobna08/eurosat-mlops.git
cd eurosat-mlops
poetry env use python3.11
poetry install
# Clés d'accès : enregistrées dans .dvc/config.local, ignoré par Git
poetry run dvc remote modify --local b2 access_key_id "VOTRE_KEY_ID"
poetry run dvc remote modify --local b2 secret_access_key "VOTRE_APPLICATION_KEY"
# Modèle servi (411 Mo), puis application
poetry run dvc pull -r b2 models/vit_b_16_partial/onnx
docker compose up --build
```

Interface : http://localhost:8080. Documentation de l'API : http://localhost:8000/docs. Arrêt : `docker compose down`.

## Données et méthode

| Étape | Choix |
|---|---|
| Découpage | 70 % entraînement, 15 % validation, 15 % test (4 050 images), mêmes proportions de classes, seed 42 |
| Contrôle | le pipeline s'arrête si une même image se trouve dans deux parties |
| Modèles | ResNet50 et ViT-B/16, pré-entraînés sur ImageNet |
| Stratégies | linear probe (dernière couche seule) et partial fine-tuning (dernier quart du réseau et dernière couche) |
| Entraînement | retournements et rotations de 90°, AdamW, batch de 32, 15 epochs au maximum, arrêt après 3 epochs sans progrès |
| Réglage | trois essais par modèle, vérifiés avec la seed 43 : 3e-5 pour le ResNet50 ; 1e-5, warm-up et cosine pour le ViT |

La validation sert à choisir, le test à mesurer. Tous les essais sont dans [docs/experiences.md](docs/experiences.md).

## Benchmark

Les deux modèles sont comparés en partial fine-tuning, sur les mêmes images de test. Avant réglage, le protocole est identique.
Après réglage, le learning rate et le scheduler diffèrent, mais le budget de recherche est le même.

| Qualité (seed 42 / 43) | ResNet50 | ViT-B/16 |
|---|---|---|
| F1 macro test avant réglage | 0,9727 / 0,9734 | 0,9776 / 0,9763 |
| F1 macro test après réglage | 0,9803 / 0,9783 | 0,9788 / 0,9788 |
| Erreurs avant réglage | 107 / 104 | 88 / 93 |
| Erreurs après réglage | 78 / 86 | 83 / 83 |

| Coût (FP32 / INT8) | ResNet50 | ViT-B/16 |
|---|---|---|
| Paramètres | 23,5 millions | 85,8 millions |
| Taille du fichier ONNX | 94,3 / 23,8 Mo | 343,9 / 87,3 Mo |
| Latence (CPU ARM, batch 1) | 13,0 / 16,8 ms | 41,5 / 31,7 ms |

La taille et la latence viennent des modèles d'avant réglage (seed 42) ; elles n'ont pas été mesurées après. L'INT8 n'est pas
utilisable pour le ResNet50 : son F1 tombe à 0,8335. Pour le ViT, il fait perdre 0,1 point de F1 et gagner 24 % de latence.

### Ce qu'on en retient

Après réglage, l'écart entre les deux modèles n'est significatif avec aucune des deux seeds (test de McNemar). Le réglage aide
surtout le ResNet50, avec un gain significatif sur une seule seed (la 42). À format égal, le ResNet50 est plus léger et plus
rapide. Le ViT est servi, en INT8 et dans sa version d'avant réglage, parce que le projet porte sur les Vision Transformers et
pour sa carte d'attention. L'[article d'EuroSAT](https://arxiv.org/abs/1709.00029) annonce 98,57 % d'accuracy avec un ResNet-50 en
RGB, contre 98,07 % et 97,88 % ici, mais avec 80 % des images pour l'entraînement et tout le réseau réentraîné.

## Analyse d'erreurs

![Confusions les plus fréquentes, taux d'erreur par classe et exemples d'images mal classées](docs/images/analyse_erreurs.png)

Les deux modèles réglés se trompent surtout aux mêmes endroits : quatre paires de classes regroupent la moitié des erreurs. La
plus fréquente oppose les cultures annuelles et permanentes. 28 images sont ratées par les deux architectures avec les deux
seeds : changer d'architecture ne suffit pas à les corriger.

![Six images du test avec les prédictions, la Grad-CAM du ResNet50 et l'Attention Rollout du ViT-B/16](docs/images/exemples_xai.png)

Ces six images ont été tirées au hasard, avec une règle écrite avant de les voir. Sur la première, les deux modèles prennent une
rivière pour des cultures annuelles, et leurs cartes sont plus fortes sur les champs que sur l'eau. Le décor pèse peut-être plus
que l'objet, mais c'est une hypothèse : six images et des cartes ne suffisent pas à le prouver.

## MLOps

Git → DVC → MLflow → ONNX → FastAPI → Docker → GitHub Actions

- Git versionne le code, les configurations et les métriques.
- DVC versionne les données, les modèles et le pipeline (`dvc repro`).
- MLflow garde les paramètres et les métriques de chaque run, et le modèle servi : version 4 du Model Registry, en Production.
- ONNX Runtime fait tourner le modèle sur CPU, sans PyTorch.
- FastAPI expose les prédictions et la carte d'attention.
- Docker Compose lance deux conteneurs : l'API et l'interface React, servie par nginx.
- GitHub Actions lance le lint, les tests et la construction des images à chaque pull request.

Un flow Prefect enchaîne les contrôles avec `poetry run python src/pipeline.py` : données et étapes DVC à jour, F1 de validation
du modèle servi d'au moins 0,95, puis recherche d'un drift ; par défaut, il n'entraîne rien et s'arrête si une étape a changé. Le
drift est testé sur deux lots d'images de validation, un normal (stable) et un assombri artificiellement (drift détecté) : ce
second lot est simulé, il sert à vérifier que l'alerte fonctionne. Les images envoyées à l'API ne sont pas surveillées
([détails](docs/experiences.md#orchestration-et-drift)).

Un déploiement Blue/Green n'est pas implémenté : aujourd'hui, changer de modèle demande de redémarrer l'API. C'est le [choix
proposé pour la production](docs/experiences.md#stratégie-de-déploiement), pour basculer sans coupure après contrôle.

## Structure du dépôt

```
src/                données, modèles, monitoring, XAI et flow Prefect
backend/            API FastAPI et ses tests
frontend/           interface React (Vite, Tailwind)
experiments/        seeds, réglages et figures d'erreurs
metrics/            scores, prédictions et rapports
tests/              tests du pipeline ML
docs/               détail des expériences et figures
.github/workflows/  CI : lint, tests, images Docker
```

## Limites et suites

- Deux seeds et un seul découpage ne suffisent pas pour estimer une variance.
- Des tuiles voisines peuvent se trouver à la fois dans l'entraînement et dans le test, ce qui peut rendre le score optimiste.
- Le test avait déjà servi à évaluer les modèles avant réglage.
- L'alerte de drift n'a été testée que sur un lot simulé.

La suite : surveiller les images reçues par l'API et ses temps de réponse, et tester un Swin Transformer avec le même protocole.
La webcam est écartée, avec l'accord de l'enseignant : elle n'a pas de sens pour des images satellite.
