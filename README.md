# Classification d'images satellite EuroSAT : ResNet50 et ViT-B/16

Ce projet reconnaît le type d'occupation du sol (forêt, rivière, zone industrielle, etc.) sur une image satellite. Il utilise
EuroSAT RGB : 27 000 images Sentinel-2 réparties en 10 classes. J'ai comparé un réseau convolutif, ResNet50, et un Vision
Transformer, ViT-B/16, dans les mêmes conditions. Le ViT est servi par une API FastAPI et une interface React. L'application
donne la classe prédite, les probabilités, les temps de réponse et une carte d'attention.

<img src="docs/images/application.png" alt="Interface : image choisie, classe prédite, probabilités et carte d'attention" width="600">

## Lancer l'application

Il faut Git, Docker avec Compose v2, Python 3.11 et Poetry 2 ou plus.

Le modèle n'est pas dans Git : il est versionné avec DVC et stocké sur Backblaze B2 (remote `b2`). Le téléchargement demande
des clés d'accès, à me demander. Sans elles, `dvc pull` échoue.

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

- Interface : http://localhost:8080
- Documentation de l'API : http://localhost:8000/docs
- Arrêt : `docker compose down`

Si le fichier du modèle est absent, l'API démarre mais toutes ses routes répondent 503, avec le message « Le modèle n'est pas
chargé. », que l'interface affiche. Si le fichier est présent mais que son MD5 n'est pas celui attendu, l'API refuse de
démarrer ; Docker la relance trois fois au plus, puis elle reste arrêtée et l'interface affiche « API injoignable ».

## Données et méthode

Les images sont séparées une fois pour toutes en 70 % entraînement, 15 % validation et 15 % test (4 050 images), avec les
mêmes proportions de classes et la seed 42. Le pipeline s'arrête si une même image se trouve dans deux parties. La validation
sert à tous les choix. Le test sert seulement à mesurer le résultat.

Les deux modèles sont pré-entraînés sur ImageNet. J'ai testé deux stratégies : entraîner seulement la dernière couche
(linear probe), ou réentraîner aussi le dernier quart du réseau (partial fine-tuning). Le protocole est commun : retournements
et rotations de 90° à l'entraînement, AdamW, batch de 32, 15 epochs au maximum, arrêt après 3 epochs sans progrès du F1 macro
de validation.

J'ai ensuite cherché de meilleurs réglages pour le partial fine-tuning, sur la validation seulement, et je les ai vérifiés
avec une deuxième seed (43). Le ResNet50 garde un learning rate de 3e-5 pour le backbone. Le ViT garde 1e-5, avec un warm-up
d'une epoch puis une décroissance cosine.

Tous les essais, les tests statistiques et les règles de décision sont dans [docs/experiences.md](docs/experiences.md).

## Benchmark ResNet50 / ViT-B/16

On compare les deux modèles en partial fine-tuning, sur les mêmes 4 050 images de test et avec les mêmes seeds. Avant réglage,
le protocole est identique. Après réglage, le learning rate et le scheduler diffèrent d'un modèle à l'autre : ce qui est commun,
c'est le même budget de recherche (trois essais chacun, 15 epochs au maximum).

| | ResNet50 | ViT-B/16 |
|---|---|---|
| F1 macro test avant réglage (seed 42 / 43) | 0,9727 / 0,9734 | 0,9776 / 0,9763 |
| F1 macro test après réglage (seed 42 / 43) | 0,9803 / 0,9783 | 0,9788 / 0,9788 |
| Erreurs avant réglage (seed 42 / 43) | 107 / 104 | 88 / 93 |
| Erreurs après réglage (seed 42 / 43) | 78 / 86 | 83 / 83 |
| Paramètres | 23,5 millions | 85,8 millions |
| Fichier ONNX FP32 | 94,3 Mo | 343,9 Mo |
| Fichier ONNX INT8 | 23,8 Mo | 87,3 Mo |
| Latence FP32 (CPU ARM, batch 1) | 13,0 ms | 41,5 ms |
| Latence INT8 (CPU ARM, batch 1) | 16,8 ms | 31,7 ms |

La taille et la latence viennent des modèles de référence, avant réglage (seed 42). Pour les modèles réglés, elles n'ont pas
été mesurées. L'INT8 n'est pas utilisable pour le ResNet50 : son F1 tombe à 0,8335 et il devient plus lent. Pour le ViT, il
fait perdre 0,1 point de F1 et gagner 24 % de latence.

### Ce qu'on en retient

On ne peut pas départager les deux modèles : après réglage, l'écart n'est significatif avec aucune des deux seeds (test de
McNemar), et le premier change selon la seed. Le réglage aide surtout le ResNet50, avec un gain significatif sur une seule des
deux seeds (la 42). À format égal, le ResNet50 est plus léger et plus rapide. Le ViT est servi parce
que le projet porte sur l'axe 4, les Vision Transformers, et pour sa carte d'attention. La version servie est celle d'avant
réglage, en INT8.

À titre de repère, l'article d'EuroSAT ([Helber et al.](https://arxiv.org/abs/1709.00029)) annonce 98,57 % d'accuracy avec un
ResNet-50 en RGB ; mon ResNet50 réglé obtient 98,07 % et 97,88 %, mais les protocoles diffèrent : l'article sépare les données
en 80/20 et réentraîne tout le réseau, alors que j'utilise 70 % des images et seulement le dernier quart.

## Analyse d'erreurs

![Confusions les plus fréquentes, taux d'erreur par classe et exemples d'images mal classées](docs/images/analyse_erreurs.png)

La figure porte sur les modèles réglés. Les deux se trompent surtout aux mêmes endroits : quatre paires de classes regroupent
la moitié des erreurs. Ce sont les cultures annuelles et permanentes, la végétation herbacée et les cultures permanentes,
les classes « Route / autoroute » et « Rivière », la végétation herbacée et le pâturage.

Le ResNet50 confond plus souvent les zones industrielles et résidentielles (14 erreurs contre 5). Le ViT rate plus d'images
« Route / autoroute », et le ResNet50 plus de rivières. Ces écarts portent sur peu d'images. 28 images sont ratées par les quatre modèles
(2 architectures × 2 seeds), dont 24 avec la même mauvaise classe : changer d'architecture ne suffit pas à les corriger.

![Six images du test avec les prédictions, la Grad-CAM du ResNet50 et l'Attention Rollout du ViT-B/16](docs/images/exemples_xai.png)

Fait : sur la première de ces six images (seed 42, tirées au hasard avec une règle écrite avant de les voir), les deux modèles
prennent une rivière pour des cultures annuelles, et leurs cartes sont plus fortes sur les champs que sur l'eau. Fait : quand
un seul modèle se trompe, sa confiance va ici de 55 à 86 %, contre 82 à 98 % quand les deux se trompent. Hypothèse : le décor
pèse parfois plus que l'objet lui-même, mais six images et des cartes ne suffisent pas à le prouver.

## MLOps

- DVC versionne les données, les modèles et le pipeline (`dvc repro` : préparation, entraînement, évaluation, export ONNX,
  comparaison).
- MLflow garde les paramètres, les courbes et les métriques de chaque run. Le modèle servi est la version 4 du Model Registry,
  en Production. L'API vérifie son empreinte MD5 au démarrage.
- GitHub Actions lance le lint, les tests et la construction des images Docker à chaque pull request. La CI n'a pas accès au
  modèle : les tests qui en ont besoin tournent en local.
- Docker Compose lance deux conteneurs : l'API (ONNX Runtime, sans PyTorch) et l'interface servie par nginx.

Aujourd'hui, changer de modèle demande de redémarrer l'API, donc une courte coupure. En production, je choisirais un
déploiement Blue/Green : la nouvelle version démarre à côté de l'ancienne, on la contrôle, puis on bascule le trafic. Ce n'est
pas implémenté. La comparaison avec Canary et Shadow est dans [docs/experiences.md](docs/experiences.md#stratégie-de-déploiement).

## Limites et suites

- Deux seeds et un seul découpage des données ne suffisent pas pour estimer une variance.
- Le test avait déjà servi à évaluer les modèles avant réglage : il n'est plus totalement neuf.
- Les images EuroSAT sont des tuiles découpées dans des scènes plus grandes. Avec un découpage aléatoire, des tuiles voisines
  peuvent se retrouver à la fois dans l'entraînement et dans le test, ce qui peut rendre le score optimiste. Je ne l'ai pas mesuré.
- Pour le ResNet50, 3e-5 est la plus grande valeur testée. Une valeur plus haute ferait peut-être mieux.
- La carte d'attention montre les zones regardées par le modèle, pas la raison de sa décision.
- Les latences n'ont été mesurées que sur un CPU ARM, pas sur x86.
- La webcam a été écartée avec l'accord de l'enseignant : elle n'a pas de sens pour des images satellite.

Pour la suite, il reste à ajouter un monitoring de l'API et à tester un Swin Transformer avec le même protocole.
