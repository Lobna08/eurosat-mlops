"""
Six images du test vues par les deux modeles regles, seed 42
(docs/images/exemples_xai.png).

    PYTHONPATH=. python experiments/error_analysis/plot_xai_examples.py

REGLE DE CHOIX, ecrite et commitee avant la premiere execution, donc avant d'avoir vu
les images. A partir des predictions deja enregistrees (metrics/tuning/test/) :
  1. trois groupes : images ratees par les deux modeles, par le ViT-B/16 seul, par le
     ResNet50 seul ;
  2. dans chaque groupe, tri par chemin puis tirage de 2 images au hasard
     (pandas, random_state=42).
Aucun autre filtre (ni classe, ni confiance, ni aspect des cartes) et un seul tirage :
les images obtenues sont gardees telles quelles.

Cartes : Grad-CAM du ResNet50 (layer4) pour la classe qu'il PREDIT ; Attention Rollout
du ViT-B/16, qui ne depend pas de la classe. Meme affichage que l'API : carte etiree
entre son min et son max, donc couleurs relatives a chaque carte. Une carte montre ou
le modele regarde, pas pourquoi il se trompe.

Predictions et confiances affichees : celles du test final. Le script verifie que les
poids (experiments/tuning/, dvc pull) redonnent la meme classe. Rien n'est entraine.
"""

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from plot_errors import INK, LABELS, MUTED, RUNS, TEST_DIR, load_classes  # noqa: E402

from backend.app.attention import overlay_png  # noqa: E402
from src.data.dataset import build_transforms  # noqa: E402
from src.models.architecture import load_trained_model  # noqa: E402
from src.utils.attention_rollout import (  # noqa: E402
    ViTWithAttentions,
    attention_rollout,
)
from src.utils.gradcam import GradCAM  # noqa: E402

WEIGHTS_DIR = Path("experiments/tuning")
OUTPUT = Path("docs/images/exemples_xai.png")
SEED = 42
PER_GROUP, SAMPLE_SEED = 2, 42


def select_examples(resnet, vit):
    """Regle decrite en tete de fichier : {groupe: [chemins]}."""
    vit = vit.loc[resnet.index]
    r_ok, v_ok = resnet["correct"] == 1, vit["correct"] == 1
    groups = {
        "Ratées par les deux": ~r_ok & ~v_ok,
        "Ratées par le ViT-B/16 seul": r_ok & ~v_ok,
        "Ratées par le ResNet50 seul": ~r_ok & v_ok,
    }
    chosen = {}
    for name, mask in groups.items():
        paths = pd.Series(sorted(resnet.index[mask]))
        print(f"[xai] {name} : {len(paths)} images")
        chosen[name] = list(paths.sample(PER_GROUP, random_state=SAMPLE_SEED))
    return chosen


def overlay(image, heatmap):
    """Meme superposition que l'API (/predict/visualize)."""
    return Image.open(io.BytesIO(overlay_png(image, heatmap)))


def caption(row, classes):
    mark = "juste" if row["correct"] else "faux"
    confidence = f"{100 * row['confidence']:.1f}".replace(".", ",")
    return f"{LABELS[classes[int(row['pred_idx'])]]}\n{confidence} %, {mark}"


def main():
    classes = load_classes()
    frames = {
        model: pd.read_csv(
            TEST_DIR / f"{run}_seed{SEED}/test_predictions.csv", index_col=0
        )
        for model, run in RUNS.items()
    }
    resnet_df, vit_df = frames["ResNet50"], frames["ViT-B/16"]
    chosen = select_examples(resnet_df, vit_df)

    with open("params.yaml", "r", encoding="utf-8") as f:
        img_size = yaml.safe_load(f)["train"]["img_size"]
    transform = build_transforms(img_size, train=False)

    def load(arch, model):
        path = WEIGHTS_DIR / f"{RUNS[model]}_seed{SEED}.pt"
        return load_trained_model(arch, "partial", len(classes), path)

    resnet = load("resnet50", "ResNet50")
    gradcam = GradCAM(resnet, resnet.layer4)
    vit = ViTWithAttentions(load("vit_b_16", "ViT-B/16")).eval()

    plt.rcParams.update(
        {
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "text.color": INK,
        }
    )
    paths = [p for group in chosen.values() for p in group]
    fig, axes = plt.subplots(3, len(paths), figsize=(12, 7.6), facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.01, hspace=0.36)
    for col, path in enumerate(paths):
        image = Image.open(path).convert("RGB")
        x = transform(image).unsqueeze(0)
        cam, resnet_class, _ = gradcam(x)
        with torch.no_grad():
            logits, attentions = vit(x)
        if resnet_class != resnet_df.loc[path, "pred_idx"]:
            raise RuntimeError(f"{path} : prediction ResNet50 differente du test final")
        if int(logits.argmax(1)) != vit_df.loc[path, "pred_idx"]:
            raise RuntimeError(f"{path} : prediction ViT-B/16 differente du test final")
        rollout = attention_rollout(attentions[0].numpy())
        true = LABELS[classes[int(resnet_df.loc[path, "label_idx"])]]
        axes[0, col].imshow(image, interpolation="nearest")
        axes[0, col].set_title(f"{true}\n(vraie classe)", fontsize=9)
        axes[1, col].imshow(overlay(image, cam))
        axes[1, col].set_title(caption(resnet_df.loc[path], classes), fontsize=9)
        axes[2, col].imshow(overlay(image, rollout))
        axes[2, col].set_title(caption(vit_df.loc[path], classes), fontsize=9)
        print(f"[xai] {Path(path).name}")
    for ax in axes.flat:
        ax.axis("off")
    rows = ("Image", "ResNet50\nGrad-CAM", "ViT-B/16\nAttention\nRollout")
    for ax, name in zip(axes[:, 0], rows):
        y = (ax.get_position().y0 + ax.get_position().y1) / 2
        fig.text(0.0, y, name, fontsize=10, fontweight="bold", va="center")
    for k, name in enumerate(chosen):
        first, last = axes[0, PER_GROUP * k], axes[0, PER_GROUP * (k + 1) - 1]
        x0, x1 = first.get_position().x0, last.get_position().x1
        fig.text(
            (x0 + x1) / 2, 0.965, name, fontsize=11, fontweight="bold", ha="center"
        )
        line = plt.Line2D([x0, x1], [0.95, 0.95], color=MUTED, linewidth=0.8)
        fig.add_artist(line)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=130, bbox_inches="tight", pad_inches=0.15)
    print(f"[xai] {OUTPUT}")


if __name__ == "__main__":
    main()
