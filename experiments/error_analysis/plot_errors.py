"""
Figure d'analyse d'erreurs du README (docs/images/analyse_erreurs.png).

    PYTHONPATH=. python experiments/error_analysis/plot_errors.py

Ne lance aucun modele : lit les predictions du test final deja enregistrees dans
metrics/tuning/test/ (reglages retenus, 2 architectures x 2 seeds). Les images
viennent de data/raw (dvc pull).

Choix des six images : parmi les images ratees par les 2 architectures avec les 2
seeds (28), on garde celles ou les quatre modeles donnent la MEME mauvaise classe
(24), triees par chemin, puis on en tire 6 au hasard (pandas, random_state=42).
"""

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

TEST_DIR = Path("metrics/tuning/test")
OUTPUT = Path("docs/images/analyse_erreurs.png")
SEEDS = (42, 43)
RUNS = {"ResNet50": "resnet50_lr_3e-5", "ViT-B/16": "vit_b_16_warmup_cosine"}
COLORS = {"ResNet50": "#257de0", "ViT-B/16": "#f47230"}
INK, MUTED = "#1c1c1c", "#6b6b6b"
N_PAIRS, N_IMAGES, SAMPLE_SEED = 6, 6, 42
LABELS = {
    "AnnualCrop": "Cultures annuelles",
    "Forest": "Forêt",
    "HerbaceousVegetation": "Végétation herbacée",
    "Highway": "Route / autoroute",
    "Industrial": "Zone industrielle",
    "Pasture": "Pâturage",
    "PermanentCrop": "Cultures permanentes",
    "Residential": "Zone résidentielle",
    "River": "Rivière",
    "SeaLake": "Mer / lac",
}


def load_classes():
    path = Path("metrics/vit_b_16_partial/confusion_matrix.json")
    return json.loads(path.read_text(encoding="utf-8"))["labels"]


def load_predictions():
    """{modele: [predictions seed 42, predictions seed 43]}, indexees par chemin."""
    return {
        model: [
            pd.read_csv(TEST_DIR / f"{run}_seed{s}/test_predictions.csv", index_col=0)
            for s in SEEDS
        ]
        for model, run in RUNS.items()
    }


def count_pairs(frames, classes):
    """Confusions comptees dans les deux sens, seeds additionnees."""
    pairs = Counter()
    for df in frames:
        errors = df[df["correct"] == 0]
        for true, pred in zip(errors["label_idx"], errors["pred_idx"]):
            pairs[tuple(sorted((classes[true], classes[pred])))] += 1
    return pairs


def error_rates(frames):
    """Taux d'erreur par classe (%), moyenne des seeds."""
    rates = [100 * (1 - df.groupby("label_idx")["correct"].mean()) for df in frames]
    return np.mean([r.to_numpy() for r in rates], axis=0)


def select_images(predictions):
    """Regle decrite en tete de fichier. Retourne (ratees, meme classe, tirage)."""
    frames = [df for pair in predictions.values() for df in pair]
    correct = pd.concat([df["correct"] for df in frames], axis=1)
    missed = correct.index[correct.sum(axis=1) == 0].sort_values()
    preds = pd.concat([df["pred_idx"] for df in frames], axis=1).loc[missed]
    same = missed[preds.nunique(axis=1).to_numpy() == 1]
    return (
        missed,
        same,
        list(pd.Series(same).sample(N_IMAGES, random_state=SAMPLE_SEED)),
    )


def draw_bars(ax, names, values, fmt, title):
    y, height = np.arange(len(names)), 0.36
    offset = 0.015 * max(max(v) for v in values.values())
    for k, (model, color) in enumerate(COLORS.items()):
        bars = ax.barh(
            y + (k - 0.5) * (height + 0.04), values[model], height, color=color
        )
        bars.set_label(model)
        for bar, value in zip(bars, values[model]):
            ax.text(
                bar.get_width() + offset,
                bar.get_y() + height / 2,
                fmt(value),
                va="center",
                fontsize=8.5,
                color=MUTED,
            )
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", x=-0.62)


def main():
    classes, predictions = load_classes(), load_predictions()
    pairs = {m: count_pairs(frames, classes) for m, frames in predictions.items()}
    total = sum(pairs.values(), Counter())
    top = [pair for pair, _ in total.most_common(N_PAIRS)]
    rates = {m: error_rates(frames) for m, frames in predictions.items()}
    order = np.argsort(-sum(rates.values()), kind="stable")

    plt.rcParams.update(
        {
            "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "text.color": INK,
            "ytick.color": INK,
        }
    )
    fig = plt.figure(figsize=(11, 7.8), facecolor="white")
    rows = fig.add_gridspec(2, 1, height_ratios=[2.6, 1.15], hspace=0.5)
    charts = rows[0].subgridspec(1, 2, wspace=0.55)
    left, right = fig.add_subplot(charts[0]), fig.add_subplot(charts[1])
    draw_bars(
        left,
        [f"{LABELS[a]}\net {LABELS[b]}" for a, b in top],
        {m: [pairs[m][p] for p in top] for m in COLORS},
        str,
        "Confusions les plus fréquentes (nombre d'erreurs, 2 seeds)",
    )
    draw_bars(
        right,
        [LABELS[classes[i]] for i in order],
        {m: rates[m][order] for m in COLORS},
        lambda v: f"{v:.1f} %".replace(".", ","),
        "Taux d'erreur par classe (moyenne des 2 seeds)",
    )
    fig.legend(
        *left.get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(-0.065, 1.0),
        ncol=2,
        frameon=False,
    )

    missed, same, chosen = select_images(predictions)
    fig.text(
        -0.055,
        0.372,
        "Six images mal classées par les deux architectures, avec les deux seeds",
        fontsize=11,
        fontweight="bold",
    )
    tiles = rows[1].subgridspec(1, N_IMAGES, wspace=0.25)
    reference = predictions["ResNet50"][0]
    for k, path in enumerate(chosen):
        ax = fig.add_subplot(tiles[k])
        ax.imshow(Image.open(path), interpolation="nearest")
        ax.axis("off")
        true, pred = reference.loc[path, ["label_idx", "pred_idx"]].astype(int)
        ax.set_title(
            f"{LABELS[classes[true]]}\nprédit :\n{LABELS[classes[pred]]}", fontsize=8.5
        )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=130, bbox_inches="tight", pad_inches=0.15)
    print(f"[errors] {OUTPUT} ; ratees : {len(missed)}, meme classe : {len(same)}")
    print(f"[errors] images tirees : {[Path(p).name for p in chosen]}")


if __name__ == "__main__":
    main()
