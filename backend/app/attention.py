"""
Carte d'attention du ViT servi, en NumPy / PIL (sans torch).

`attention_rollout` est le portage de src/utils/attention_rollout.py (Abnar &
Zuidema, 2020), que l'image Docker ne peut pas importer car ce module depend de
torch. Duplication assumee : l'egalite des deux est testee (tests/test_xai.py).

Affichage : la carte 14 x 14 est etiree entre son min et son max (les cartes
brutes sont parfois peu contrastees), puis agrandie en bilineaire. Les couleurs
sont donc relatives a chaque image : deux cartes ne se comparent pas entre elles.

Limites : le rollout ignore les MLP et la tete, et ne depend pas de la classe
predite. Ce n'est pas une explication fidele du raisonnement du modele.
"""

import io

import numpy as np
from PIL import Image

# Plus grand cote du PNG renvoye (32 px par patch pour une image carree).
OUTPUT_SIZE = 448
OVERLAY_ALPHA = 0.5
# Points d'ancrage de la palette inferno (faible -> fort), interpoles.
PALETTE = np.array(
    [[0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 9], [252, 255, 164]],
    dtype=np.float64,
)


def attention_rollout(attentions, residual_weight=0.5):
    """attentions (L, T, T) d'une image -> carte (g, g) dans [0, 1], g = sqrt(T-1)."""
    attentions = np.asarray(attentions, dtype=np.float64)
    identity = np.eye(attentions.shape[-1])
    rollout = identity
    for layer in attentions:
        mixed = (1 - residual_weight) * layer + residual_weight * identity
        mixed = mixed / mixed.sum(axis=-1, keepdims=True)
        rollout = mixed @ rollout
    cls_to_patches = rollout[0, 1:]
    grid = int(round(np.sqrt(cls_to_patches.size)))
    if grid * grid != cls_to_patches.size:
        raise ValueError(f"{cls_to_patches.size} patches : grille non carree")
    heatmap = cls_to_patches.reshape(grid, grid)
    peak = heatmap.max()
    return heatmap / peak if peak > 0 else heatmap


def stretch(heatmap):
    """Etire la carte sur [0, 1] ; une carte constante devient nulle."""
    low, high = heatmap.min(), heatmap.max()
    if high <= low:
        return np.zeros_like(heatmap)
    return (heatmap - low) / (high - low)


def colorize(values):
    """Valeurs [0, 1] (H, W) -> couleurs RGB float (H, W, 3)."""
    anchors = np.linspace(0.0, 1.0, len(PALETTE))
    return np.stack(
        [np.interp(values, anchors, PALETTE[:, c]) for c in range(3)], axis=-1
    )


def overlay_png(image, heatmap):
    """Image PIL RGB + carte (g, g) -> PNG, proportions de l'image conservees.

    Le modele voit l'image entiere redimensionnee en carre : etirer la carte
    aux proportions d'origine replace chaque patch au bon endroit."""
    scale = OUTPUT_SIZE / max(image.size)
    size = tuple(max(1, round(side * scale)) for side in image.size)
    # Agrandissement sans lissage (pixels Sentinel-2 visibles), reduction lissee
    resample = Image.Resampling.NEAREST if scale > 1 else Image.Resampling.BILINEAR
    base = np.asarray(image.resize(size, resample), dtype=np.float64)
    small = Image.fromarray(stretch(heatmap).astype(np.float32))
    values = np.asarray(small.resize(size, Image.Resampling.BILINEAR))
    blended = (1 - OVERLAY_ALPHA) * base + OVERLAY_ALPHA * colorize(values)
    buffer = io.BytesIO()
    pixels = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()
