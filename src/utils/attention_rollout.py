"""
Attention Rollout (Abnar & Zuidema, 2020) pour le ViT-B/16.

1. `ViTWithAttentions` rejoue le forward de torchvision.models.vit_b_16 en
   demandant les poids d'attention de chaque bloc (torchvision appelle
   MultiheadAttention avec need_weights=False). Sorties : logits et
   attentions (N, L=12, T=197, T), moyennees sur les 12 tetes. C'est ce
   module qui est exporte en ONNX : l'API pourra calculer le rollout en NumPy.
2. `attention_rollout` combine les couches : A_l = 0.5 * W_l + 0.5 * I (la
   connexion residuelle), lignes renormalisees, puis R = A_L ... A_1. La ligne
   du token CLS (sans le CLS lui-meme) donne une carte 14 x 14 sur les patches.

Patchification : image 224 x 224 -> 14 x 14 patches de 16 px (196 tokens + CLS).
Les tuiles EuroSAT (64 px) sont agrandies a 224 px : un patch couvre ~4,6 px
d'origine.

Limites : la moyenne sur les tetes et l'hypothese d'un melange lineaire
residuel sont des simplifications ; le rollout ignore les MLP et la tete. Une
carte d'attention n'est pas une explication fidele du raisonnement du modele.
"""

import numpy as np
import torch
from torch import nn


class ViTWithAttentions(nn.Module):
    """vit_b_16 de torchvision -> (logits, attentions moyennees sur les tetes).

    Meme calcul que VisionTransformer.forward en mode eval (dropout inactif) :
    tests/test_xai.py verifie l'egalite des logits avec le modele d'origine."""

    def __init__(self, vit):
        super().__init__()
        self.vit = vit

    def forward(self, x):
        vit = self.vit
        x = vit._process_input(x)
        cls_token = vit.class_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1) + vit.encoder.pos_embedding
        attentions = []
        for block in vit.encoder.layers:
            y = block.ln_1(x)
            y, weights = block.self_attention(
                y, y, y, need_weights=True, average_attn_weights=True
            )
            x = x + block.dropout(y)
            x = x + block.mlp(block.ln_2(x))
            attentions.append(weights)
        x = vit.encoder.ln(x)
        logits = vit.heads(x[:, 0])
        return logits, torch.stack(attentions, dim=1)


def attention_rollout(attentions, residual_weight=0.5):
    """attentions (L, T, T) d'une image -> carte (g, g) dans [0, 1], g = sqrt(T-1)."""
    attentions = np.asarray(attentions, dtype=np.float64)
    tokens = attentions.shape[-1]
    identity = np.eye(tokens)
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
