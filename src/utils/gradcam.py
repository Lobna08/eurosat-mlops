"""
Grad-CAM (Selvaraju et al., 2017) pour le ResNet50, et sa forme fermee (CAM).

Grad-CAM : poids alpha_k = moyenne spatiale de d(score_c)/d(A_k), carte
ReLU(sum_k alpha_k A_k), ou A = feature maps de layer4.

Pour ce ResNet50, la tete est GAP -> fc : score_c = sum_k W[c,k] * mean(A_k) + b_c,
donc d(score_c)/d(A_k) = W[c,k] / (H*W) en tout point. Grad-CAM vaut alors
exactement la CAM (Zhou et al., 2016) a un facteur positif 1/(H*W) pres, qui
disparait a la normalisation dans [0, 1]. C'est ce qui permet a l'API de servir
la CAM en NumPy (sans gradients ni PyTorch) : `cam_from_features` ci-dessous.
Le test tests/test_xai.py verifie cette egalite.

Limite : une carte d'activation montre ou le reseau puise les features qui
font monter le score, ce n'est pas une explication fidele de son raisonnement.
"""

import numpy as np
import torch


def normalize_map(cam):
    """ReLU puis normalisation dans [0, 1] (carte nulle si tout est negatif)."""
    cam = np.maximum(np.asarray(cam, dtype=np.float64), 0)
    peak = cam.max()
    return cam / peak if peak > 0 else cam


def cam_from_features(features, fc_weight, class_idx):
    """CAM en NumPy : features (K, H, W) de layer4, fc_weight (num_classes, K)."""
    return normalize_map(np.tensordot(fc_weight[class_idx], features, axes=1))


class GradCAM:
    """Grad-CAM par hooks sur une couche cible (layer4 pour le ResNet50).

    Fonctionne aussi quand le backbone est gele : l'entree est marquee
    requires_grad pour que le graphe remonte jusqu'aux activations."""

    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.activations = None
        self.gradients = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activations),
            target_layer.register_full_backward_hook(self._save_gradients),
        ]

    def _save_activations(self, module, inputs, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def __call__(self, image, class_idx=None):
        """image (1, 3, H, W) -> (carte (h, w) dans [0, 1], classe, logits)."""
        x = image.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = int(logits.argmax(1))
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
        alpha = self.gradients[0].mean(dim=(1, 2))
        cam = torch.einsum("k,khw->hw", alpha, self.activations[0])
        return normalize_map(cam.detach().cpu().numpy()), class_idx, logits.detach()

    def remove(self):
        for handle in self._handles:
            handle.remove()
