"""
Definition des reseaux : ResNet50 (baseline CNN) et ViT-B/16, pre-entraines ImageNet.

Deux strategies de transfert, identiques pour les deux architectures :
  - linear_probe : backbone gele, seule la tete lineaire est entrainee ;
  - partial      : degel du dernier quart du reseau + tete
                   (ResNet50 : layer4 + fc ; ViT-B/16 : blocs 10-12 + norme finale
                   + tete).
Le backbone degele a son propre learning rate (plus faible que celui de la tete).
"""

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, resnet50, vit_b_16

ARCHS = ("resnet50", "vit_b_16")
STRATEGIES = ("linear_probe", "partial")
WEIGHTS = {
    "resnet50": ResNet50_Weights.IMAGENET1K_V2,
    "vit_b_16": ViT_B_16_Weights.IMAGENET1K_V1,
}
# ViT-B/16 a 12 blocs d'encodeur : le dernier quart = 3 blocs (10, 11, 12).
VIT_PARTIAL_BLOCKS = 3


def config_name(arch, strategy):
    return f"{arch}_{strategy}"


def check_config(arch, strategy):
    if arch not in ARCHS:
        raise ValueError(f"Architecture inconnue : {arch} (attendu : {ARCHS})")
    if strategy not in STRATEGIES:
        raise ValueError(f"Strategie inconnue : {strategy} (attendu : {STRATEGIES})")


def head_modules(model, arch):
    """Tete de classification (toujours entrainee)."""
    return [model.fc] if arch == "resnet50" else [model.heads]


def unfrozen_backbone_modules(model, arch, strategy):
    """Partie du backbone degelee (vide en linear probe)."""
    if strategy == "linear_probe":
        return []
    if arch == "resnet50":
        return [model.layer4]
    blocks = list(model.encoder.layers)
    assert len(blocks) == 12, "ViT-B/16 attendu (12 blocs)"
    return blocks[-VIT_PARTIAL_BLOCKS:] + [model.encoder.ln]


def trainable_modules(model, arch, strategy):
    return head_modules(model, arch) + unfrozen_backbone_modules(model, arch, strategy)


def build_model(arch, strategy, num_classes, pretrained=True):
    """Modele ImageNet, tete remplacee par num_classes sorties, gel applique.

    pretrained=False : poids aleatoires (tests unitaires, evite le telechargement)."""
    check_config(arch, strategy)
    weights = WEIGHTS[arch] if pretrained else None
    if arch == "resnet50":
        model = resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        model = vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

    for param in model.parameters():
        param.requires_grad = False
    for module in trainable_modules(model, arch, strategy):
        for param in module.parameters():
            param.requires_grad = True
    return model


def param_groups(model, arch, strategy, lr_head, lr_backbone):
    """Deux groupes de learning rate pour l'optimiseur : tete et backbone degele."""
    groups = [
        {
            "name": "head",
            "params": [p for m in head_modules(model, arch) for p in m.parameters()],
            "lr": lr_head,
        }
    ]
    backbone = unfrozen_backbone_modules(model, arch, strategy)
    if backbone:
        groups.append(
            {
                "name": "backbone",
                "params": [p for m in backbone for p in m.parameters()],
                "lr": lr_backbone,
            }
        )
    return groups


def set_train_mode(model, arch, strategy):
    """Mode train sur les seuls modules entraines, eval partout ailleurs.

    Les BatchNorm des couches gelees restent en eval : leurs statistiques ImageNet
    (running mean/var) ne sont pas modifiees par nos batchs. En degel partiel, les
    BatchNorm de layer4 sont entrainees normalement."""
    model.eval()
    for module in trainable_modules(model, arch, strategy):
        module.train()
    return model


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_trained_model(arch, strategy, num_classes, weights_path):
    """Recharge un modele entraine (state_dict) sur CPU, en mode eval."""
    model = build_model(arch, strategy, num_classes, pretrained=False)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval()
