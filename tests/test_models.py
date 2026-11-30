"""Tests des architectures : gel / degel du dernier quart, groupes de LR, mode
train (BatchNorm gelees en eval) et early stopping. Poids aleatoires (pas de
telechargement), CPU."""

import pytest
import torch
from torch import nn

from src.models.architecture import (
    build_model,
    count_parameters,
    param_groups,
    set_train_mode,
)
from src.models.train import EarlyStopping

# Nombre de parametres entrainables attendus (10 classes), fixes par l'architecture.
EXPECTED_TRAINABLE = {
    ("resnet50", "linear_probe"): 2048 * 10 + 10,
    ("resnet50", "partial"): 14_985_226,
    ("vit_b_16", "linear_probe"): 768 * 10 + 10,
    ("vit_b_16", "partial"): 21_272_842,
}


@pytest.fixture(scope="module", params=list(EXPECTED_TRAINABLE), ids="-".join)
def built(request):
    arch, strategy = request.param
    return arch, strategy, build_model(arch, strategy, 10, pretrained=False)


def test_trainable_parameters(built):
    arch, strategy, model = built
    _, trainable = count_parameters(model)
    assert trainable == EXPECTED_TRAINABLE[(arch, strategy)]


def test_output_shape(built):
    _, _, model = built
    with torch.no_grad():
        assert model.eval()(torch.zeros(1, 3, 224, 224)).shape == (1, 10)


def test_param_groups_cover_exactly_the_trainable_parameters(built):
    arch, strategy, model = built
    groups = param_groups(model, arch, strategy, lr_head=1e-3, lr_backbone=1e-5)
    grouped = [p for g in groups for p in g["params"]]
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(grouped) == len(trainable)
    assert {id(p) for p in grouped} == {id(p) for p in trainable}
    lrs = {g["name"]: g["lr"] for g in groups}
    expected = {"head": 1e-3}
    if strategy == "partial":
        expected["backbone"] = 1e-5
    assert lrs == expected


def test_vit_partial_unfreezes_blocks_10_to_12_and_final_norm():
    model = build_model("vit_b_16", "partial", 10, pretrained=False)
    for i, block in enumerate(model.encoder.layers):
        unfrozen = all(p.requires_grad for p in block.parameters())
        assert unfrozen == (i >= 9), f"bloc {i + 1}"
    assert all(p.requires_grad for p in model.encoder.ln.parameters())
    assert not model.encoder.pos_embedding.requires_grad
    assert not model.class_token.requires_grad


@pytest.mark.parametrize("strategy", ["linear_probe", "partial"])
def test_frozen_batchnorm_stays_in_eval(strategy):
    model = build_model("resnet50", strategy, 10, pretrained=False)
    set_train_mode(model, "resnet50", strategy)
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm2d):
            frozen = not any(p.requires_grad for p in module.parameters())
            assert module.training == (not frozen), name
    assert model.fc.training


def test_frozen_batchnorm_statistics_are_not_updated():
    model = build_model("resnet50", "linear_probe", 10, pretrained=False)
    set_train_mode(model, "resnet50", "linear_probe")
    before = model.bn1.running_mean.clone()
    model(torch.randn(2, 3, 64, 64))
    assert torch.equal(before, model.bn1.running_mean)


def test_unknown_config_is_rejected():
    with pytest.raises(ValueError):
        build_model("swin_t", "partial", 10, pretrained=False)
    with pytest.raises(ValueError):
        build_model("resnet50", "full", 10, pretrained=False)


def test_early_stopping_keeps_best_epoch_and_stops_after_patience():
    stopper = EarlyStopping(patience=3)
    history = [0.50, 0.60, 0.60, 0.59, 0.58, 0.70]
    stopped = None
    for epoch, value in enumerate(history, start=1):
        stopper.step(value, epoch)
        if stopper.should_stop:
            stopped = epoch
            break
    assert stopper.best_epoch == 2  # egalite (0.60) = pas d'amelioration
    assert stopped == 5
