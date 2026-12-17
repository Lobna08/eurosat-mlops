"""Tests de la comparaison : McNemar exact, selection sur la validation, regle INT8."""

import pytest
import torch

from src.models.compare import mcnemar_exact, select_best
from src.models.export_onnx import (
    check_equivalence,
    eval_indices,
    int8_decision,
    int8_variants,
)


def test_mcnemar_exact_known_value():
    # 10 images ou seul A a raison, 0 ou seul B a raison : p = 2 * (1/2)^10
    a = [1] * 10 + [1] * 50 + [0] * 5
    b = [0] * 10 + [1] * 50 + [0] * 5
    result = mcnemar_exact(a, b)
    assert result["b_a_only_correct"] == 10 and result["c_b_only_correct"] == 0
    assert result["p_value"] == pytest.approx(2 / 1024)


def test_mcnemar_symmetric_and_no_discordance():
    a, b = [1, 0, 1, 0], [0, 1, 0, 1]
    assert mcnemar_exact(a, b)["p_value"] == mcnemar_exact(b, a)["p_value"] == 1.0
    assert mcnemar_exact([1, 0, 1], [1, 0, 1])["p_value"] == 1.0


def test_selection_uses_validation_not_test():
    rows = [
        {
            "config": "a",
            "best_val_f1_macro": 0.97,
            "test_f1_macro": 0.90,
            "onnx_fp32_latency_ms_b1": 50,
        },
        {
            "config": "b",
            "best_val_f1_macro": 0.96,
            "test_f1_macro": 0.99,
            "onnx_fp32_latency_ms_b1": 10,
        },
    ]
    assert select_best(rows) == "a"


def test_selection_tie_breaks_on_latency():
    rows = [
        {"config": "a", "best_val_f1_macro": 0.97, "onnx_fp32_latency_ms_b1": 50},
        {"config": "b", "best_val_f1_macro": 0.97, "onnx_fp32_latency_ms_b1": 10},
    ]
    assert select_best(rows) == "b"


@pytest.mark.parametrize(
    "f1_int8, lat_int8, accepted",
    [
        (0.955, 40.0, 1),  # perte 0.5 pt, 20 % plus rapide
        (0.945, 40.0, 0),  # perte 1.5 pt
        (0.960, 48.0, 0),  # 4 % plus rapide seulement
        (0.960, 60.0, 0),  # plus lent
    ],
)
def test_int8_rule(f1_int8, lat_int8, accepted):
    decision = int8_decision(0.960, f1_int8, 50.0, lat_int8, 0.01, 0.10)
    assert decision["int8_accepted"] == accepted


def test_eval_indices_full_test_by_default():
    labels = [0, 1] * 10
    assert list(eval_indices(labels, None, 42)) == list(range(20))
    sub = eval_indices(labels, 10, 42)
    assert len(sub) == 10 and sorted(sub) == list(sub)


class _FakeSession:
    """Session ONNX factice : renvoie les sorties PyTorch decalees de `delta`."""

    def __init__(self, wrapper, delta):
        self.wrapper, self.delta = wrapper, delta

    def run(self, _, feeds):
        logits, aux = self.wrapper(torch.from_numpy(feeds["image"]))
        return logits.numpy() + self.delta, aux.numpy()


def _equivalence_setup(scale):
    torch.manual_seed(0)
    images = torch.randn(12, 4)
    labels = torch.arange(12) % 3

    def wrapper(x):
        return (x[:, :3].abs() + 1) * scale, x

    return wrapper, [(images[:6], labels[:6]), (images[6:], labels[6:])]


def test_equivalence_relative_tolerance_on_large_logits():
    # Logits ~1e3 : un ecart de 5e-3 depasse atol=1e-4 seul mais pas atol + rtol*|ref|
    wrapper, loader = _equivalence_setup(scale=1e3)
    shifted = _FakeSession(wrapper, delta=5e-3)
    result, y_true, pred = check_equivalence(wrapper, shifted, loader, 1e-4, 1e-4, 1e-4)
    assert result["equiv_same_class_rate"] == 1.0 and len(pred) == len(y_true) == 12
    assert result["equiv_f1_macro_onnx"] == result["equiv_f1_macro_torch_cpu"]


def test_equivalence_fails_outside_allclose():
    wrapper, loader = _equivalence_setup(scale=1.0)
    with pytest.raises(ValueError, match="atol"):
        check_equivalence(
            wrapper, _FakeSession(wrapper, 1e-2), loader, 1e-4, 1e-4, 1e-4
        )


def test_int8_variants_resnet_matmul_only():
    assert int8_variants("resnet50") == {
        "int8": None,
        "int8_matmul": ["MatMul", "Gemm"],
    }
    assert int8_variants("vit_b_16") == {"int8": None}
