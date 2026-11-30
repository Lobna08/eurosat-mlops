"""Tests de la comparaison : McNemar exact, selection sur la validation, regle INT8."""

import pytest

from src.models.compare import mcnemar_exact, select_best
from src.models.export_onnx import eval_indices, int8_decision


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
