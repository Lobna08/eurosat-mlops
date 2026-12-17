"""Tests du XAI : Grad-CAM = CAM pour la tete GAP -> fc du ResNet50, et
Attention Rollout du ViT (wrapper fidele au modele, proprietes de la carte).
Poids aleatoires, CPU."""

import numpy as np
import pytest
import torch

from src.models.architecture import build_model
from src.models.export_onnx import LogitsAndFeatures, export_fp32
from src.utils.attention_rollout import ViTWithAttentions, attention_rollout
from src.utils.gradcam import GradCAM, cam_from_features, normalize_map


@pytest.fixture(scope="module")
def resnet():
    torch.manual_seed(0)
    return build_model("resnet50", "linear_probe", 10, pretrained=False).eval()


@pytest.fixture(scope="module")
def vit():
    torch.manual_seed(0)
    return build_model("vit_b_16", "linear_probe", 10, pretrained=False).eval()


def test_gradcam_equals_cam_for_gap_fc_head(resnet):
    image = torch.randn(1, 3, 224, 224)
    gradcam = GradCAM(resnet, resnet.layer4)
    grad_map, class_idx, _ = gradcam(image)
    gradcam.remove()

    with torch.no_grad():
        _, features = LogitsAndFeatures(resnet)(image)
    cam = cam_from_features(
        features[0].numpy(), resnet.fc.weight.detach().numpy(), class_idx
    )
    assert grad_map.shape == cam.shape == (7, 7)
    np.testing.assert_allclose(grad_map, cam, atol=1e-5)


def test_gradcam_works_with_frozen_backbone(resnet):
    assert not any(p.requires_grad for p in resnet.layer4.parameters())
    gradcam = GradCAM(resnet, resnet.layer4)
    grad_map, _, _ = gradcam(torch.randn(1, 3, 224, 224), class_idx=3)
    gradcam.remove()
    assert 0.0 <= grad_map.min() and grad_map.max() <= 1.0


def test_normalize_map_handles_all_negative():
    assert np.array_equal(normalize_map(-np.ones((2, 2))), np.zeros((2, 2)))


def test_vit_wrapper_matches_torchvision_forward(vit):
    image = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        expected = vit(image)
        logits, attentions = ViTWithAttentions(vit)(image)
    torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)
    assert attentions.shape == (2, 12, 197, 197)
    torch.testing.assert_close(
        attentions.sum(-1), torch.ones(2, 12, 197), atol=1e-5, rtol=1e-5
    )


def test_vit_onnx_export_keeps_dynamic_batch(vit, tmp_path):
    """Non-regression : l'ONNX du ViT doit accepter un batch different de 1."""
    import onnxruntime as ort

    wrapper = ViTWithAttentions(vit).eval()
    path = tmp_path / "vit.onnx"
    export_fp32(wrapper, "attentions", 224, 18, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    image = torch.randn(3, 3, 224, 224)
    logits, attentions = session.run(None, {"image": image.numpy()})
    with torch.no_grad():
        expected_logits, expected_attentions = wrapper(image)
    assert logits.shape == (3, 10) and attentions.shape == (3, 12, 197, 197)
    np.testing.assert_allclose(logits, expected_logits.numpy(), atol=1e-4)
    np.testing.assert_allclose(attentions, expected_attentions.numpy(), atol=1e-4)


def test_rollout_of_real_attentions(vit):
    with torch.no_grad():
        _, attentions = ViTWithAttentions(vit)(torch.randn(1, 3, 224, 224))
    heatmap = attention_rollout(attentions[0].numpy())
    assert heatmap.shape == (14, 14)
    assert heatmap.min() >= 0 and np.isclose(heatmap.max(), 1.0)


def test_rollout_follows_a_single_attended_patch():
    """Si le CLS regarde toujours le patch 5, la carte doit culminer sur ce patch."""
    tokens, layers = 1 + 16, 3
    attention = np.full((tokens, tokens), 1.0 / tokens)
    attention[0] = 0.0
    attention[0, 1 + 5] = 1.0
    heatmap = attention_rollout(np.stack([attention] * layers))
    assert heatmap.shape == (4, 4)
    assert np.argmax(heatmap) == 5


def test_rollout_rejects_non_square_grid():
    with pytest.raises(ValueError):
        attention_rollout(np.stack([np.eye(6) / 1.0]))
