"""Test 16 (5.7): 5 khóa mô hình ra (B,19,H,W). Chạy CPU, không tải trọng số."""
import pytest
import torch

from models.factory import MODEL_NAMES, build, forward_logits, param_groups


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_shape(name):
    model = build(name, pretrained=False).eval()
    with torch.no_grad():
        out = forward_logits(model, torch.randn(2, 3, 64, 96))
    assert tuple(out.shape) == (2, 19, 64, 96)
    groups = param_groups(model, 1e-4, 1e-3)
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]
