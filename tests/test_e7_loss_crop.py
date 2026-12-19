"""Unit tests cho E7: ce_dice, ohem_ce, parse_crop_hw, va cac config E7."""
from pathlib import Path

import pytest
import torch

import train as T


class _DummyModel(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = torch.nn.Parameter(logits)

    def forward(self, x):
        return self.logits


def test_ce_dice_finite_and_backward():
    logits = torch.randn(2, 19, 16, 16, requires_grad=True)
    m = _DummyModel(logits)
    lbl = torch.randint(0, 19, (2, 16, 16))
    lbl[0, :4, :4] = 255
    loss = T.compute_loss(m, torch.zeros(2, 3, 16, 16), lbl, 255, {"name": "ce_dice", "ce_weight": 1.0, "dice_weight": 1.0, "smooth": 1.0})
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert m.logits.grad is not None and torch.isfinite(m.logits.grad).all()


def test_ce_dice_all_ignore_zero():
    m = _DummyModel(torch.randn(1, 19, 8, 8))
    lbl = torch.full((1, 8, 8), 255)
    loss = T.compute_loss(m, torch.zeros(1, 3, 8, 8), lbl, 255, {"name": "ce_dice"})
    assert loss.item() == 0.0


def test_ohem_ce_finite_and_backward():
    logits = torch.randn(2, 19, 16, 16, requires_grad=True)
    m = _DummyModel(logits)
    lbl = torch.randint(0, 19, (2, 16, 16))
    lbl[1, -4:, -4:] = 255
    loss = T.compute_loss(m, torch.zeros(2, 3, 16, 16), lbl, 255, {"name": "ohem_ce", "thresh": 0.7, "min_kept_ratio": 0.0625})
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    assert m.logits.grad is not None and torch.isfinite(m.logits.grad).all()


def test_ohem_ce_all_ignore_zero():
    m = _DummyModel(torch.randn(1, 19, 8, 8))
    lbl = torch.full((1, 8, 8), 255)
    loss = T.compute_loss(m, torch.zeros(1, 3, 8, 8), lbl, 255, {"name": "ohem_ce", "thresh": 0.7, "min_kept_ratio": 0.0625})
    assert loss.item() == 0.0


def test_parse_crop_hw():
    assert T.parse_crop_hw(512) == (512, 512)
    assert T.parse_crop_hw([384, 768]) == (384, 768)
    with pytest.raises(ValueError):
        T.parse_crop_hw([384, 768, 3])


def test_load_e7_configs():
    for fname in (
        "E7-segformer_b0-cs-ce_dice-s42.yaml",
        "E7-segformer_b0-cs-ohem_ce-s42.yaml",
        "E7-segformer_b1-cs-768x384-s42.yaml",
    ):
        cfg = T.load_config(Path("configs/exp") / fname)
        assert cfg["exp"] == "E7"


def test_r18_rect_aug_tuple():
    import numpy as np
    import random
    from data.dataset_utils import apply_light_aug_d5

    rgb = np.zeros((512, 1024, 3), dtype=np.uint8)
    mask = np.zeros((512, 1024), dtype=np.uint8)
    out_rgb, out_m = apply_light_aug_d5(rgb, mask, target_hw=(384, 768), rng=random.Random(42))
    assert out_rgb.shape[:2] == (384, 768)
    assert out_m.shape[:2] == (384, 768)

def test_monitor_disables_grad():
    import torch
    captured = {}

    class _SpyModel(torch.nn.Module):
        def forward(self, x):
            captured["grad"] = torch.is_grad_enabled()
            return torch.zeros(x.shape[0], 19, x.shape[2], x.shape[3])

    loader = [(torch.zeros(1, 3, 8, 8), torch.zeros(1, 8, 8, dtype=torch.long))]
    T.monitor(_SpyModel(), loader, torch.device("cpu"), amp=False)
    assert captured["grad"] is False
