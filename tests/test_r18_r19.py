import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch
import yaml

import evaluate
from data.cityscapes import CityscapesDataset
from results import aggregate
from train import compute_loss, load_config


def _write_dummy_pair(root: Path, folder: str, split_dir: str, stem: str, h: int, w: int):
    img_d = root / folder / split_dir / "img"
    lbl_d = root / folder / split_dir / "lbl"
    img_d.mkdir(parents=True, exist_ok=True)
    lbl_d.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(img_d / f"{stem}.jpg"), np.zeros((h, w, 3), dtype=np.uint8))
    cv2.imwrite(str(lbl_d / f"{stem}.png"), np.zeros((h, w), dtype=np.uint8))


def test_cityscapes_cs_dir_override_and_default(tmp_path):
    sp = tmp_path / "splits"
    sp.mkdir()
    (sp / "cs_train_core.txt").write_text("s0\n", encoding="utf-8")
    _write_dummy_pair(tmp_path, "cityscapes_1024x512", "train", "s0", 512, 1024)
    _write_dummy_pair(tmp_path, "cityscapes_768x384", "train", "s0", 384, 768)

    ds_def = CityscapesDataset(proc_dir=tmp_path, split="cs_train_core", splits_dir=sp, augment=False, target_hw=(512, 1024))
    assert ds_def[0][0].shape == (3, 512, 1024)

    ds_768 = CityscapesDataset(
        proc_dir=tmp_path, split="cs_train_core", splits_dir=sp, augment=False,
        target_hw=(384, 768), crop_hw=(384, 768), cs_dir="cityscapes_768x384",
    )
    assert ds_768.img_dir == tmp_path / "cityscapes_768x384" / "train" / "img"
    assert ds_768[0][0].shape == (3, 384, 768)


def test_ohem_ce_dice_loss_and_config(tmp_path):
    class _Dummy(torch.nn.Module):
        def __init__(self, out):
            super().__init__()
            self.out = out

        def forward(self, x):
            return self.out

    torch.manual_seed(7)
    logits = torch.randn(2, 19, 16, 32, requires_grad=True)
    lbl = torch.randint(0, 19, (2, 16, 32))
    lbl[:, :2, :] = 255
    x = torch.zeros(2, 3, 16, 32)
    m = _Dummy(logits)

    l_ohem = compute_loss(m, x, lbl, loss_cfg={"name": "ohem_ce", "thresh": 0.7, "min_kept_ratio": 0.0625})
    l_dice = compute_loss(m, x, lbl, loss_cfg={"name": "ce_dice", "ce_weight": 0.0, "dice_weight": 1.0, "smooth": 1.0})
    l_both = compute_loss(
        m, x, lbl,
        loss_cfg={"name": "ohem_ce_dice", "ohem_weight": 1.0, "dice_weight": 1.0, "smooth": 1.0, "thresh": 0.7, "min_kept_ratio": 0.0625},
    )
    assert torch.allclose(l_both, l_ohem + l_dice, atol=1e-6)
    l_both.backward()
    assert torch.isfinite(logits.grad).all()

    lbl_all_ign = torch.full((2, 16, 32), 255, dtype=torch.long)
    assert compute_loss(_Dummy(logits.detach().requires_grad_(True)), x, lbl_all_ign, loss_cfg={"name": "ohem_ce_dice"}).item() == 0.0

    cfg_path = Path("configs/exp/E7-segformer_b1-cs-full1024x512-ohem_ce_dice-s42.yaml")
    cfg = load_config(cfg_path)
    assert cfg["loss"]["name"] == "ohem_ce_dice"

    bad = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    bad["loss"]["thresh"] = 1.5
    bad_p = tmp_path / "bad.yaml"
    bad_p.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(bad_p)


def test_eval_s075_load_and_pad_crop(tmp_path):
    sp = tmp_path / "bdd_val.txt"
    sp.write_text("b0\n", encoding="utf-8")
    _write_dummy_pair(tmp_path, "bdd100k_768x432", "val", "b0", 432, 768)
    _write_dummy_pair(tmp_path, "bdd100k_1024x576", "val", "b0", 576, 1024)

    items = evaluate.load_eval_items("bdd_val_s075", tmp_path, split_file=sp)
    assert len(items) == 1
    assert "bdd100k_768x432" in str(items[0][1])
    assert "bdd100k_1024x576" in str(items[0][2])

    class _ShapeCheckModel(torch.nn.Module):
        def forward(self, x):
            assert x.shape[-2] % 32 == 0 and x.shape[-1] % 32 == 0
            return torch.zeros(x.shape[0], 19, x.shape[-2], x.shape[-1])

    out_dir = tmp_path / "out"
    args = evaluate.build_parser().parse_args([
        "--run_id", "E7-segformer_b1-cs-resize768x384-s42",
        "--ckpt", "dummy.pt",
        "--eval_set", "bdd_val_s075",
        "--out", str(out_dir),
        "--proc_dir", str(tmp_path),
        "--split_file", str(sp),
        "--device", "cpu",
    ])
    with patch("evaluate.load_pytorch_model", return_value=(_ShapeCheckModel(), "segformer_b1", 16000)):
        evaluate.run_evaluation(args)

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["eval_set"] == "bdd_val_s075"
    assert summary["eval_input_hw"] == [432, 768]
    assert summary["eval_pad_hw"] == [16, 0]
    assert summary["eval_gt_hw"] == [576, 1024]


def test_aggregate_bdd_val_s075_matches_bdd_val():
    if not Path("data/meta/bdd_attr_val.csv").is_file():
        pytest.skip("Thieu data/meta/bdd_attr_val.csv")
    assert aggregate.load_bdd_attributes("data/meta", "bdd_val_s075") == aggregate.load_bdd_attributes("data/meta", "bdd_val")