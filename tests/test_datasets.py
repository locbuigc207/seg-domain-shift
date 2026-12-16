"""Unit test cho CityscapesDataset, BDD100KDataset và aug nhẹ D5 pad 255 (W2-05)."""
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from data.bdd100k import BDD100KDataset
from data.cityscapes import CityscapesDataset
from data.dataset_utils import apply_light_aug_d5, render_overlay, to_normalized_tensors


def _setup_mock_proc(tmp_path: Path) -> tuple[Path, Path]:
    proc_dir = tmp_path / "data_proc"
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir(parents=True)

    # Cityscapes: 1024x512 (W x H) -> mảng (512, 1024)
    cs_base = proc_dir / "cityscapes_1024x512" / "train"
    (cs_base / "img").mkdir(parents=True)
    (cs_base / "lbl").mkdir(parents=True)
    # Tạo ảnh BGR thuần đỏ (B=0, G=0, R=255) để kiểm tra BGR -> RGB
    bgr_red = np.zeros((512, 1024, 3), dtype=np.uint8)
    bgr_red[:, :, 2] = 255
    mask_cs = np.full((512, 1024), 255, dtype=np.uint8)
    mask_cs[:200, :400] = 0
    mask_cs[200:400, 400:800] = 13
    cv2.imwrite(str(cs_base / "img" / "aachen_000000_000019.jpg"), bgr_red)
    cv2.imwrite(str(cs_base / "lbl" / "aachen_000000_000019.png"), mask_cs)
    (splits_dir / "cs_train_core.txt").write_text("aachen_000000_000019\n", encoding="utf-8")

    # BDD100K: 1024x576 (W x H) -> mảng (576, 1024)
    bdd_base = proc_dir / "bdd100k_1024x576" / "val"
    (bdd_base / "img").mkdir(parents=True)
    (bdd_base / "lbl").mkdir(parents=True)
    bgr_blue = np.zeros((576, 1024, 3), dtype=np.uint8)
    bgr_blue[:, :, 0] = 255
    mask_bdd = np.full((576, 1024), 255, dtype=np.uint8)
    mask_bdd[:300, :] = 10
    mask_bdd[300:, :] = 0
    cv2.imwrite(str(bdd_base / "img" / "bdd_val_001.jpg"), bgr_blue)
    cv2.imwrite(str(bdd_base / "lbl" / "bdd_val_001.png"), mask_bdd)
    (splits_dir / "bdd_val.txt").write_text("bdd_val_001\n", encoding="utf-8")

    return proc_dir, splits_dir


def test_datasets_bgr_to_rgb_and_imagenet_norm(tmp_path: Path):
    proc_dir, splits_dir = _setup_mock_proc(tmp_path)

    cs_ds = CityscapesDataset(proc_dir=proc_dir, split="cs_train_core", splits_dir=splits_dir, augment=False)
    img_t, mask_t = cs_ds[0]
    assert img_t.shape == (3, 512, 1024) and img_t.dtype == torch.float32
    assert mask_t.shape == (512, 1024) and mask_t.dtype == torch.int64
    # Kênh 0 (R) phải dương lớn (~(1 - 0.485)/0.229 = 2.25), kênh 2 (B) âm (~(0 - 0.406)/0.225 = -1.80)
    assert float(img_t[0].mean()) > 2.0
    assert float(img_t[2].mean()) < -1.5

    bdd_ds = BDD100KDataset(proc_dir=proc_dir, split="bdd_val", splits_dir=splits_dir, augment=False)
    b_img, b_mask, stem = bdd_ds.get_with_id(0)
    assert stem == "bdd_val_001"
    assert b_img.shape == (3, 576, 1024) and b_mask.shape == (576, 1024)
    # Kênh 2 (B) phải dương lớn (~(1 - 0.406)/0.225 = 2.64)
    assert float(b_img[2].mean()) > 2.4

    vis = render_overlay(b_img, b_mask, title="test")
    assert vis.shape[1] == 2048 and vis.shape[2] == 3


def test_light_aug_d5_pads_mask_with_255():
    rgb = np.full((512, 1024, 3), 128, dtype=np.uint8)
    mask = np.zeros((512, 1024), dtype=np.uint8)  # Toàn bộ lớp 0 (road)
    # Ép scale < 1.0 (0.8..0.8) để kiểm tra phần viền đệm bắt buộc phải có giá trị 255
    aug_rgb, aug_mask = apply_light_aug_d5(
        rgb, mask, target_hw=(512, 512), rng=random.Random(7), scale_range=(0.5, 0.5)
    )
    assert aug_rgb.shape == (256, 512, 3)  # chưa đệm
    img_t, mask_t = to_normalized_tensors(aug_rgb, aug_mask, pad_to=(512, 512))
    assert img_t.shape == (3, 512, 512) and mask_t.shape == (512, 512)
    assert torch.all(img_t[:, 256:, :] == 0), "D5: ảnh đệm 0 SAU chuẩn hóa"
    assert torch.all(mask_t[256:, :] == 255) and torch.all(mask_t[:256, :] == 0)
