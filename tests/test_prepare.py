"""Unit test cho data/prepare.py (W2-03)."""
import csv
import zipfile
from pathlib import Path

import cv2
import numpy as np

from data.label_mapping import CS_LABELID_TO_TRAINID
from data.prepare import prepare_bdd100k, prepare_cityscapes, zip_processed


def test_prepare_cityscapes_and_bdd_and_zip(tmp_path: Path):
    # 1. Tạo dữ liệu giả Cityscapes 2048x1024
    cs_root = tmp_path / "cityscapes"
    for split in ("train", "val"):
        (cs_root / "leftImg8bit" / split / "aachen").mkdir(parents=True)
        (cs_root / "gtFine" / split / "aachen").mkdir(parents=True)
        img = np.zeros((1024, 2048, 3), dtype=np.uint8)
        lbl = np.full((1024, 2048), 255, dtype=np.uint8)
        for idx, raw_id in enumerate(sorted(CS_LABELID_TO_TRAINID)):
            lbl[idx * 20 : (idx + 1) * 20, :200] = raw_id
        cv2.imwrite(str(cs_root / "leftImg8bit" / split / "aachen" / "aachen_000000_000019_leftImg8bit.png"), img)
        cv2.imwrite(str(cs_root / "gtFine" / split / "aachen" / "aachen_000000_000019_gtFine_labelIds.png"), lbl)

    # 2. Tạo dữ liệu giả BDD100K 1280x720 + 1 ảnh dọc + 1 ảnh exclude
    bdd_root = tmp_path / "bdd100k"
    for split in ("train", "val"):
        (bdd_root / "images" / "10k" / split).mkdir(parents=True)
        (bdd_root / "labels" / "sem_seg" / "masks" / split).mkdir(parents=True)

    # Train: 1 ảnh ngang chuẩn, 1 ảnh dọc chưa xoay (720x1280 -> ccw), 1 ảnh exclude
    cv2.imwrite(str(bdd_root / "images" / "10k" / "train" / "ok1.jpg"), np.zeros((720, 1280, 3), dtype=np.uint8))
    cv2.imwrite(str(bdd_root / "images" / "10k" / "train" / "rot1.jpg"), np.zeros((1280, 720, 3), dtype=np.uint8))
    cv2.imwrite(str(bdd_root / "images" / "10k" / "train" / "excl1.jpg"), np.zeros((1280, 720, 3), dtype=np.uint8))

    bdd_lbl = np.full((720, 1280), 255, dtype=np.uint8)
    for c in range(19):
        bdd_lbl[c * 15 : (c + 1) * 15, :150] = c
    for stem in ("ok1", "rot1", "excl1"):
        cv2.imwrite(str(bdd_root / "labels" / "sem_seg" / "masks" / "train" / f"{stem}.png"), bdd_lbl)

    # Val: 1 ảnh chuẩn, 1 ảnh exclude
    cv2.imwrite(str(bdd_root / "images" / "10k" / "val" / "v_ok.jpg"), np.zeros((720, 1280, 3), dtype=np.uint8))
    cv2.imwrite(str(bdd_root / "images" / "10k" / "val" / "v_excl.jpg"), np.zeros((1280, 720, 3), dtype=np.uint8))
    cv2.imwrite(str(bdd_root / "labels" / "sem_seg" / "masks" / "val" / "v_ok.png"), bdd_lbl)
    cv2.imwrite(str(bdd_root / "labels" / "sem_seg" / "masks" / "val" / "v_excl.png"), bdd_lbl)

    fixes = tmp_path / "rotation_fixes.csv"
    with open(fixes, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "split", "action"])
        w.writerow(["rot1", "train", "ccw"])
        w.writerow(["excl1", "train", "exclude"])
        w.writerow(["v_excl", "val", "exclude"])

    out_dir = tmp_path / "data_proc"
    cs_res = prepare_cityscapes(cs_root, out_dir, log_every=0)
    bdd_res = prepare_bdd100k(bdd_root, out_dir, fixes_csv=fixes, log_every=0)

    assert cs_res["train"]["count"] == 1 and cs_res["train"]["size_wh"] == [1024, 512]
    assert set(cs_res["train"]["unique_labels"]) == set(range(19)) | {255}
    assert bdd_res["train"]["count"] == 2 and bdd_res["train"]["excluded_count"] == 1
    assert bdd_res["val"]["count"] == 1 and bdd_res["val"]["excluded_count"] == 1

    zip_path = tmp_path / "data_proc.zip"
    size_mb = zip_processed(out_dir, zip_path)
    assert size_mb > 0 and zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "data_proc/cityscapes_1024x512/train/lbl/aachen_000000_000019.png" in names
        assert "data_proc/bdd100k_1024x576/train/img/rot1.jpg" in names
        assert "data_proc/bdd100k_1024x576/train/img/excl1.jpg" not in names
