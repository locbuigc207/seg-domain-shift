"""Unit test cho data/check_bdd100k.py (W2-02)."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image

from data.check_bdd100k import check_bdd100k


def _make_fake_bdd(tmp_path: Path, bad_label: bool = False, missing_class: bool = False) -> tuple[Path, Path, Path]:
    root = tmp_path / "bdd100k"
    for split, n in (("train", 3), ("val", 2)):
        (root / "images" / "10k" / split).mkdir(parents=True)
        (root / "labels" / "sem_seg" / "masks" / split).mkdir(parents=True)

    # Tạo 2 ảnh train hợp lệ + 1 ảnh bị loại; 1 ảnh val hợp lệ + 1 ảnh bị loại
    samples = [
        ("train", "img_ok_1", True),
        ("train", "img_ok_2", True),
        ("train", "img_bad_excl", False),
        ("val", "val_ok_1", True),
        ("val", "val_bad_excl", False),
    ]
    for split, stem, valid in samples:
        w, h = (1280, 720) if valid else (720, 1280)
        Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8)).save(root / "images" / "10k" / split / f"{stem}.jpg")
        mask = np.full((h, w), 255, dtype=np.uint8)
        if valid:
            max_c = 18 if missing_class else 19
            for c in range(max_c):
                mask[c * 10 : (c + 1) * 10, :100] = c
            if bad_label and stem == "img_ok_1":
                mask[0, 0] = 99
        Image.fromarray(mask).save(root / "labels" / "sem_seg" / "masks" / split / f"{stem}.png")

    fixes_csv = tmp_path / "rotation_fixes.csv"
    with open(fixes_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "split", "action"])
        w.writerow(["img_ok_1", "train", "ccw"])
        w.writerow(["img_bad_excl", "train", "exclude"])
        w.writerow(["val_bad_excl", "val", "exclude"])

    attrs_csv = tmp_path / "attributes.csv"
    with open(attrs_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "split100k", "weather", "timeofday", "scene"])
        w.writerow(["img_ok_1.jpg", "train", "clear", "daytime", "city street"])
        w.writerow(["val_ok_1.jpg", "train", "rainy", "night", "highway"])

    return root, attrs_csv, fixes_csv


def test_check_bdd100k_passes_and_excludes(tmp_path: Path):
    root, attrs_csv, fixes_csv = _make_fake_bdd(tmp_path)
    rep = check_bdd100k(root, attrs_csv, fixes_csv, expect_counts={"train": 2, "val": 1}, log_every=0)
    assert rep["passed"] is True, rep["errors"]
    assert rep["splits"]["train"]["paired_1to1"] == 2
    assert rep["splits"]["val"]["paired_1to1"] == 1
    assert rep["splits"]["val"]["attr_matched"] == 1
    assert rep["splits"]["val"]["attr_split100k_breakdown"] == {"train": 1}
    assert rep["splits"]["val"]["weather_counts"] == {"rainy": 1}


def test_check_bdd100k_flags_oob_label(tmp_path: Path):
    root, attrs_csv, fixes_csv = _make_fake_bdd(tmp_path, bad_label=True)
    rep = check_bdd100k(root, attrs_csv, fixes_csv, expect_counts={"train": 2, "val": 1}, log_every=0)
    assert rep["passed"] is False
    assert any("99" in e for e in rep["errors"])


def test_check_bdd100k_flags_missing_train_class(tmp_path: Path):
    root, attrs_csv, fixes_csv = _make_fake_bdd(tmp_path, missing_class=True)
    rep = check_bdd100k(root, attrs_csv, fixes_csv, expect_counts={"train": 2, "val": 1}, log_every=0)
    assert rep["passed"] is False
    assert any("bicycle" in e for e in rep["errors"])
