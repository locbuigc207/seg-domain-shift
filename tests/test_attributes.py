"""Unit test cho data/attributes.py (W2-06)."""
import csv
from pathlib import Path

import cv2
import numpy as np

from data.attributes import (
    apply_proxy_labels,
    build_split_rows,
    calibrate_lightness_threshold,
    load_raw_attributes,
    write_attr_csv,
)


def test_attributes_matching_and_lightness_proxy(tmp_path: Path):
    train_dir = tmp_path / "bdd100k_1024x576" / "train" / "img"
    val_dir = tmp_path / "bdd100k_1024x576" / "val" / "img"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    # Tạo 2 ảnh tối (night, L* ~ 16..20) và 2 ảnh sáng (daytime, L* ~ 73..80) ở train
    cv2.imwrite(str(train_dir / "tr_night_1.jpg"), np.full((64, 128, 3), 40, dtype=np.uint8))
    cv2.imwrite(str(train_dir / "tr_night_2.jpg"), np.full((64, 128, 3), 50, dtype=np.uint8))
    cv2.imwrite(str(train_dir / "tr_day_1.jpg"), np.full((64, 128, 3), 180, dtype=np.uint8))
    cv2.imwrite(str(train_dir / "tr_unmatched.jpg"), np.full((64, 128, 3), 200, dtype=np.uint8))

    # Tạo 2 ảnh val không khớp metadata (1 tối, 1 sáng)
    cv2.imwrite(str(val_dir / "val_dark.jpg"), np.full((64, 128, 3), 42, dtype=np.uint8))
    cv2.imwrite(str(val_dir / "val_bright.jpg"), np.full((64, 128, 3), 190, dtype=np.uint8))

    attrs_csv = tmp_path / "attributes.csv"
    with open(attrs_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "split100k", "weather", "timeofday", "scene"])
        w.writerow(["tr_night_1.jpg", "train", "clear", "night", "city street"])
        w.writerow(["tr_night_2.jpg", "train", "rainy", "night", "highway"])
        w.writerow(["tr_day_1.jpg", "train", "overcast", "daytime", "residential"])

    raw_attrs = load_raw_attributes(attrs_csv)
    tr_rows = build_split_rows(train_dir, raw_attrs, log_every=0)
    va_rows = build_split_rows(val_dir, raw_attrs, log_every=0)

    calib = calibrate_lightness_threshold(tr_rows)
    tau_l = calib["tau_l"]
    assert 10.0 <= tau_l <= 65.0
    assert calib["calibration_metrics"]["youden_j"] == 1.0

    tr_rows = apply_proxy_labels(tr_rows, tau_l)
    va_rows = apply_proxy_labels(va_rows, tau_l)

    va_map = {r["image_id"]: r for r in va_rows}
    assert va_map["val_dark"]["matched"] == 0
    assert va_map["val_dark"]["timeofday_proxy"] == "night_proxy"
    assert va_map["val_bright"]["timeofday_proxy"] == "day_proxy"

    out_csv = tmp_path / "meta" / "bdd_attr_val.csv"
    write_attr_csv(va_rows, out_csv)
    with open(out_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames[:6] == ["image_id", "weather", "scene", "timeofday", "matched", "l_mean"]
        loaded = list(reader)
        assert len(loaded) == 2
