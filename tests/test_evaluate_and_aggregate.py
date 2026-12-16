import csv
import json
from argparse import Namespace

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn

import evaluate as eval_mod
from results.aggregate import MASTER_COLUMNS, aggregate_results


class _DummySegModel(nn.Module):
    def __init__(self, target_cls=3):
        super().__init__()
        self.conv = nn.Conv2d(3, 19, kernel_size=1)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        with torch.no_grad():
            self.conv.bias[target_cls] = 10.0

    def forward(self, x):
        return self.conv(x)


def test_evaluate_and_aggregate_end_to_end(tmp_path, monkeypatch):
    # Tạo dữ liệu giả 2 ảnh cs_val
    proc_dir = tmp_path / "data_proc"
    img_dir = proc_dir / "cityscapes_1024x512" / "val" / "img"
    lbl_dir = proc_dir / "cityscapes_1024x512" / "val" / "lbl"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)

    stems = ["frankfurt_000000_000001_leftImg8bit", "frankfurt_000000_000002_leftImg8bit"]
    for i, s in enumerate(stems):
        img = np.full((32, 64, 3), 100 + i * 20, dtype=np.uint8)
        lbl = np.full((32, 64), 3, dtype=np.uint8)
        lbl[:, 32:] = 4
        lbl[0:4, :] = 255
        cv2.imwrite(str(img_dir / f"{s}.png"), img)
        cv2.imwrite(str(lbl_dir / f"{s}.png"), lbl)

    split_file = tmp_path / "cs_val.txt"
    split_file.write_text("\n".join(stems) + "\n", encoding="utf-8")

    # Tạo checkpoint giả
    model = _DummySegModel(target_cls=3)
    ckpt_path = tmp_path / "last.pt"
    torch.save({"model": model.state_dict(), "iter": 200, "config": {"model": {"name": "dummy_seg"}}}, ckpt_path)

    monkeypatch.setattr(eval_mod, "build", lambda name, **kwargs: _DummySegModel(target_cls=3))

    raw_dir = tmp_path / "results" / "raw"
    out_dir = raw_dir / "E1-dummy_seg-cs-src-s42"
    args = Namespace(
        run_id="E1-dummy_seg-cs-src-s42",
        ckpt=str(ckpt_path),
        eval_set="cs_val",
        corruption="none",
        severity=0,
        onnx="",
        out=str(out_dir),
        proc_dir=str(proc_dir),
        split_file=str(split_file),
        model="dummy_seg",
        device="cpu",
    )
    eval_mod.run_evaluation(args)

    summary_p = out_dir / "summary.json"
    npz_p = out_dir / "per_image_confusion.npz"
    meta_p = out_dir / "meta.json"
    assert summary_p.exists() and npz_p.exists() and meta_p.exists()

    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["n_images"] == 2
    assert summary["n_classes_present"] == 2
    assert summary["pixel_acc"] == pytest.approx(0.5)
    assert summary["miou"] == pytest.approx(0.25)

    npz = np.load(npz_p)
    assert set(npz.files) == {"names", "conf", "conf_band"}
    assert npz["conf"].shape == (2, 19, 19) and npz["conf"].dtype == np.int32
    assert npz["conf_band"].shape == (2, 19, 19) and npz["conf_band"].dtype == np.int32

    master_csv = tmp_path / "results" / "master.csv"
    rows = aggregate_results(raw_dir=str(raw_dir), meta_dir=str(tmp_path), out_csv=str(master_csv), n_boot=50, seed=0)
    assert master_csv.exists()
    assert len(rows) == 2  # all + boundary_band
    with master_csv.open("r", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == MASTER_COLUMNS
