"""Kiểm tra train.py trên CPU với dữ liệu giả: resume khớp, chặn rò rỉ, loss toàn 255, sampler."""
import csv
import itertools
import shutil

import cv2
import numpy as np
import pytest
import torch
import yaml

import train as T
from data.dataset_utils import ResumableSampler


def _fake_data(root, n=6):
    rs = np.random.default_rng(0)
    base = root / "cityscapes_1024x512" / "train"
    (base / "img").mkdir(parents=True)
    (base / "lbl").mkdir(parents=True)
    for i in range(n):
        lbl = np.zeros((64, 128), np.uint8)
        lbl[32:] = 13
        cv2.imwrite(str(base / "img" / f"f{i}.jpg"), rs.integers(0, 255, (64, 128, 3), np.uint8))
        cv2.imwrite(str(base / "lbl" / f"f{i}.png"), lbl)


def _cfg(tmp_path, model, **data):
    rid = f"DBG-{model}-cs-src-s42"
    cfg = {"run_id": rid, "exp": "DBG", "seed": 42, "model": {"name": model, "init": "none"},
           "data": {"train": "cs_train_core", "monitor": "train_subset", "train_subset": 4,
                    "base_hw": [64, 128], "crop": 64, **data},
           "train": {"iters": 6, "batch_size": 2, "accum": 2, "amp": True, "lr_enc": 1e-4, "lr_dec": 1e-3,
                     "weight_decay": 0.01, "poly_power": 0.9, "warmup_iters": 2, "grad_clip": 1.0,
                     "ckpt_every": 3, "monitor_every": 3, "log_every": 1},
           "loss": {"name": "ce", "ignore_index": 255}, "aug": {"preset": "light"}, "adapt": {"method": "none"}}
    path = tmp_path / f"{rid}.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture
def data(tmp_path, monkeypatch):
    _fake_data(tmp_path / "proc")
    splits = tmp_path / "root" / "data" / "splits"
    splits.mkdir(parents=True)
    (splits / "cs_train_core.txt").write_text("".join(f"f{i}\n" for i in range(6)))
    monkeypatch.setattr(T, "ROOT", tmp_path / "root")
    return tmp_path / "proc"


def _rows(path):
    with path.open() as f:
        return [(r["iter"], r["loss"], r["lr_enc"], r["lr_dec"]) for r in csv.DictReader(f)]


@pytest.mark.parametrize("model", ["unet_r34", "segformer_b0"])
def test_resume_matches_uninterrupted(tmp_path, data, model):
    cfg = _cfg(tmp_path, model)
    a = T.train(cfg, data, tmp_path / "a", num_workers=0, device="cpu")
    T.train(cfg, data, tmp_path / "b", num_workers=0, stop_at=3, device="cpu")
    b = T.train(cfg, data, tmp_path / "b", num_workers=2, device="cpu")  # đổi số worker vẫn phải khớp
    ra, rb = _rows(a / "log.csv"), _rows(b / "log.csv")
    assert [r[0] for r in rb] == [str(i) for i in range(1, 7)]
    assert [r[2:] for r in ra] == [r[2:] for r in rb]
    np.testing.assert_allclose([float(r[1]) for r in ra], [float(r[1]) for r in rb], atol=1e-4)
    wa = torch.load(a / "last.pt", weights_only=False)["model"]
    wb = torch.load(b / "last.pt", weights_only=False)["model"]
    for k in wa:
        torch.testing.assert_close(wa[k], wb[k], rtol=1e-4, atol=1e-5)
    shutil.rmtree(tmp_path / "a")


@pytest.mark.parametrize("bad", ["cs_val", "bdd_val"])
def test_report_split_is_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="rò rỉ"):
        T.load_config(_cfg(tmp_path, "unet_r34", monitor=bad))


def test_all_ignore_loss_is_finite(monkeypatch):
    monkeypatch.setattr(T, "forward_logits", lambda m, x: torch.zeros(1, 19, 4, 4, requires_grad=True))
    loss = T.compute_loss(None, None, torch.full((1, 4, 4), 255))
    assert loss.item() == 0.0


def test_sampler_resumes_and_covers_epoch():
    full = list(itertools.islice(ResumableSampler(5, 42), 17))
    assert list(itertools.islice(ResumableSampler(5, 42, start=7), 10)) == full[7:]
    assert sorted(i for i, _ in full[:5]) == list(range(5))
