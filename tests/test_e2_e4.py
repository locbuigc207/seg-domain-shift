from pathlib import Path
import cv2
import numpy as np
import pytest
import torch
import yaml

from fda import apply_fda, apply_fda_torch
from models.factory import build
from pseudo_label import CBSTThresholdTracker, apply_strong_aug_torch, init_ema, update_ema
from robustness.corruptions import apply as apply_corruption, list_corruptions
from train import load_config, train


def test_corruptions_all_deterministic_and_shapes():
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    assert np.array_equal(apply_corruption(img, "none", 0, "a"), img)
    corrs = list_corruptions()
    assert {"gaussian_noise", "defocus_blur", "motion_blur", "fog", "rain", "low_light"}.issubset(corrs)
    for c in corrs:
        for sev in (1, 3, 5):
            o1 = apply_corruption(img, c, sev, "stem_01")
            o2 = apply_corruption(img, c, sev, "stem_01")
            assert o1.shape == img.shape and o1.dtype == np.uint8
            assert np.array_equal(o1, o2), f"{c} s{sev} không tất định"
            assert not np.array_equal(o1, img), f"{c} s{sev} không biến đổi ảnh"
    assert not np.array_equal(
        apply_corruption(img, "gaussian_noise", 3, "stem_01"),
        apply_corruption(img, "gaussian_noise", 3, "stem_02"),
    )


def test_fda_torch_and_numpy():
    torch.manual_seed(0)
    src = torch.rand(2, 3, 64, 64)
    trg = torch.full((1, 3, 64, 64), 0.2)
    assert torch.allclose(apply_fda_torch(src, trg, beta=0.0, prob=1.0), src)
    out = apply_fda_torch(src, trg, beta=0.05, prob=1.0)
    assert out.shape == src.shape and torch.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert not torch.allclose(out, src)

    src_u8 = (src[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    trg_u8 = (trg[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    out_u8 = apply_fda(src_u8, trg_u8, beta=0.05, prob=1.0)
    assert out_u8.shape == src_u8.shape and out_u8.dtype == np.uint8


def test_strong_aug_and_ema_and_cbst():
    torch.manual_seed(7)
    x = torch.rand(2, 3, 64, 64)
    out = apply_strong_aug_torch(x, {"jitter": 0.5, "gamma_range": [0.6, 1.6], "p_blur": 1.0,
                                     "p_noise": 1.0, "p_fog": 1.0, "p_rain": 1.0, "p_dark": 1.0})
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert out.min() >= 0.0 and out.max() <= 1.0

    m = torch.nn.Linear(4, 2)
    tea = init_ema(m)
    assert all(not p.requires_grad for p in tea.parameters())
    with torch.no_grad():
        m.weight.add_(1.0)
    old_w = tea.weight.clone()
    alpha = update_ema(tea, m, step=10, max_decay=0.999)
    assert 0.0 < alpha < 1.0 and not torch.allclose(tea.weight, old_w)

    tracker = CBSTThresholdTracker(num_classes=19, keep_ratio=0.5, min_conf=0.6, max_thresh=0.95)
    logits = torch.full((2, 19, 16, 16), -5.0)
    logits[:, 0, :, :] = 4.0  # high conf class 0
    logits[:, 1, :8, :8] = -4.9  # uncertain region
    pseudo, frac = tracker.generate(logits, ignore_index=255)
    assert pseudo.shape == (2, 16, 16) and 0.0 <= frac <= 1.0
    state = tracker.state_dict()
    tracker2 = CBSTThresholdTracker(num_classes=19, keep_ratio=0.5, min_conf=0.6, max_thresh=0.95)
    tracker2.load_state_dict(state)
    assert torch.allclose(tracker.thresholds, tracker2.thresholds)

    # Low-confidence batch -> tat ca pixel bi ignore=255 (khong sinh NaN)
    uniform_logits = torch.zeros((1, 19, 8, 8))
    p_low, frac_low = tracker.generate(uniform_logits, ignore_index=255)
    assert frac_low == 0.0 and int((p_low != 255).sum()) == 0


def test_e4_configs_valid_and_anti_leakage(tmp_path):
    for name in [
        "E4-deeplabv3p_r50-cs2bdd-ctrl-s42.yaml",
        "E4-segformer_b1-cs2bdd-ctrl-s42.yaml",
        "E4-deeplabv3p_r50-cs2bdd-p1-s42.yaml",
        "E4-segformer_b1-cs2bdd-p1-s42.yaml",
        "E4-deeplabv3p_r50-cs2bdd-cbst-s42.yaml",
        "E4-segformer_b1-cs2bdd-cbst-s42.yaml",
    ]:
        cfg = load_config(Path("configs/exp") / name)
        assert cfg["train"]["iters"] == 8000
        assert cfg["data"]["monitor"] == "cs_val_tune"

    bad = yaml.safe_load(Path("configs/exp/E4-segformer_b1-cs2bdd-p1-s42.yaml").read_text(encoding="utf-8"))
    bad["run_id"] = "E4-bad-leak"
    bad["adapt"]["target_split"] = "bdd_val"
    bp = tmp_path / "E4-bad-leak.yaml"
    bp.write_text(yaml.safe_dump(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="bdd_train_unlab"):
        load_config(bp)


def test_uda_p1_train_and_resume_cpu(tmp_path):
    # Tao du lieu gia cuc nho tren tmp_path de smoke-test end-to-end UDA-P1 (khong cham repo/data that)
    data_root = tmp_path / "data_proc"
    cs_img = data_root / "cityscapes_1024x512" / "train" / "img"
    cs_lbl = data_root / "cityscapes_1024x512" / "train" / "lbl"
    bdd_img = data_root / "bdd100k_1024x576" / "train" / "img"
    for d in (cs_img, cs_lbl, bdd_img):
        d.mkdir(parents=True, exist_ok=True)
    # Lay dung stem co trong data/splits; Cityscapes tien xu ly luu anh .jpg, nhan .png
    cs_stems = [l.strip() for l in Path("data/splits/cs_train_core.txt").read_text(encoding="utf-8").splitlines() if l.strip()][:2]
    bdd_stems = [l.strip() for l in Path("data/splits/bdd_train_unlab.txt").read_text(encoding="utf-8").splitlines() if l.strip()][:2]
    for s in cs_stems:
        cv2.imwrite(str(cs_img / f"{s}.jpg"), np.full((64, 128, 3), 120, dtype=np.uint8))
        cv2.imwrite(str(cs_lbl / f"{s}.png"), np.zeros((64, 128), dtype=np.uint8))
    for s in bdd_stems:
        cv2.imwrite(str(bdd_img / f"{s}.jpg"), np.full((72, 128, 3), 90, dtype=np.uint8))

    init_dir = tmp_path / "init_ckpt" / "E1-segformer_b0-cs-src-s42"
    init_dir.mkdir(parents=True, exist_ok=True)
    m = build("segformer_b0", pretrained=False)
    torch.save({"model": m.state_dict()}, init_dir / "last.pt")

    cfg = {
        "run_id": "DBG-uda-smoke",
        "exp": "DBG",
        "seed": 42,
        "model": {"name": "segformer_b0", "init": "random"},
        "data": {"train": "cs_train_core", "monitor": None, "train_subset": 2, "base_hw": [64, 128], "crop": 64},
        "train": {
            "iters": 2, "batch_size": 2, "accum": 1, "amp": False, "optimizer": "adamw",
            "lr_enc": 1e-4, "lr_dec": 1e-3, "weight_decay": 0.01, "poly_power": 0.9,
            "warmup_iters": 1, "grad_clip": 1.0, "ckpt_every": 1, "monitor_every": 10, "log_every": 1,
        },
        "loss": {"name": "ce", "ignore_index": 255},
        "aug": {"preset": "light"},
        "adapt": {
            "method": "p1",
            "init_ckpt": "E1-segformer_b0-cs-src-s42/last.pt",
            "target_split": "bdd_train_unlab",
            "tgt_batch_size": 2,
            "use_fda": True,
            "use_strong_aug": True,
            "fda": {"beta": 0.05, "prob": 1.0},
            "strong_aug": {"jitter": 0.5, "gamma_range": [0.6, 1.6], "p_blur": 0.5, "p_noise": 0.5, "p_fog": 0.5, "p_rain": 0.5, "p_dark": 0.5},
            "ema": {"decay": 0.99},
            "pseudo_label": {"num_classes": 19, "keep_ratio": 0.5, "min_conf": 0.5, "max_thresh": 0.95, "thresh_ema": 0.9, "lambda_tgt": 0.5},
        },
    }
    cfg_p = tmp_path / "DBG-uda-smoke.yaml"
    cfg_p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Luu y: UnlabeledBDDDataset doc toan bo split list nen chi lay 2 anh bang monkeypatch nho
    import train as train_mod
    orig_unlab = train_mod.UnlabeledBDDDataset
    orig_take_subset = train_mod.take_subset
    class TinyUnlab(orig_unlab):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.stems = bdd_stems
    def fake_take_subset(ds, n, seed):
        ds.stems = list(cs_stems)
        return ds
    train_mod.UnlabeledBDDDataset = TinyUnlab
    train_mod.take_subset = fake_take_subset
    try:
        out = train(cfg_p, data_root, tmp_path / "ckpt", num_workers=0, stop_at=1, device="cpu", init_ckpt_root=tmp_path / "init_ckpt")
        ck1 = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        assert ck1["iteration"] == 1 and "teacher" in ck1 and "cbst" in ck1
        train(cfg_p, data_root, tmp_path / "ckpt", num_workers=0, device="cpu", init_ckpt_root=tmp_path / "init_ckpt")
        ck2 = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        assert ck2["iteration"] == 2
    finally:
        train_mod.UnlabeledBDDDataset = orig_unlab
        train_mod.take_subset = orig_take_subset
