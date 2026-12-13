"""Unit test cho data/make_splits.py (Test 9 trong mục 5.7 — W2-04)."""
import pytest

from data.make_splits import split_bdd100k, split_cityscapes, verify_splits


def _build_synthetic_stems():
    # 18 thành phố train, mỗi thành phố 10 ảnh = 180 ảnh; 3 thành phố val = 30 ảnh
    train_cities = [
        "aachen", "bochum", "bremen", "cologne", "darmstadt", "dusseldorf",
        "erfurt", "hamburg", "hanover", "jena", "krefeld", "monchengladbach",
        "strasbourg", "stuttgart", "tubingen", "ulm", "weimar", "zurich",
    ]
    val_cities = ["frankfurt", "lindau", "munster"]
    cs_train = [f"{c}_{i:06d}_000019" for c in train_cities for i in range(10)]
    cs_val = [f"{c}_{i:06d}_000019" for c in val_cities for i in range(10)]
    bdd_train = [f"bdd_tr_{i:05d}" for i in range(700)]
    bdd_val = [f"bdd_va_{i:05d}" for i in range(100)]
    return cs_train, cs_val, bdd_train, bdd_val


def test_splits_disjoint_and_totals_match():
    cs_train, cs_val, bdd_train, bdd_val = _build_synthetic_stems()
    cs_sp = split_cityscapes(cs_train, cs_val, min_val_tune_ratio=0.09, seed=42)
    bdd_sp = split_bdd100k(bdd_train, bdd_val, n_val_tune=500, seed=42)
    merged = {**cs_sp, **bdd_sp}

    verify_splits(
        merged,
        expected_cs_train=len(cs_train),
        expected_cs_val=len(cs_val),
        expected_bdd_train=len(bdd_train),
        expected_bdd_val=len(bdd_val),
        min_val_tune_ratio=0.09,
        expected_bdd_val_tune=500,
    )


def test_splits_deterministic_with_seed_42():
    cs_train, cs_val, bdd_train, bdd_val = _build_synthetic_stems()
    a = {**split_cityscapes(cs_train, cs_val, seed=42), **split_bdd100k(bdd_train, bdd_val, seed=42)}
    b = {**split_cityscapes(cs_train, cs_val, seed=42), **split_bdd100k(bdd_train, bdd_val, seed=42)}
    for k in ("cs_train_core", "cs_val_tune", "bdd_train_core", "bdd_val_tune"):
        assert a[k] == b[k]


def test_verify_splits_catches_city_leakage():
    cs_train, cs_val, bdd_train, bdd_val = _build_synthetic_stems()
    merged = {**split_cityscapes(cs_train, cs_val, seed=42), **split_bdd100k(bdd_train, bdd_val, seed=42)}
    # Cố tình chuyển 1 ảnh của thành phố thuộc cs_val_tune sang cs_train_core để kiểm tra bắt rò rỉ
    leaked = merged["cs_val_tune"].pop()
    merged["cs_train_core"].append(leaked)
    with pytest.raises(AssertionError, match="thành phố"):
        verify_splits(merged, expected_cs_train=len(cs_train), expected_cs_val=len(cs_val))
