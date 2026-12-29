"""Kiểm thử metrics/bootstrap.py (B4.3): tính tái lập theo seed, độ rộng CI theo cỡ mẫu, paired bootstrap và trường hợp biên."""
import math
import numpy as np
import pytest

from metrics.bootstrap import (
    bootstrap_miou,
    metrics_from_confusion_np,
    paired_bootstrap_diff,
)


def _make_confs(n, seed=123):
    """Tạo n ma trận nhầm lẫn 3x3 ngẫu nhiên có cả nhóm chính xác cao và thấp."""
    rng = np.random.default_rng(seed)
    confs = np.zeros((n, 3, 3), dtype=np.int64)
    for i in range(n):
        diag = rng.integers(10, 80, size=3)
        off = rng.integers(0, 35, size=(3, 3))
        np.fill_diagonal(off, 0)
        confs[i] = np.diag(diag) + off
    return confs


def test_bootstrap_same_seed_reproducible():
    confs = _make_confs(40, seed=7)
    ci_1 = bootstrap_miou(confs, n_boot=300, seed=42)
    ci_2 = bootstrap_miou(confs, n_boot=300, seed=42)
    assert ci_1 == ci_2
    assert ci_1[0] <= ci_1[1]


def test_paired_bootstrap_same_seed_reproducible():
    conf_a = _make_confs(40, seed=1)
    conf_b = _make_confs(40, seed=2)
    d_1 = paired_bootstrap_diff(conf_a, conf_b, n_boot=300, seed=99)
    d_2 = paired_bootstrap_diff(conf_a, conf_b, n_boot=300, seed=99)
    assert d_1 == d_2
    assert d_1[0] <= d_1[1]


def test_smaller_sample_gives_wider_ci():
    # Lấy trung bình độ rộng CI qua 10 mẫu con độc lập để tránh nhiễu lấy mẫu đơn lẻ
    big = _make_confs(200, seed=11)
    widths_big = []
    widths_small = []
    for k in range(10):
        rng = np.random.default_rng(100 + k)
        idx_small = rng.choice(len(big), size=15, replace=False)
        ci_big = bootstrap_miou(big, n_boot=300, seed=k)
        ci_small = bootstrap_miou(big[idx_small], n_boot=300, seed=k)
        widths_big.append(ci_big[1] - ci_big[0])
        widths_small.append(ci_small[1] - ci_small[0])
    assert float(np.mean(widths_small)) > float(np.mean(widths_big))


def test_bootstrap_empty_returns_nan():
    empty = np.zeros((0, 3, 3), dtype=np.int64)
    lo, hi = bootstrap_miou(empty, n_boot=50, seed=0)
    assert math.isnan(lo) and math.isnan(hi)
    dlo, dhi = paired_bootstrap_diff(empty, empty, n_boot=50, seed=0)
    assert math.isnan(dlo) and math.isnan(dhi)


def test_paired_bootstrap_identical_is_zero():
    confs = _make_confs(25, seed=5)
    lo, hi = paired_bootstrap_diff(confs, confs, n_boot=200, seed=0)
    assert lo == pytest.approx(0.0)
    assert hi == pytest.approx(0.0)


def test_metrics_from_confusion_np_hand_computed():
    # GT lớp 0: [2 pixel], pred [0, 1] -> TP0=1, FP0=0, FN0=1 -> IoU0 = 1/2
    # GT lớp 1: [2 pixel], pred [1, 1] -> TP1=2, FP1=1, FN1=0 -> IoU1 = 2/3
    conf = np.array([[1, 1], [0, 2]], dtype=np.int64)
    m, iou, n_present, p_acc, m_acc = metrics_from_confusion_np(conf)
    assert n_present == 2
    assert m == pytest.approx((0.5 + 2.0 / 3.0) / 2.0)
    assert iou[0] == pytest.approx(0.5)
    assert iou[1] == pytest.approx(2.0 / 3.0)
    assert p_acc == pytest.approx(0.75)
    assert m_acc == pytest.approx((0.5 + 1.0) / 2.0)
