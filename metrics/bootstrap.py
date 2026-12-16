import numpy as np


def miou_np(conf):
    conf = conf.astype(np.float64)
    tp = np.diag(conf)
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    union = tp + fp + fn
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    present = conf.sum(1) > 0
    return (float(iou[present].mean()) if present.any() else float("nan")), iou, int(present.sum())


def metrics_from_confusion_np(conf):
    conf_f = conf.astype(np.float64)
    m, iou, n_present = miou_np(conf_f)
    total = conf_f.sum()
    p_acc = float(np.diag(conf_f).sum() / total) if total > 0 else float("nan")
    gt = conf_f.sum(1)
    present = gt > 0
    m_acc = float((np.diag(conf_f)[present] / gt[present]).mean()) if present.any() else float("nan")
    return m, iou, n_present, p_acc, m_acc


def bootstrap_miou(conf_per_image, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(conf_per_image)
    if n == 0:
        return (float("nan"), float("nan"))
    vals = [miou_np(conf_per_image[rng.integers(0, n, n)].sum(0))[0] for _ in range(n_boot)]
    return tuple(float(v) for v in np.percentile(vals, [2.5, 97.5]))


def paired_bootstrap_diff(conf_a, conf_b, n_boot=1000, seed=0):
    # hai mô hình trên cùng tập ảnh, dùng chung chỉ số lấy mẫu
    rng = np.random.default_rng(seed)
    n = len(conf_a)
    if n == 0:
        return (float("nan"), float("nan"))
    d = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        d.append(miou_np(conf_a[idx].sum(0))[0] - miou_np(conf_b[idx].sum(0))[0])
    return tuple(float(v) for v in np.percentile(d, [2.5, 97.5]))
