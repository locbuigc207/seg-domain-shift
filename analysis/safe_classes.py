"""Phân tích IoU 19 lớp và nhóm lớp an toàn (D12, D13, D17) tính offline từ confusion matrix."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.label_mapping import CLASS_NAMES
from metrics.bootstrap import miou_np

CLASS_GROUPS = {
    "vru": [11, 12, 17, 18],                      # person, rider, motorcycle, bicycle
    "vehicles": [13, 14, 15, 16],                 # car, truck, bus, train
    "traffic_control": [6, 7],                    # traffic light, traffic sign
    "safety_critical": [6, 7, 11, 12, 13, 14, 15, 16, 17, 18],
    "infrastructure": [0, 1, 2, 3, 4, 5, 8, 9, 10],
}


def load_raw_index(raw_dir: Path) -> dict:
    idx = {}
    if not raw_dir.exists():
        return idx
    for sp in sorted(raw_dir.rglob("summary.json")):
        s = json.loads(sp.read_text(encoding="utf-8-sig"))
        key = (
            s["run_id"],
            s["eval_set"],
            s.get("corruption", "none"),
            int(s.get("severity", 0)),
        )
        npz = sp.parent / "per_image_confusion.npz"
        if npz.exists():
            idx[key] = npz
    return idx


def group_macro_iou_boot(conf_per_img: np.ndarray, cls_ids: list[int], n_boot: int = 1000, seed: int = 0):
    def _calc(c_mat: np.ndarray) -> tuple[float, int]:
        _, iou_vec, _ = miou_np(c_mat)
        gt = c_mat.sum(1)
        present = [c for c in cls_ids if gt[c] > 0]
        if not present:
            return float("nan"), 0
        return float(np.mean([iou_vec[c] for c in present])), len(present)

    point, n_pres = _calc(conf_per_img.sum(0))
    rng = np.random.default_rng(seed)
    n = len(conf_per_img)
    vals = []
    for _ in range(n_boot):
        sub = conf_per_img[rng.integers(0, n, n)].sum(0)
        v, _ = _calc(sub)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return point, float("nan"), float("nan"), n_pres
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return point, float(lo), float(hi), n_pres


def write_md_table(path: Path, title: str, headers: list[str], rows: list[list[str]]):
    lines = [f"## {title}", "", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(raw_dir: Path | None = None, out_dir: Path | None = None, n_boot: int = 1000, seed: int = 0):
    raw_dir = raw_dir or (ROOT / "results" / "raw")
    out_dir = out_dir or (ROOT / "results" / "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = load_raw_index(raw_dir)

    target_runs = [
        ("E1-deeplabv3p_r50-cs-src-s42", "cs_val"),
        ("E1-deeplabv3p_r50-cs-src-s42", "bdd_val"),
        ("E1-unet_r34-cs-src-s42", "cs_val"),
        ("E1-unet_r34-cs-src-s42", "bdd_val"),
        ("E1-segformer_b1-cs-src-s42", "cs_val"),
        ("E1-segformer_b1-cs-src-s42", "bdd_val"),
        ("E3-deeplabv3p_r50-bdd-orc-s42", "bdd_val"),
        ("E3-deeplabv3p_r50-bdd-orc-s42", "cs_val"),
        ("E3-segformer_b1-bdd-orc-s42", "bdd_val"),
        ("E3-segformer_b1-bdd-orc-s42", "cs_val"),
    ]
    # Tự động thêm E4 nếu có trong results/raw
    for rid, ev, corr, sev in sorted(idx.keys()):
        if rid.startswith("E4-") and ev in ("bdd_val", "cs_val") and corr == "none" and sev == 0:
            if (rid, ev) not in target_runs:
                target_runs.append((rid, ev))

    grp_rows = []
    cls_rows = []
    for rid, ev in target_runs:
        npz_p = idx.get((rid, ev, "none", 0))
        if npz_p is None:
            continue
        conf = np.load(npz_p, allow_pickle=False)["conf"].astype(np.int64)
        c_sum = conf.sum(0)
        gt = c_sum.sum(1)
        _, iou_vec, _ = miou_np(c_sum)

        for g_name, cls_ids in CLASS_GROUPS.items():
            val, lo, hi, n_pres = group_macro_iou_boot(conf, cls_ids, n_boot=n_boot, seed=seed)
            grp_rows.append({
                "run_id": rid,
                "eval_set": ev,
                "group": g_name,
                "classes": ",".join(CLASS_NAMES[c] for c in cls_ids),
                "n_classes_present": n_pres,
                "macro_iou": f"{val:.6f}" if np.isfinite(val) else "",
                "ci_lo": f"{lo:.6f}" if np.isfinite(lo) else "",
                "ci_hi": f"{hi:.6f}" if np.isfinite(hi) else "",
            })

        for c in range(19):
            cls_rows.append({
                "run_id": rid,
                "eval_set": ev,
                "class_id": c,
                "class_name": CLASS_NAMES[c],
                "gt_pixels": int(gt[c]),
                "iou": f"{float(iou_vec[c]):.6f}" if np.isfinite(iou_vec[c]) else "",
            })

    grp_csv = out_dir / "safety_groups.csv"
    with grp_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "eval_set", "group", "classes", "n_classes_present", "macro_iou", "ci_lo", "ci_hi"])
        w.writeheader()
        w.writerows(grp_rows)

    cls_csv = out_dir / "per_class_iou_detail.csv"
    with cls_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "eval_set", "class_id", "class_name", "gt_pixels", "iou"])
        w.writeheader()
        w.writerows(cls_rows)

    # Tóm tắt Markdown cho bdd_val
    md_rows = []
    by_key = {(r["run_id"], r["eval_set"], r["group"]): r for r in grp_rows}
    for rid, ev in target_runs:
        if ev != "bdd_val" or (rid, ev, "vru") not in by_key:
            continue
        def fmt(g):
            r = by_key[(rid, ev, g)]
            return f"{float(r['macro_iou']):.4f} [{float(r['ci_lo']):.4f}, {float(r['ci_hi']):.4f}]"
        md_rows.append([rid, fmt("vru"), fmt("vehicles"), fmt("traffic_control"), fmt("safety_critical"), fmt("infrastructure")])

    write_md_table(
        out_dir / "safety_groups_bdd_val.md",
        "Nhóm lớp an toàn trên bdd_val (D12, macro-IoU từ ma trận 19×19, 95% CI bootstrap)",
        ["Run ID", "VRU (4)", "Vehicles (4)", "Traffic Ctrl (2)", "Safety Crit (10)", "Infra (9)"],
        md_rows,
    )
    print(f"[OK] Đã xuất {grp_csv.name}, {cls_csv.name}, safety_groups_bdd_val.md")


if __name__ == "__main__":
    run()
