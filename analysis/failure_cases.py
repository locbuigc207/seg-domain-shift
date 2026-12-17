"""Xếp hạng ca lỗi nặng & ca chênh lệch lớn nhất trên bdd_val từ per_image_confusion.npz (offline, D17)."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.safe_classes import load_raw_index, write_md_table
from metrics.bootstrap import miou_np


def per_img_stats(npz_path: Path) -> dict[str, dict]:
    d = np.load(npz_path, allow_pickle=False)
    names = [str(x) for x in d["names"]]
    conf = d["conf"].astype(np.int64)
    out = {}
    for s, c in zip(names, conf):
        m, _, n_pres = miou_np(c)
        out[s] = {"miou": float(m) if np.isfinite(m) else 0.0, "n_classes": int(n_pres), "gt_px": int(c.sum())}
    return out


def main(top_k: int = 15):
    raw_idx = load_raw_index(ROOT / "results" / "raw")
    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    attr_p = ROOT / "data" / "meta" / "bdd_attr_val.csv"
    amap = {}
    if attr_p.exists():
        with attr_p.open("r", encoding="utf-8-sig", newline="") as f:
            amap = {Path(r["image_id"]).stem: r for r in csv.DictReader(f) if r.get("image_id")}

    keys = {
        "e1_b1": ("E1-segformer_b1-cs-src-s42", "bdd_val", "none", 0),
        "e1_r50": ("E1-deeplabv3p_r50-cs-src-s42", "bdd_val", "none", 0),
        "e3_b1": ("E3-segformer_b1-bdd-orc-s42", "bdd_val", "none", 0),
        "e3_r50": ("E3-deeplabv3p_r50-bdd-orc-s42", "bdd_val", "none", 0),
    }
    stats = {tag: per_img_stats(raw_idx[k]) for tag, k in keys.items() if k in raw_idx}
    if "e1_b1" not in stats:
        print("[SKIP] Thiếu E1-segformer_b1 bdd_val")
        return

    stems = sorted(stats["e1_b1"].keys())
    rows = []
    for s in stems:
        a = amap.get(s, {})
        b1_e1 = stats["e1_b1"][s]["miou"]
        r50_e1 = stats["e1_r50"][s]["miou"] if "e1_r50" in stats else float("nan")
        b1_e3 = stats["e3_b1"][s]["miou"] if "e3_b1" in stats else float("nan")
        r50_e3 = stats["e3_r50"][s]["miou"] if "e3_r50" in stats else float("nan")
        rows.append({
            "stem": s,
            "n_classes": stats["e1_b1"][s]["n_classes"],
            "l_mean": a.get("l_mean", ""),
            "timeofday_proxy": a.get("timeofday_proxy", "unknown"),
            "e1_segb1": f"{b1_e1:.4f}",
            "e1_dlv3p": f"{r50_e1:.4f}" if np.isfinite(r50_e1) else "",
            "e3_segb1": f"{b1_e3:.4f}" if np.isfinite(b1_e3) else "",
            "e3_dlv3p": f"{r50_e3:.4f}" if np.isfinite(r50_e3) else "",
            "gain_orc_segb1": f"{b1_e3 - b1_e1:+.4f}" if np.isfinite(b1_e3) else "",
            "diff_b1_minus_r50_e1": f"{b1_e1 - r50_e1:+.4f}" if np.isfinite(r50_e1) else "",
        })

    # Lưu toàn bộ để tra cứu và chọn top_k ca lỗi / ca gain Oracle lớn
    valid = [r for r in rows if r["n_classes"] >= 5]
    worst = sorted(valid, key=lambda r: float(r["e1_segb1"]))[:top_k]
    best_gain = sorted(
        [r for r in valid if r["gain_orc_segb1"]],
        key=lambda r: float(r["gain_orc_segb1"]),
        reverse=True,
    )[:top_k]

    csv_p = out_dir / "failure_cases_bdd_val.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: float(r["e1_segb1"])))

    write_md_table(
        out_dir / "failure_cases_top15.md",
        "Top 15 ảnh lỗi nặng nhất (E1 SegFormer-B1, bdd_val, >= 5 lớp GT)",
        ["stem", "n_cls", "L*", "proxy", "E1 SegB1", "E1 DLv3+", "E3 SegB1", "E3−E1"],
        [[r["stem"], str(r["n_classes"]), r["l_mean"], r["timeofday_proxy"], r["e1_segb1"], r["e1_dlv3p"], r["e3_segb1"], r["gain_orc_segb1"]] for r in worst],
    )
    write_md_table(
        out_dir / "oracle_gain_top15.md",
        "Top 15 ảnh Oracle cải thiện mạnh nhất (E3 − E1 SegFormer-B1, bdd_val, >= 5 lớp GT)",
        ["stem", "n_cls", "L*", "proxy", "E1 SegB1", "E3 SegB1", "E3−E1"],
        [[r["stem"], str(r["n_classes"]), r["l_mean"], r["timeofday_proxy"], r["e1_segb1"], r["e3_segb1"], r["gain_orc_segb1"]] for r in best_gain],
    )
    print(f"[OK] Đã xuất failure_cases_bdd_val.csv ({len(rows)} ảnh), failure_cases_top15.md, oracle_gain_top15.md")


if __name__ == "__main__":
    main()
