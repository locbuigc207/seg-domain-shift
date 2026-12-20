import argparse
import csv
import json
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metrics.bootstrap import bootstrap_miou, metrics_from_confusion_np

MASTER_COLUMNS = [
    "run_id",
    "exp",
    "model",
    "train_set",
    "method",
    "seed",
    "iters",
    "eval_set",
    "subset_key",
    "subset_value",
    "n_images",
    "n_classes_present",
    "miou",
    "miou_ci_lo",
    "miou_ci_hi",
    "pixel_acc",
    "mean_acc",
    *[f"iou_{i:02d}" for i in range(19)],
    "corruption",
    "severity",
    "ckpt_path",
    "git_commit",
    "gpu",
    "date",
]


import sys as _sys
try:
    if hasattr(_sys.stdout, 'reconfigure'):
        _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def parse_run_id(run_id):
    parts = run_id.split("-")
    exp = parts[0] if len(parts) >= 1 else ""
    model = parts[1] if len(parts) >= 2 else ""
    train_set = parts[2] if len(parts) >= 3 else ""
    seed = ""
    if len(parts) >= 5 and parts[-1].startswith("s") and parts[-1][1:].isdigit():
        seed = int(parts[-1][1:])
        method = "-".join(parts[3:-1])
    else:
        method = "-".join(parts[3:]) if len(parts) >= 4 else ""
    return exp, model, train_set, method, seed


def load_bdd_attributes(meta_dir, eval_set):
    csv_name = "bdd_attr_val.csv" if eval_set in ("bdd_val", "bdd_val_s075") else "bdd_attr_train.csv"
    csv_path = Path(meta_dir) / csv_name
    if not csv_path.exists():
        return {}
    attrs = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_id = Path(row.get("image_id", "")).stem
            if img_id:
                attrs[img_id] = {
                    "weather": (row.get("weather") or "undefined").strip(),
                    "timeofday": (row.get("timeofday") or "undefined").strip(),
                }
    return attrs


def fmt_float(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return f"{float(val):.6f}"


def make_row(base_info, subset_key, subset_value, conf_sub, n_boot=1000, seed=0):
    m_iou, iou_vec, n_present, p_acc, m_acc = metrics_from_confusion_np(conf_sub.sum(axis=0))
    ci_lo, ci_hi = bootstrap_miou(conf_sub, n_boot=n_boot, seed=seed)
    row = {
        **base_info,
        "subset_key": subset_key,
        "subset_value": subset_value,
        "n_images": int(len(conf_sub)),
        "n_classes_present": int(n_present),
        "miou": fmt_float(m_iou),
        "miou_ci_lo": fmt_float(ci_lo),
        "miou_ci_hi": fmt_float(ci_hi),
        "pixel_acc": fmt_float(p_acc),
        "mean_acc": fmt_float(m_acc),
    }
    for i in range(19):
        row[f"iou_{i:02d}"] = fmt_float(iou_vec[i])
    return row


def aggregate_results(raw_dir="results/raw", meta_dir="data/meta", out_csv="results/master.csv", n_boot=1000, seed=0):
    raw_path = Path(raw_dir)
    summary_files = sorted(raw_path.rglob("summary.json")) if raw_path.exists() else []
    rows = []

    for s_path in summary_files:
        summary = json.loads(s_path.read_text(encoding="utf-8-sig"))
        meta_path = s_path.parent / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.exists() else {}
        npz_path = s_path.parent / "per_image_confusion.npz"

        run_id = summary["run_id"]
        exp, model_parsed, train_set, method, seed_val = parse_run_id(run_id)
        base_info = {
            "run_id": run_id,
            "exp": exp,
            "model": summary.get("model") or model_parsed,
            "train_set": train_set,
            "method": method,
            "seed": seed_val,
            "iters": summary.get("iters", 0),
            "eval_set": summary["eval_set"],
            "corruption": summary.get("corruption", "none"),
            "severity": summary.get("severity", 0),
            "ckpt_path": summary.get("ckpt_path") or meta.get("ckpt_path", ""),
            "git_commit": summary.get("git_commit") or meta.get("git_commit_short", ""),
            "gpu": summary.get("gpu") or meta.get("gpu", ""),
            "date": summary.get("date") or str(meta.get("timestamp", ""))[:10],
        }

        if npz_path.exists():
            data = np.load(npz_path, allow_pickle=False)
            names = [str(x) for x in data["names"]]
            conf = data["conf"].astype(np.int64)
            conf_band = data["conf_band"].astype(np.int64) if "conf_band" in data else None

            # 1. Toàn tập (subset_key = all, subset_value = all)
            rows.append(make_row(base_info, "all", "all", conf, n_boot=n_boot, seed=seed))

            # 2. Dải biên 4px (subset_key = boundary_band)
            if conf_band is not None and len(conf_band) > 0:
                rows.append(make_row(base_info, "boundary_band", "band_4px", conf_band, n_boot=n_boot, seed=seed))

            # 3. Nhóm điều kiện weather / timeofday / combo trên BDD (mục 5.4, D13)
            if base_info["eval_set"] in ("bdd_val", "bdd_val_tune", "bdd_val_s075"):
                attrs = load_bdd_attributes(meta_dir, base_info["eval_set"])
                if attrs:
                    weathers = [attrs.get(n, {}).get("weather", "undefined") for n in names]
                    times = [attrs.get(n, {}).get("timeofday", "undefined") for n in names]
                    combos = [f"{w}__{t}" for w, t in zip(weathers, times)]

                    for w_val in sorted(set(weathers)):
                        idx = [i for i, v in enumerate(weathers) if v == w_val]
                        rows.append(make_row(base_info, "weather", w_val, conf[idx], n_boot=n_boot, seed=seed))

                    for t_val in sorted(set(times)):
                        idx = [i for i, v in enumerate(times) if v == t_val]
                        rows.append(make_row(base_info, "timeofday", t_val, conf[idx], n_boot=n_boot, seed=seed))

                    for c_val in sorted(set(combos)):
                        idx = [i for i, v in enumerate(combos) if v == c_val]
                        rows.append(make_row(base_info, "combo", c_val, conf[idx], n_boot=n_boot, seed=seed))
        else:
            iou_list = summary.get("iou_per_class", [None] * 19)
            row = {
                **base_info,
                "subset_key": "all",
                "subset_value": "all",
                "n_images": summary.get("n_images", 0),
                "n_classes_present": summary.get("n_classes_present", 0),
                "miou": fmt_float(summary.get("miou")),
                "miou_ci_lo": "",
                "miou_ci_hi": "",
                "pixel_acc": fmt_float(summary.get("pixel_acc")),
                "mean_acc": fmt_float(summary.get("mean_acc")),
            }
            for i in range(19):
                row[f"iou_{i:02d}"] = fmt_float(iou_list[i] if i < len(iou_list) else None)
            rows.append(row)

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MASTER_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Đã tổng hợp {len(summary_files)} lượt đánh giá -> {len(rows)} dòng tại {out_path}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tổng hợp kết quả đánh giá vào results/master.csv")
    parser.add_argument("--raw_dir", default="results/raw", help="Thư mục chứa kết quả thô")
    parser.add_argument("--meta_dir", default="data/meta", help="Thư mục chứa bdd_attr_*.csv")
    parser.add_argument("--out", default="results/master.csv", help="Đường dẫn master.csv")
    parser.add_argument("--n_boot", type=int, default=1000, help="Số lần lấy mẫu bootstrap (D13: 1000)")
    parser.add_argument("--seed", type=int, default=0, help="Seed cố định cho bootstrap")
    args = parser.parse_args()
    aggregate_results(
        raw_dir=args.raw_dir,
        meta_dir=args.meta_dir,
        out_csv=args.out,
        n_boot=args.n_boot,
        seed=args.seed,
    )
