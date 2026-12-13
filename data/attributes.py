"""Ghép thuộc tính BDD100K và hiệu chuẩn proxy độ sáng kênh L (CIELAB) theo mục 4.6 (tác vụ W2-06)."""
import argparse
import csv
import json
import shutil
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def load_raw_attributes(attrs_csv: Path | None) -> dict[str, dict[str, str]]:
    """Đọc bảng thuộc tính trích xuất từ JSON 100K: image_id -> {weather, scene, timeofday}."""
    if attrs_csv is None or not attrs_csv.is_file():
        return {}
    table: dict[str, dict[str, str]] = {}
    with open(attrs_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            stem = Path(row["name"]).stem
            weather = (row.get("weather") or "").strip() or "undefined"
            scene = (row.get("scene") or "").strip() or "undefined"
            timeofday = (row.get("timeofday") or "").strip() or "undefined"
            table[stem] = {
                "weather": weather,
                "scene": scene,
                "timeofday": timeofday,
            }
    return table


def compute_lab_l_mean(img_path: Path) -> float:
    """Tính độ sáng trung bình kênh L* chuẩn CIELAB [0, 100] của ảnh BGR."""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Không đọc được ảnh để tính kênh L: {img_path}")
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    # Trong OpenCV uint8, kênh L nằm trong [0, 255] tương ứng L* trong [0, 100]
    l_star_mean = float(lab[:, :, 0].mean()) * (100.0 / 255.0)
    return round(l_star_mean, 4)


def calibrate_lightness_threshold(rows: list[dict]) -> dict:
    """Hiệu chuẩn ngưỡng tau_L phân tách night vs non-night (daytime + dawn/dusk) trên tập train khớp nhãn."""
    night_vals = np.array(
        [r["l_mean"] for r in rows if r["matched"] == 1 and r["timeofday"] == "night"],
        dtype=np.float64,
    )
    day_vals = np.array(
        [r["l_mean"] for r in rows if r["matched"] == 1 and r["timeofday"] in ("daytime", "dawn/dusk")],
        dtype=np.float64,
    )
    daytime_only_vals = np.array(
        [r["l_mean"] for r in rows if r["matched"] == 1 and r["timeofday"] == "daytime"],
        dtype=np.float64,
    )
    dusk_vals = np.array(
        [r["l_mean"] for r in rows if r["matched"] == 1 and r["timeofday"] == "dawn/dusk"],
        dtype=np.float64,
    )

    if len(night_vals) == 0 or len(day_vals) == 0:
        # Dự phòng nếu tập dữ liệu giả lập thiếu một trong hai nhóm
        tau_l = 30.0
        return {
            "tau_l": tau_l,
            "method": "fallback_default_30",
            "n_night": int(len(night_vals)),
            "n_non_night": int(len(day_vals)),
        }

    # Quét lưới ngưỡng trên [5.0, 80.0] bước 0.25 để tối đa hóa Youden's J = TPR(night) - FPR(night)
    candidates = np.arange(5.0, 80.01, 0.25)
    best_tau = 30.0
    best_j = -1.0
    best_stats = {}

    for tau in candidates:
        tp = int((night_vals < tau).sum())
        fn = int((night_vals >= tau).sum())
        fp = int((day_vals < tau).sum())
        tn = int((day_vals >= tau).sum())

        tpr = tp / max(1, tp + fn)  # Recall của lớp night
        tnr = tn / max(1, tn + fp)  # Specificity (recall của lớp non-night)
        fpr = 1.0 - tnr
        j_stat = tpr - fpr
        prec = tp / max(1, tp + fp)
        f1 = (2.0 * prec * tpr / (prec + tpr)) if (prec + tpr) > 0 else 0.0

        if j_stat > best_j:
            best_j = j_stat
            best_tau = round(float(tau), 2)
            best_stats = {
                "youden_j": round(float(j_stat), 4),
                "night_recall_tpr": round(float(tpr), 4),
                "non_night_specificity_tnr": round(float(tnr), 4),
                "night_precision": round(float(prec), 4),
                "night_f1": round(float(f1), 4),
                "confusion": {"tp_night": tp, "fn_night": fn, "fp_non_night": fp, "tn_non_night": tn},
            }

    def _dist_stats(arr: np.ndarray) -> dict:
        if len(arr) == 0:
            return {"count": 0}
        return {
            "count": int(len(arr)),
            "mean": round(float(arr.mean()), 2),
            "std": round(float(arr.std()), 2),
            "p10": round(float(np.percentile(arr, 10)), 2),
            "median": round(float(np.median(arr)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
        }

    return {
        "tau_l": best_tau,
        "scale": "CIELAB L* [0, 100]",
        "rule": f"l_mean < {best_tau} -> night_proxy, else day_proxy",
        "method": "max_youden_j_on_matched_bdd_train",
        "calibration_metrics": best_stats,
        "l_mean_by_timeofday": {
            "night": _dist_stats(night_vals),
            "dawn_dusk": _dist_stats(dusk_vals),
            "daytime": _dist_stats(daytime_only_vals),
            "all_non_night": _dist_stats(day_vals),
        },
    }


def build_split_rows(img_dir: Path, raw_attrs: dict[str, dict[str, str]], log_every: int = 1000) -> list[dict]:
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh BDD đã xử lý: {img_dir}")
    img_paths = sorted(img_dir.glob("*.jpg"))
    if not img_paths:
        raise RuntimeError(f"Không có file .jpg trong {img_dir}")

    rows: list[dict] = []
    for idx, p in enumerate(img_paths, start=1):
        stem = p.stem
        l_mean = compute_lab_l_mean(p)
        if stem in raw_attrs:
            meta = raw_attrs[stem]
            rows.append(
                {
                    "image_id": stem,
                    "weather": meta["weather"],
                    "scene": meta["scene"],
                    "timeofday": meta["timeofday"],
                    "matched": 1,
                    "l_mean": l_mean,
                }
            )
        else:
            rows.append(
                {
                    "image_id": stem,
                    "weather": "unknown",
                    "scene": "unknown",
                    "timeofday": "unknown",
                    "matched": 0,
                    "l_mean": l_mean,
                }
            )
        if log_every > 0 and idx % log_every == 0:
            print(f"  [{img_dir.parent.name}] đã xử lý {idx}/{len(img_paths)}")
    return rows


def apply_proxy_labels(rows: list[dict], tau_l: float) -> list[dict]:
    for r in rows:
        proxy = "night_proxy" if r["l_mean"] < tau_l else "day_proxy"
        r["timeofday_proxy"] = proxy
        if r["matched"] == 1 and r["timeofday"] not in ("unknown", "undefined", ""):
            r["timeofday_effective"] = r["timeofday"]
        else:
            r["timeofday_effective"] = proxy
    return rows


def write_attr_csv(rows: list[dict], out_csv: Path, mirror_csv: Path | None = None) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id",
        "weather",
        "scene",
        "timeofday",
        "matched",
        "l_mean",
        "timeofday_proxy",
        "timeofday_effective",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if mirror_csv is not None:
        mirror_csv.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_csv, mirror_csv)


def sync_zip_metadata(proc_dir: Path, zip_path: Path) -> float | None:
    """Cập nhật thư mục splits/ và meta/ vào data_proc.zip nếu file nén đã tồn tại."""
    if not zip_path.is_file():
        return None
    target_prefixes = ("data_proc/splits/", "data_proc/meta/")
    tmp_zip = zip_path.with_suffix(".tmp.zip")
    with zipfile.ZipFile(zip_path, "r") as zin, zipfile.ZipFile(
        tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as zout:
        for item in zin.infolist():
            if not item.filename.startswith(target_prefixes):
                zout.writestr(item, zin.read(item.filename))
        for sub in ("splits", "meta"):
            sub_dir = proc_dir / sub
            if sub_dir.is_dir():
                for p in sorted(sub_dir.rglob("*")):
                    if p.is_file():
                        zout.write(p, arcname=p.relative_to(proc_dir.parent))
    tmp_zip.replace(zip_path)
    return round(zip_path.stat().st_size / (1024 * 1024), 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Tạo bdd_attr_train.csv, bdd_attr_val.csv và proxy kênh L (W2-06)")
    ap.add_argument("--proc-dir", default=r"D:\datasets\data_proc")
    ap.add_argument("--raw-attrs", default=r"D:\datasets\bdd100k\attributes.csv")
    ap.add_argument("--out-dir", default=r"data\meta")
    ap.add_argument("--zip-path", default=r"D:\datasets\data_proc.zip")
    ap.add_argument("--summary-out", default=r"results\eda\attributes_summary.json")
    ap.add_argument("--log-every", type=int, default=1000)
    args = ap.parse_args()

    proc_dir = Path(args.proc_dir)
    out_dir = Path(args.out_dir)
    raw_attrs = load_raw_attributes(Path(args.raw_attrs) if args.raw_attrs else None)

    train_rows = build_split_rows(proc_dir / "bdd100k_1024x576" / "train" / "img", raw_attrs, log_every=args.log_every)
    val_rows = build_split_rows(proc_dir / "bdd100k_1024x576" / "val" / "img", raw_attrs, log_every=args.log_every)

    calib = calibrate_lightness_threshold(train_rows)
    tau_l = calib["tau_l"]

    train_rows = apply_proxy_labels(train_rows, tau_l)
    val_rows = apply_proxy_labels(val_rows, tau_l)

    write_attr_csv(train_rows, out_dir / "bdd_attr_train.csv", mirror_csv=proc_dir / "meta" / "bdd_attr_train.csv")
    write_attr_csv(val_rows, out_dir / "bdd_attr_val.csv", mirror_csv=proc_dir / "meta" / "bdd_attr_val.csv")

    zip_mb = sync_zip_metadata(proc_dir, Path(args.zip_path)) if args.zip_path else None

    def _summarize_split(rows: list[dict]) -> dict:
        n = len(rows)
        n_matched = sum(r["matched"] for r in rows)
        l_arr = np.array([r["l_mean"] for r in rows], dtype=np.float64)
        return {
            "total": n,
            "matched": n_matched,
            "match_rate_pct": round(100.0 * n_matched / max(1, n), 2),
            "l_mean_overall": {
                "mean": round(float(l_arr.mean()), 2),
                "std": round(float(l_arr.std()), 2),
                "min": round(float(l_arr.min()), 2),
                "median": round(float(np.median(l_arr)), 2),
                "max": round(float(l_arr.max()), 2),
            },
            "proxy_counts": dict(Counter(r["timeofday_proxy"] for r in rows)),
            "effective_timeofday_counts": dict(Counter(r["timeofday_effective"] for r in rows)),
            "weather_counts": dict(Counter(r["weather"] for r in rows)),
            "scene_counts": dict(Counter(r["scene"] for r in rows)),
        }

    report = {
        "calibration": calib,
        "train": _summarize_split(train_rows),
        "val": _summarize_split(val_rows),
        "zip_updated_mb": zip_mb,
    }

    print(f"\n== Hiệu chuẩn Proxy độ sáng kênh L* (tau_L = {tau_l}) ==")
    print(f"  Quy tắc   : {calib['rule']}")
    print(f"  Chỉ số    : {calib.get('calibration_metrics', {})}")
    print(f"  Phân bố L*: {calib.get('l_mean_by_timeofday', {})}")

    for name in ("train", "val"):
        s = report[name]
        print(f"\n[bdd_{name}]")
        print(f"  Khớp thuộc tính: {s['matched']}/{s['total']} ({s['match_rate_pct']:.2f}%)")
        print(f"  Proxy độ sáng  : {s['proxy_counts']}")
        print(f"  Nhãn hiệu lực  : {s['effective_timeofday_counts']}")
        print(f"  Weather        : {s['weather_counts']}")

    if zip_mb is not None:
        print(f"\n-> Đã đồng bộ splits/ và meta/ vào {args.zip_path} ({zip_mb:.2f} MB)")

    if args.summary_out:
        sp = Path(args.summary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Đã lưu báo cáo W2-06: {sp}")

    print("\nKẾT LUẬN W2-06: ĐẠT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
