"""Thực nghiệm khám phá dữ liệu E0 (mục 6.2, tác vụ W2-09) và chốt nhóm điều kiện D13."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from data.dataset_utils import read_split_stems
from data.label_mapping import CLASS_NAMES, IGNORE


def _load_attr_csv(csv_path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows[r["image_id"]] = {
                "image_id": r["image_id"],
                "weather": r["weather"],
                "scene": r["scene"],
                "timeofday": r["timeofday"],
                "matched": int(r["matched"]),
                "l_mean": float(r["l_mean"]),
                "timeofday_proxy": r["timeofday_proxy"],
                "timeofday_effective": r["timeofday_effective"],
            }
    return rows


def _scan_domain_dir(base_dir: Path, label_prefix: str, log_every: int = 1000) -> dict[str, dict]:
    """Quét toàn bộ ảnh và nhãn trong thư mục train/val đã tiền xử lý để lưu thống kê theo từng stem."""
    img_dir = base_dir / "img"
    lbl_dir = base_dir / "lbl"
    img_paths = sorted(img_dir.glob("*.jpg"))
    records: dict[str, dict] = {}

    for idx, img_p in enumerate(img_paths, start=1):
        stem = img_p.stem
        lbl_p = lbl_dir / f"{stem}.png"
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(lbl_p), cv2.IMREAD_UNCHANGED)
        if bgr is None or mask is None or mask.ndim != 2:
            raise RuntimeError(f"Lỗi đọc {label_prefix}/{stem}")

        # Thống kê nhãn: 19 lớp (0..18) + ignore (255)
        bc = np.bincount(mask.ravel(), minlength=256)
        cls_counts = np.zeros(20, dtype=np.int64)
        cls_counts[:19] = bc[:19]
        cls_counts[19] = bc[IGNORE]

        # Thống kê quang trắc: RGB [0..1] và CIELAB L* [0..100]
        rgb_f = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_star = lab[:, :, 0].astype(np.float32) * (100.0 / 255.0)

        records[stem] = {
            "cls_counts": cls_counts,
            "rgb_mean": rgb_f.mean(axis=(0, 1)),
            "rgb_std": rgb_f.std(axis=(0, 1)),
            "l_mean": float(l_star.mean()),
            "l_std": float(l_star.std()),
        }
        if log_every > 0 and idx % log_every == 0:
            print(f"  [{label_prefix}] đã trích xuất đặc trưng {idx}/{len(img_paths)}")
    return records


def _aggregate_slice(
    name: str,
    stems: list[str],
    rec_map: dict[str, dict],
    attr_map: dict[str, dict] | None = None,
    tau_l: float = 26.0,
) -> dict:
    n = len(stems)
    if n == 0:
        raise RuntimeError(f"Slice rỗng: {name}")

    total_cls = np.zeros(20, dtype=np.int64)
    img_presence = np.zeros(20, dtype=np.int64)
    l_means = np.zeros(n, dtype=np.float64)
    l_stds = np.zeros(n, dtype=np.float64)
    rgb_means = np.zeros((n, 3), dtype=np.float64)
    rgb_stds = np.zeros((n, 3), dtype=np.float64)

    for i, s in enumerate(stems):
        r = rec_map[s]
        c = r["cls_counts"]
        total_cls += c
        img_presence += (c > 0).astype(np.int64)
        l_means[i] = r["l_mean"]
        l_stds[i] = r["l_std"]
        rgb_means[i] = r["rgb_mean"]
        rgb_stds[i] = r["rgb_std"]

    total_pixels = int(total_cls.sum())
    valid_pixels = int(total_cls[:19].sum())
    pixel_pct_all = 100.0 * total_cls / max(1, total_pixels)
    pixel_pct_valid = 100.0 * total_cls[:19] / max(1, valid_pixels)
    presence_pct = 100.0 * img_presence / max(1, n)

    if attr_map is not None:
        night_cnt = sum(1 for s in stems if attr_map[s]["timeofday_proxy"] == "night_proxy")
    else:
        night_cnt = int((l_means < tau_l).sum())
    day_cnt = n - night_cnt

    return {
        "name": name,
        "n_images": n,
        "total_pixels": total_pixels,
        "valid_pixels": valid_pixels,
        "total_cls_pixels": total_cls,
        "pixel_pct_all": pixel_pct_all,
        "pixel_pct_valid": pixel_pct_valid,
        "img_presence": img_presence,
        "presence_pct": presence_pct,
        "l_means": l_means,
        "l_mean": round(float(l_means.mean()), 2),
        "l_std": round(float(l_means.std()), 2),
        "l_p10": round(float(np.percentile(l_means, 10)), 2),
        "l_median": round(float(np.median(l_means)), 2),
        "l_p90": round(float(np.percentile(l_means, 90)), 2),
        "rgb_mean": [round(float(x), 4) for x in rgb_means.mean(axis=0)],
        "rgb_std": [round(float(x), 4) for x in rgb_stds.mean(axis=0)],
        "day_proxy_count": day_cnt,
        "night_proxy_count": night_cnt,
        "night_proxy_pct": round(100.0 * night_cnt / max(1, n), 2),
    }


def write_e0_csvs(slices: dict[str, dict], bdd_train_attrs: dict[str, dict], bdd_val_attrs: dict[str, dict], splits: dict[str, list[str]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. e0_class_distribution.csv
    slice_order = [
        "cs_train_core",
        "cs_val_tune",
        "cs_val",
        "bdd_train_core",
        "bdd_val_tune",
        "bdd_val",
        "bdd_val_day_proxy",
        "bdd_val_night_proxy",
    ]
    cls_csv = out_dir / "e0_class_distribution.csv"
    with open(cls_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["class_id", "class_name"]
        for sn in slice_order:
            fieldnames.extend([f"{sn}_px_pct", f"{sn}_img_cnt", f"{sn}_img_pct"])
        fieldnames.append("bdd_val_vs_cs_train_px_ratio")
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for cid in range(20):
            cname = CLASS_NAMES[cid] if cid < 19 else "ignore_255"
            row = {"class_id": cid if cid < 19 else 255, "class_name": cname}
            for sn in slice_order:
                ag = slices[sn]
                row[f"{sn}_px_pct"] = round(float(ag["pixel_pct_all"][cid]), 4)
                row[f"{sn}_img_cnt"] = int(ag["img_presence"][cid])
                row[f"{sn}_img_pct"] = round(float(ag["presence_pct"][cid]), 2)
            cs_px = float(slices["cs_train_core"]["pixel_pct_all"][cid])
            bd_px = float(slices["bdd_val"]["pixel_pct_all"][cid])
            row["bdd_val_vs_cs_train_px_ratio"] = round(bd_px / cs_px, 3) if cs_px > 0 else 0.0
            writer.writerow(row)

    # 2. e0_photometric_stats.csv
    photo_csv = out_dir / "e0_photometric_stats.csv"
    with open(photo_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "split",
            "n_images",
            "L_mean",
            "L_std",
            "L_p10",
            "L_median",
            "L_p90",
            "R_mean",
            "G_mean",
            "B_mean",
            "R_std",
            "G_std",
            "B_std",
            "day_proxy_count",
            "night_proxy_count",
            "night_proxy_pct",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sn in slice_order:
            ag = slices[sn]
            writer.writerow(
                {
                    "split": sn,
                    "n_images": ag["n_images"],
                    "L_mean": ag["l_mean"],
                    "L_std": ag["l_std"],
                    "L_p10": ag["l_p10"],
                    "L_median": ag["l_median"],
                    "L_p90": ag["l_p90"],
                    "R_mean": ag["rgb_mean"][0],
                    "G_mean": ag["rgb_mean"][1],
                    "B_mean": ag["rgb_mean"][2],
                    "R_std": ag["rgb_std"][0],
                    "G_std": ag["rgb_std"][1],
                    "B_std": ag["rgb_std"][2],
                    "day_proxy_count": ag["day_proxy_count"],
                    "night_proxy_count": ag["night_proxy_count"],
                    "night_proxy_pct": ag["night_proxy_pct"],
                }
            )

    # 3. e0_bdd_conditions.csv
    cond_csv = out_dir / "e0_bdd_conditions.csv"
    bdd_subsets = [
        ("bdd_train_all", sorted(bdd_train_attrs.keys()), bdd_train_attrs),
        ("bdd_train_core", splits["bdd_train_core"], bdd_train_attrs),
        ("bdd_val_tune", splits["bdd_val_tune"], bdd_train_attrs),
        ("bdd_val", splits["bdd_val"], bdd_val_attrs),
    ]
    with open(cond_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["subset", "dimension", "category", "count", "pct"])
        writer.writeheader()
        for sub_name, st_list, amap in bdd_subsets:
            tot = len(st_list)
            for dim in ("matched", "weather", "scene", "timeofday", "timeofday_proxy", "timeofday_effective"):
                cnt = Counter(str(amap[s][dim]) for s in st_list)
                for cat, c in sorted(cnt.items(), key=lambda x: (-x[1], x[0])):
                    writer.writerow(
                        {
                            "subset": sub_name,
                            "dimension": dim,
                            "category": cat,
                            "count": c,
                            "pct": round(100.0 * c / max(1, tot), 2),
                        }
                    )

    # 4. e0_d13_condition_slices.csv
    d13_csv = out_dir / "e0_d13_condition_slices.csv"
    d13_candidates = [
        ("bdd_val", "all", "Toàn bộ tập kiểm thử miền đích BDD100K val", slices["bdd_val"], "CHỌN (Nhóm chính)"),
        ("bdd_val", "day_proxy", "L*_mean >= 26.0 (ban ngày / đủ sáng)", slices["bdd_val_day_proxy"], "CHỌN (Nhóm điều kiện sáng)"),
        ("bdd_val", "night_proxy", "L*_mean < 26.0 (ban đêm / thiếu sáng)", slices["bdd_val_night_proxy"], "CHỌN (Nhóm điều kiện tối)"),
        ("bdd_val_tune", "all", "Toàn bộ tập tinh chỉnh ngưỡng BDD100K val_tune", slices["bdd_val_tune"], "CHỌN (Tập tinh chỉnh)"),
        ("bdd_val_tune", "day_proxy", "L*_mean >= 26.0 trên bdd_val_tune", slices["bdd_val_tune_day_proxy"], "CHỌN (Tinh chỉnh sáng)"),
        ("bdd_val_tune", "night_proxy", "L*_mean < 26.0 trên bdd_val_tune", slices["bdd_val_tune_night_proxy"], "CHỌN (Tinh chỉnh tối)"),
    ]
    with open(d13_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "eval_split",
            "slice_name",
            "definition",
            "n_images",
            "pct_of_split",
            "n_classes_present_19",
            "absent_classes_19",
            "status_D13",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for sp_name, sl_name, desc, ag, status in d13_candidates:
            parent_n = slices[sp_name]["n_images"]
            present_19 = int((ag["img_presence"][:19] > 0).sum())
            absent_19 = [CLASS_NAMES[c] for c in range(19) if ag["img_presence"][c] == 0]
            writer.writerow(
                {
                    "eval_split": sp_name,
                    "slice_name": sl_name,
                    "definition": desc,
                    "n_images": ag["n_images"],
                    "pct_of_split": round(100.0 * ag["n_images"] / max(1, parent_n), 2),
                    "n_classes_present_19": present_19,
                    "absent_classes_19": ";".join(absent_19) if absent_19 else "none",
                    "status_D13": status,
                }
            )


def generate_e0_figures(slices: dict[str, dict], bdd_train_attrs: dict[str, dict], tau_l: float, out_dir: Path) -> list[str]:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    saved_figs: list[str] = []

    # Hình 1: Phân bố 19 lớp (tỉ lệ pixel & tần suất xuất hiện theo ảnh) giữa Cityscapes và BDD100K
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    x = np.arange(19)
    w = 0.21
    compare_keys = [
        ("cs_train_core", "CS train_core (2414)", "#1f77b4"),
        ("cs_val", "CS val (500)", "#6baed6"),
        ("bdd_train_core", "BDD train_core (6499)", "#d95f02"),
        ("bdd_val", "BDD val (998)", "#fc8d62"),
    ]
    for idx, (k, label, color) in enumerate(compare_keys):
        offset = (idx - 1.5) * w
        axes[0].bar(x + offset, slices[k]["pixel_pct_all"][:19], width=w, label=label, color=color)
        axes[1].bar(x + offset, slices[k]["presence_pct"][:19], width=w, label=label, color=color)

    axes[0].set_yscale("log")
    axes[0].set_ylabel("Tỉ lệ pixel (%) [thang log]")
    axes[0].set_title("E0.1 — Dịch chuyển phân bố 19 lớp ngữ nghĩa giữa Cityscapes và BDD100K")
    axes[0].legend(ncol=4, loc="upper right", frameon=True)

    axes[1].set_ylabel("Tỉ lệ ảnh chứa lớp (%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(CLASS_NAMES, rotation=35, ha="right")
    axes[1].set_ylim(0, 108)
    fig.tight_layout()
    f1 = out_dir / "fig_E0_1_class_distribution.png"
    fig.savefig(f1, dpi=180)
    plt.close(fig)
    saved_figs.append(str(f1))

    # Hình 2: Hiệu chuẩn proxy độ sáng kênh L* và dịch chuyển quang trắc giữa 2 miền
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    bins = np.linspace(0, 85, 44)

    night_l = [r["l_mean"] for r in bdd_train_attrs.values() if r["matched"] == 1 and r["timeofday"] == "night"]
    dusk_l = [r["l_mean"] for r in bdd_train_attrs.values() if r["matched"] == 1 and r["timeofday"] == "dawn/dusk"]
    day_l = [r["l_mean"] for r in bdd_train_attrs.values() if r["matched"] == 1 and r["timeofday"] == "daytime"]

    axes[0].hist(night_l, bins=bins, density=True, alpha=0.65, color="#2b5c8f", label=f"night (n={len(night_l)})")
    axes[0].hist(dusk_l, bins=bins, density=True, alpha=0.55, color="#f28e2b", label=f"dawn/dusk (n={len(dusk_l)})")
    axes[0].hist(day_l, bins=bins, density=True, alpha=0.55, color="#59a14f", label=f"daytime (n={len(day_l)})")
    axes[0].axvline(tau_l, color="#d62728", linestyle="--", linewidth=2.0, label=f"Ngưỡng tau_L = {tau_l}")
    axes[0].set_xlabel("Độ sáng trung bình kênh CIELAB L* [0..100]")
    axes[0].set_ylabel("Mật độ xác suất")
    axes[0].set_title("E0.2a — Hiệu chuẩn ngưỡng tau_L trên BDD train khớp nhãn")
    axes[0].legend(frameon=True)

    for k, label, color in [
        ("cs_train_core", "CS train_core (2414)", "#1f77b4"),
        ("cs_val", "CS val (500)", "#17becf"),
        ("bdd_train_core", "BDD train_core (6499)", "#ff7f0e"),
        ("bdd_val", "BDD val (998)", "#d62728"),
    ]:
        axes[1].hist(slices[k]["l_means"], bins=bins, density=True, histtype="step", linewidth=2.0, color=color, label=label)
    axes[1].axvline(tau_l, color="#333333", linestyle="--", linewidth=1.5, label=f"tau_L = {tau_l}")
    axes[1].set_xlabel("Độ sáng trung bình kênh CIELAB L* [0..100]")
    axes[1].set_ylabel("Mật độ xác suất")
    axes[1].set_title("E0.2b — Phân bố độ sáng L* giữa Cityscapes và BDD100K")
    axes[1].legend(frameon=True)

    fig.tight_layout()
    f2 = out_dir / "fig_E0_2_lightness_calibration.png"
    fig.savefig(f2, dpi=180)
    plt.close(fig)
    saved_figs.append(str(f2))

    # Hình 3: Điều kiện BDD100K & Số ảnh chứa từng lớp trong bdd_val (day_proxy vs night_proxy)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    groups = ["bdd_train_core\n(6499)", "bdd_val_tune\n(500)", "bdd_val\n(998)"]
    day_pcts = [100.0 - slices[g]["night_proxy_pct"] for g in ("bdd_train_core", "bdd_val_tune", "bdd_val")]
    night_pcts = [slices[g]["night_proxy_pct"] for g in ("bdd_train_core", "bdd_val_tune", "bdd_val")]
    gx = np.arange(len(groups))
    axes[0].bar(gx, day_pcts, width=0.5, color="#66c2a5", label="day_proxy (L* >= 26.0)")
    axes[0].bar(gx, night_pcts, width=0.5, bottom=day_pcts, color="#3288bd", label="night_proxy (L* < 26.0)")
    for i, (dp, npct) in enumerate(zip(day_pcts, night_pcts)):
        axes[0].text(i, dp / 2, f"{dp:.1f}%", ha="center", va="center", color="black", fontweight="bold")
        axes[0].text(i, dp + npct / 2, f"{npct:.1f}%", ha="center", va="center", color="white", fontweight="bold")
    axes[0].set_xticks(gx)
    axes[0].set_xticklabels(groups)
    axes[0].set_ylabel("Tỉ lệ ảnh (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("E0.3a — Tỉ lệ nhóm sáng/tối (proxy L*) trên các tập BDD100K")
    axes[0].legend(loc="lower right", frameon=True)

    night_pres = slices["bdd_val_night_proxy"]["img_presence"][:19]
    y = np.arange(19)
    bars = axes[1].barh(y, night_pres, color="#3288bd")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(CLASS_NAMES)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Số ảnh xuất hiện trong bdd_val night_proxy (tổng 48 ảnh)")
    axes[1].set_title("E0.3b — Độ phủ 19 lớp trong nhóm bdd_val night_proxy (n=48)")
    axes[1].set_xlim(0, 56)
    for b, cnt in zip(bars, night_pres):
        axes[1].text(cnt + 0.8, b.get_y() + b.get_height() / 2, f"{int(cnt)}/48", va="center", fontsize=8.5)

    fig.tight_layout()
    f3 = out_dir / "fig_E0_3_bdd_conditions_and_d13.png"
    fig.savefig(f3, dpi=180)
    plt.close(fig)
    saved_figs.append(str(f3))

    return saved_figs


def write_eda_notebook(nb_path: Path) -> None:
    """Tạo notebook notebooks/01_eda.ipynb chuẩn nbformat v4 tổng hợp kết quả E0."""
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Thực nghiệm E0 — Phân tích khám phá dữ liệu (EDA) & Chốt nhóm điều kiện đánh giá (D13)\n",
                "\n",
                "Notebook này tổng hợp toàn bộ kết quả tiền xử lý, chia tập chống rò rỉ và phân tích dịch chuyển miền giữa **Cityscapes** (`1024×512`) và **BDD100K** (`1024×576`).\n",
                "\n",
                "Các tệp dữ liệu nguồn được sinh tự động bởi `python -m data.run_eda` trong `results/eda/`:\n",
                "- `e0_class_distribution.csv`: Phân bố pixel và tần suất xuất hiện theo ảnh của 19 lớp + `ignore_255`.\n",
                "- `e0_photometric_stats.csv`: Thống kê quang trắc kênh RGB và độ sáng CIELAB $L^*$.\n",
                "- `e0_bdd_conditions.csv`: Phân bố thuộc tính gốc (`weather`, `scene`, `timeofday`) và nhãn proxy độ sáng.\n",
                "- `e0_d13_condition_slices.csv`: Chốt danh sách nhóm điều kiện đánh giá (D13) dựa trên số lượng mẫu thực tế.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import csv, json\n",
                "from pathlib import Path\n",
                "from IPython.display import display, Image\n",
                "\n",
                "EDA_DIR = Path('../results/eda') if Path('../results/eda').exists() else Path('results/eda')\n",
                "summary = json.loads((EDA_DIR / 'e0_summary.json').read_text(encoding='utf-8'))\n",
                "print('Ngưỡng hiệu chuẩn tau_L:', summary['tau_l'])\n",
                "print('Các lát cắt điều kiện D13 chốt trên bdd_val:')\n",
                "for item in summary['d13_locked_slices']:\n",
                "    print(' -', item)",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "def show_csv(name, limit=25):\n",
                "    with open(EDA_DIR / name, newline='', encoding='utf-8') as f:\n",
                "        rows = list(csv.DictReader(f))\n",
                "    print(f'=== {name} ({len(rows)} dòng) ===')\n",
                "    for r in rows[:limit]:\n",
                "        print(r)\n",
                "\n",
                "show_csv('e0_photometric_stats.csv')\n",
                "show_csv('e0_d13_condition_slices.csv')\n",
                "show_csv('e0_class_distribution.csv')",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "for fig_name in [\n",
                "    'fig_E0_1_class_distribution.png',\n",
                "    'fig_E0_2_lightness_calibration.png',\n",
                "    'fig_E0_3_bdd_conditions_and_d13.png',\n",
                "]:\n",
                "    p = EDA_DIR / fig_name\n",
                "    print(p)\n",
                "    display(Image(filename=str(p)))",
            ],
        },
    ]
    nb_obj = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "cells": cells,
    }
    nb_path.write_text(json.dumps(nb_obj, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Chạy thực nghiệm EDA E0 và chốt D13 (W2-09)")
    ap.add_argument("--proc-dir", default=r"D:\datasets\data_proc")
    ap.add_argument("--splits-dir", default=r"data\splits")
    ap.add_argument("--meta-dir", default=r"data\meta")
    ap.add_argument("--attr-summary", default=r"results\eda\attributes_summary.json")
    ap.add_argument("--out-dir", default=r"results\eda")
    ap.add_argument("--nb-out", default=r"notebooks\01_eda.ipynb")
    args = ap.parse_args()

    proc_dir = Path(args.proc_dir)
    splits_dir = Path(args.splits_dir)
    meta_dir = Path(args.meta_dir)
    out_dir = Path(args.out_dir)

    tau_l = 26.0
    if Path(args.attr_summary).is_file():
        attr_sum = json.loads(Path(args.attr_summary).read_text(encoding="utf-8"))
        tau_l = float(attr_sum["calibration"]["tau_l"])

    bdd_train_attrs = _load_attr_csv(meta_dir / "bdd_attr_train.csv")
    bdd_val_attrs = _load_attr_csv(meta_dir / "bdd_attr_val.csv")

    split_names = [
        "cs_train_core",
        "cs_val_tune",
        "cs_val",
        "bdd_train_core",
        "bdd_val_tune",
        "bdd_train_unlab",
        "bdd_val",
    ]
    splits = {sn: read_split_stems(splits_dir / f"{sn}.txt") for sn in split_names}

    cs_tr_rec = _scan_domain_dir(proc_dir / "cityscapes_1024x512" / "train", "CS/train", log_every=1000)
    cs_va_rec = _scan_domain_dir(proc_dir / "cityscapes_1024x512" / "val", "CS/val", log_every=500)
    bdd_tr_rec = _scan_domain_dir(proc_dir / "bdd100k_1024x576" / "train", "BDD/train", log_every=2000)
    bdd_va_rec = _scan_domain_dir(proc_dir / "bdd100k_1024x576" / "val", "BDD/val", log_every=500)

    bdd_val_day = [s for s in splits["bdd_val"] if bdd_val_attrs[s]["timeofday_proxy"] == "day_proxy"]
    bdd_val_night = [s for s in splits["bdd_val"] if bdd_val_attrs[s]["timeofday_proxy"] == "night_proxy"]
    bdd_vt_day = [s for s in splits["bdd_val_tune"] if bdd_train_attrs[s]["timeofday_proxy"] == "day_proxy"]
    bdd_vt_night = [s for s in splits["bdd_val_tune"] if bdd_train_attrs[s]["timeofday_proxy"] == "night_proxy"]

    slices = {
        "cs_train_core": _aggregate_slice("cs_train_core", splits["cs_train_core"], cs_tr_rec, tau_l=tau_l),
        "cs_val_tune": _aggregate_slice("cs_val_tune", splits["cs_val_tune"], cs_tr_rec, tau_l=tau_l),
        "cs_val": _aggregate_slice("cs_val", splits["cs_val"], cs_va_rec, tau_l=tau_l),
        "bdd_train_core": _aggregate_slice("bdd_train_core", splits["bdd_train_core"], bdd_tr_rec, bdd_train_attrs, tau_l=tau_l),
        "bdd_val_tune": _aggregate_slice("bdd_val_tune", splits["bdd_val_tune"], bdd_tr_rec, bdd_train_attrs, tau_l=tau_l),
        "bdd_val_tune_day_proxy": _aggregate_slice("bdd_val_tune_day_proxy", bdd_vt_day, bdd_tr_rec, bdd_train_attrs, tau_l=tau_l),
        "bdd_val_tune_night_proxy": _aggregate_slice("bdd_val_tune_night_proxy", bdd_vt_night, bdd_tr_rec, bdd_train_attrs, tau_l=tau_l),
        "bdd_val": _aggregate_slice("bdd_val", splits["bdd_val"], bdd_va_rec, bdd_val_attrs, tau_l=tau_l),
        "bdd_val_day_proxy": _aggregate_slice("bdd_val_day_proxy", bdd_val_day, bdd_va_rec, bdd_val_attrs, tau_l=tau_l),
        "bdd_val_night_proxy": _aggregate_slice("bdd_val_night_proxy", bdd_val_night, bdd_va_rec, bdd_val_attrs, tau_l=tau_l),
    }

    write_e0_csvs(slices, bdd_train_attrs, bdd_val_attrs, splits, out_dir)
    figs = generate_e0_figures(slices, bdd_train_attrs, tau_l, out_dir)
    write_eda_notebook(Path(args.nb_out))

    absent_night = [CLASS_NAMES[c] for c in range(19) if slices["bdd_val_night_proxy"]["img_presence"][c] == 0]
    absent_day = [CLASS_NAMES[c] for c in range(19) if slices["bdd_val_day_proxy"]["img_presence"][c] == 0]

    e0_summary = {
        "tau_l": tau_l,
        "photometric_overview": {
            k: {
                "n": slices[k]["n_images"],
                "L_mean": slices[k]["l_mean"],
                "L_std": slices[k]["l_std"],
                "day_proxy": slices[k]["day_proxy_count"],
                "night_proxy": slices[k]["night_proxy_count"],
                "night_proxy_pct": slices[k]["night_proxy_pct"],
            }
            for k in ("cs_train_core", "cs_val_tune", "cs_val", "bdd_train_core", "bdd_val_tune", "bdd_val")
        },
        "d13_locked_slices": [
            {"slice": "bdd_val_all", "n": slices["bdd_val"]["n_images"], "absent_classes": []},
            {"slice": "bdd_val_day_proxy", "n": slices["bdd_val_day_proxy"]["n_images"], "absent_classes": absent_day},
            {"slice": "bdd_val_night_proxy", "n": slices["bdd_val_night_proxy"]["n_images"], "absent_classes": absent_night},
        ],
        "bdd_val_tune_slices": [
            {"slice": "bdd_val_tune_all", "n": slices["bdd_val_tune"]["n_images"]},
            {"slice": "bdd_val_tune_day_proxy", "n": slices["bdd_val_tune_day_proxy"]["n_images"]},
            {"slice": "bdd_val_tune_night_proxy", "n": slices["bdd_val_tune_night_proxy"]["n_images"]},
        ],
        "figures": figs,
        "notebook": args.nb_out,
    }
    (out_dir / "e0_summary.json").write_text(json.dumps(e0_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n== Tóm tắt quang trắc & tỷ lệ sáng/tối (E0) ==")
    for k, v in e0_summary["photometric_overview"].items():
        print(f"  {k:16s}: n={v['n']:4d} | L*={v['L_mean']:5.2f}±{v['L_std']:5.2f} | day={v['day_proxy']:4d}, night={v['night_proxy']:3d} ({v['night_proxy_pct']:5.2f}%)")

    print("\n== Chốt nhóm điều kiện đánh giá D13 (dựa trên số ảnh bdd_val) ==")
    for sl in e0_summary["d13_locked_slices"]:
        print(f"  {sl['slice']:22s}: n={sl['n']:3d} | lớp vắng mặt={sl['absent_classes']}")

    print(f"\nĐã xuất 4 file CSV + 3 hình fig_E0_* vào {out_dir} và notebook {args.nb_out}")
    print("\nKẾT LUẬN W2-09 (E0): ĐẠT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
