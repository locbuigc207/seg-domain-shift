"""Kiểm tra toàn diện dữ liệu BDD100K theo mục 4.2 (tác vụ W2-02)."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from data.label_mapping import CLASS_NAMES, IGNORE

ALLOWED_LABELS = set(range(19)) | {IGNORE}


def load_exclusions(fixes_csv: Path | None) -> dict[str, set[str]]:
    """Đọc danh sách image_id bị loại (action == 'exclude') theo split từ rotation_fixes.csv."""
    excluded: dict[str, set[str]] = {"train": set(), "val": set()}
    if fixes_csv is None or not fixes_csv.is_file():
        return excluded
    with open(fixes_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            action = (row.get("action") or "").strip().lower()
            split = (row.get("split") or "").strip()
            image_id = (row.get("image_id") or "").strip()
            if action == "exclude" and split in excluded and image_id:
                excluded[split].add(image_id)
    return excluded


def load_attributes_table(attrs_path: Path | None) -> dict[str, dict[str, str]]:
    """Nạp bảng thuộc tính từ CSV (đã rút từ JSON 100K) hoặc trực tiếp từ thư mục JSON."""
    if attrs_path is None:
        return {}
    if not attrs_path.exists():
        raise FileNotFoundError(f"Không tìm thấy nguồn thuộc tính: {attrs_path}")

    table: dict[str, dict[str, str]] = {}
    if attrs_path.is_file() and attrs_path.suffix.lower() == ".csv":
        with open(attrs_path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                stem = Path(row["name"]).stem
                table[stem] = {
                    "split100k": (row.get("split100k") or "").strip(),
                    "weather": (row.get("weather") or "").strip(),
                    "timeofday": (row.get("timeofday") or "").strip(),
                    "scene": (row.get("scene") or "").strip(),
                }
        return table

    json_files = [attrs_path] if attrs_path.is_file() else sorted(attrs_path.rglob("bdd100k_labels_images_*.json"))
    for jf in json_files:
        split_guess = "val" if "val" in jf.stem else ("train" if "train" in jf.stem else "")
        data = json.loads(jf.read_text(encoding="utf-8"))
        for item in data:
            stem = Path(item["name"]).stem
            attrs = item.get("attributes") or {}
            table[stem] = {
                "split100k": split_guess,
                "weather": (attrs.get("weather") or "").strip(),
                "timeofday": (attrs.get("timeofday") or "").strip(),
                "scene": (attrs.get("scene") or "").strip(),
            }
    return table


def check_bdd100k(
    root: Path,
    attrs_path: Path | None = None,
    fixes_csv: Path | None = None,
    expect_size: tuple[int, int] = (1280, 720),
    expect_counts: dict[str, int] | None = None,
    log_every: int = 1000,
) -> dict:
    """Thực hiện đủ 5 kiểm tra của mục 4.2 trên dữ liệu BDD100K."""
    if expect_counts is None:
        expect_counts = {"train": 6999, "val": 998}

    excluded_map = load_exclusions(fixes_csv)
    attr_table = load_attributes_table(attrs_path)
    errors: list[str] = []
    report_data: dict = {
        "root": str(root),
        "expect_size_wh": list(expect_size),
        "excluded_ids": {k: sorted(v) for k, v in excluded_map.items()},
        "splits": {},
        "passed": False,
    }

    for split in ("train", "val"):
        img_dir = root / "images" / "10k" / split
        msk_dir = root / "labels" / "sem_seg" / "masks" / split
        if not img_dir.is_dir() or not msk_dir.is_dir():
            errors.append(f"{split}: thiếu thư mục {img_dir} hoặc {msk_dir}")
            continue

        raw_imgs = {p.stem: p for p in sorted(img_dir.glob("*.jpg"))}
        raw_msks = {p.stem: p for p in sorted(msk_dir.glob("*.png"))}
        excl = excluded_map.get(split, set())

        imgs = {k: v for k, v in raw_imgs.items() if k not in excl}
        msks = {k: v for k, v in raw_msks.items() if k not in excl}
        paired_stems = sorted(set(imgs) & set(msks))

        # (1) Số ảnh và ghép 1-1
        missing_msks = sorted(set(imgs) - set(msks))
        missing_imgs = sorted(set(msks) - set(imgs))
        if missing_msks or missing_imgs:
            errors.append(f"{split}: lệch cặp ảnh-mask (thiếu mask={len(missing_msks)}, thiếu ảnh={len(missing_imgs)})")
        if split in expect_counts and len(paired_stems) != expect_counts[split]:
            errors.append(f"{split}: số cặp hợp lệ {len(paired_stems)} != kỳ vọng {expect_counts[split]}")

        # (2) Kích thước & (3) np.unique trên toàn bộ nhãn
        img_sizes: Counter[tuple[int, int]] = Counter()
        msk_sizes: Counter[tuple[int, int]] = Counter()
        bad_img_size: list[str] = []
        bad_msk_size: list[str] = []
        bad_msk_mode: list[str] = []
        hist = np.zeros(256, dtype=np.int64)

        for idx, stem in enumerate(paired_stems, start=1):
            with Image.open(imgs[stem]) as im:
                wh = im.size
            img_sizes[wh] += 1
            if wh != expect_size:
                bad_img_size.append(f"{stem}:{wh}")

            with Image.open(msks[stem]) as m:
                arr = np.array(m)
            if arr.ndim != 2:
                bad_msk_mode.append(f"{stem}:ndim={arr.ndim}")
                continue
            m_wh = (int(arr.shape[1]), int(arr.shape[0]))
            msk_sizes[m_wh] += 1
            if m_wh != expect_size:
                bad_msk_size.append(f"{stem}:{m_wh}")

            hist += np.bincount(arr.ravel(), minlength=256)
            if log_every > 0 and idx % log_every == 0:
                print(f"  [{split}] đã quét {idx}/{len(paired_stems)}")

        if bad_img_size:
            errors.append(f"{split}: {len(bad_img_size)} ảnh sai kích thước {expect_size} (ví dụ: {bad_img_size[:3]})")
        if bad_msk_size:
            errors.append(f"{split}: {len(bad_msk_size)} nhãn sai kích thước {expect_size} (ví dụ: {bad_msk_size[:3]})")
        if bad_msk_mode:
            errors.append(f"{split}: {len(bad_msk_mode)} nhãn không phải 1 kênh (ví dụ: {bad_msk_mode[:3]})")

        unique_vals = [int(v) for v in range(256) if hist[v] > 0]
        unknown_vals = [v for v in unique_vals if v not in ALLOWED_LABELS]
        present_classes = [c for c in range(19) if hist[c] > 0]
        absent_classes = [f"{c}:{CLASS_NAMES[c]}" for c in range(19) if hist[c] == 0]
        total_pixels = int(hist.sum())
        ignore_pct = float(100.0 * hist[IGNORE] / max(1, total_pixels))

        if unknown_vals:
            errors.append(f"{split}: chứa giá trị nhãn ngoài {{0..18, 255}}: {unknown_vals}")
        if split == "train" and absent_classes:
            errors.append(f"train: thiếu lớp huấn luyện: {absent_classes}")

        # (4) Tỉ lệ khớp tên với bảng thuộc tính JSON/CSV 100K & (5) Thống kê weather/timeofday/scene
        matched_rows = [attr_table[s] for s in paired_stems if s in attr_table]
        match_rate = float(100.0 * len(matched_rows) / max(1, len(paired_stems)))
        split100k_counts = dict(Counter(r["split100k"] for r in matched_rows))
        weather_counts = dict(Counter(r["weather"] for r in matched_rows))
        timeofday_counts = dict(Counter(r["timeofday"] for r in matched_rows))
        scene_counts = dict(Counter(r["scene"] for r in matched_rows))
        combo_counts = {
            f"{w} | {t}": cnt
            for (w, t), cnt in sorted(Counter((r["weather"], r["timeofday"]) for r in matched_rows).items())
        }

        report_data["splits"][split] = {
            "raw_images": len(raw_imgs),
            "raw_masks": len(raw_msks),
            "excluded_count": len(excl & set(raw_imgs)),
            "valid_images": len(imgs),
            "valid_masks": len(msks),
            "paired_1to1": len(paired_stems),
            "image_sizes_wh": {f"{k[0]}x{k[1]}": v for k, v in img_sizes.items()},
            "mask_sizes_wh": {f"{k[0]}x{k[1]}": v for k, v in msk_sizes.items()},
            "unique_label_values": unique_vals,
            "subset_of_0_18_255": len(unknown_vals) == 0,
            "unknown_label_values": unknown_vals,
            "n_classes_present": len(present_classes),
            "absent_classes": absent_classes,
            "ignore_255_pct": round(ignore_pct, 4),
            "attr_matched": len(matched_rows),
            "attr_total": len(paired_stems),
            "attr_match_rate_pct": round(match_rate, 2),
            "attr_split100k_breakdown": split100k_counts,
            "weather_counts": weather_counts,
            "timeofday_counts": timeofday_counts,
            "scene_counts": scene_counts,
            "weather_x_timeofday_counts": combo_counts,
        }

    report_data["errors"] = errors
    report_data["passed"] = len(errors) == 0
    return report_data


def print_summary(rep: dict) -> None:
    print(f"== BDD100K (W2-02 — 5 kiểm tra mục 4.2): {rep['root']}")
    for split, info in rep["splits"].items():
        print(f"\n[{split}]")
        print(
            f"  (1) Số ảnh: thô={info['raw_images']}/{info['raw_masks']}, "
            f"loại D.5={info['excluded_count']}, hợp lệ 1-1={info['paired_1to1']}"
        )
        print(f"  (2) Kích thước WxH: ảnh={info['image_sizes_wh']}, nhãn={info['mask_sizes_wh']}")
        print(
            f"  (3) np.unique nhãn: {info['unique_label_values']} | "
            f"⊆ {{0..18,255}}: {info['subset_of_0_18_255']} | "
            f"lớp vắng mặt: {info['absent_classes']} | pixel 255={info['ignore_255_pct']:.2f}%"
        )
        print(
            f"  (4) Khớp thuộc tính 100K: {info['attr_matched']}/{info['attr_total']} "
            f"= {info['attr_match_rate_pct']:.2f}% | nguồn split100k={info['attr_split100k_breakdown']}"
        )
        print(f"  (5) weather  : {info['weather_counts']}")
        print(f"      timeofday: {info['timeofday_counts']}")
        print(f"      scene    : {info['scene_counts']}")

    if rep["passed"]:
        print("\nKẾT LUẬN W2-02: ĐẠT")
    else:
        print("\nKẾT LUẬN W2-02: KHÔNG ĐẠT")
        for err in rep["errors"]:
            print("  -", err)


def main() -> int:
    ap = argparse.ArgumentParser(description="Kiểm tra dữ liệu BDD100K theo mục 4.2")
    ap.add_argument("--root", default=r"D:\datasets\bdd100k")
    ap.add_argument("--attrs", default=r"D:\datasets\bdd100k\attributes.csv")
    ap.add_argument("--fixes", default=r"data\rotation_fixes.csv")
    ap.add_argument("--expect-train", type=int, default=6999)
    ap.add_argument("--expect-val", type=int, default=998)
    ap.add_argument("--json-out", default=r"results\eda\bdd_scan.json")
    ap.add_argument("--log-every", type=int, default=1000)
    args = ap.parse_args()

    fixes_path = Path(args.fixes) if args.fixes else None
    attrs_path = Path(args.attrs) if args.attrs else None
    rep = check_bdd100k(
        root=Path(args.root),
        attrs_path=attrs_path,
        fixes_csv=fixes_path,
        expect_counts={"train": args.expect_train, "val": args.expect_val},
        log_every=args.log_every,
    )
    print_summary(rep)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Đã lưu báo cáo JSON: {out_path}")
    return 0 if rep["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
