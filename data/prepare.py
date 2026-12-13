"""Tiền xử lý một lần dữ liệu Cityscapes và BDD100K theo mục 4.4 và D4 (tác vụ W2-03)."""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from data.label_mapping import CLASS_NAMES, IGNORE, build_lut, validate_label

ALLOWED_LABELS = set(range(19)) | {IGNORE}
ROT_K = {"ccw": 1, "cw": 3}


def load_rotation_fixes(fixes_csv: Path | None) -> dict[tuple[str, str], str]:
    """Đọc bảng xử lý ảnh dọc từ rotation_fixes.csv: (split, image_id) -> action."""
    fixes: dict[tuple[str, str], str] = {}
    if fixes_csv is None or not fixes_csv.is_file():
        return fixes
    with open(fixes_csv, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            image_id = (row.get("image_id") or "").strip()
            split = (row.get("split") or "").strip()
            action = (row.get("action") or "").strip().lower()
            if image_id and split and action:
                fixes[(split, image_id)] = action
    return fixes


def _verify_split_dir(split_dir: Path, expect_wh: tuple[int, int], require_all_classes: bool) -> dict:
    """Kiểm chứng thư mục đã xử lý: ghép 1-1, đúng kích thước, nhãn ⊆ {0..18, 255}."""
    img_dir = split_dir / "img"
    lbl_dir = split_dir / "lbl"
    imgs = {p.stem: p for p in sorted(img_dir.glob("*.jpg"))}
    lbls = {p.stem: p for p in sorted(lbl_dir.glob("*.png"))}
    if set(imgs) != set(lbls):
        raise RuntimeError(f"{split_dir}: lệch cặp img/lbl ({len(imgs)} vs {len(lbls)})")

    hist = np.zeros(256, dtype=np.int64)
    for stem in sorted(imgs):
        im = cv2.imread(str(imgs[stem]), cv2.IMREAD_COLOR)
        lb = cv2.imread(str(lbls[stem]), cv2.IMREAD_UNCHANGED)
        if im is None or lb is None or lb.ndim != 2:
            raise RuntimeError(f"{split_dir}/{stem}: lỗi đọc ảnh hoặc nhãn không phải 1 kênh")
        if (im.shape[1], im.shape[0]) != expect_wh or (lb.shape[1], lb.shape[0]) != expect_wh:
            raise RuntimeError(
                f"{split_dir}/{stem}: sai kích thước img={(im.shape[1], im.shape[0])}, "
                f"lbl={(lb.shape[1], lb.shape[0])}, kỳ vọng={expect_wh}"
            )
        hist += np.bincount(lb.ravel(), minlength=256)

    unique_vals = [int(v) for v in range(256) if hist[v] > 0]
    unknown = [v for v in unique_vals if v not in ALLOWED_LABELS]
    if unknown:
        raise AssertionError(f"{split_dir}: nhãn sau resize chứa giá trị lạ {unknown}")
    absent = [f"{c}:{CLASS_NAMES[c]}" for c in range(19) if hist[c] == 0]
    if require_all_classes and absent:
        raise AssertionError(f"{split_dir}: thiếu lớp sau resize: {absent}")

    ignore_pct = float(100.0 * hist[IGNORE] / max(1, int(hist.sum())))
    return {
        "count": len(imgs),
        "size_wh": list(expect_wh),
        "unique_labels": unique_vals,
        "absent_classes": absent,
        "ignore_255_pct": round(ignore_pct, 4),
    }


def prepare_cityscapes(cs_root: Path, out_root: Path, jpeg_quality: int = 95, log_every: int = 500) -> dict:
    """Chuyển Cityscapes train/val sang 1024x512 (W x H), ánh xạ LUT 4.3."""
    lut = build_lut()
    target_wh = (1024, 512)  # D4: 2048x1024 -> 1024x512
    summary = {}

    for split in ("train", "val"):
        img_src = cs_root / "leftImg8bit" / split
        lbl_src = cs_root / "gtFine" / split
        if not img_src.is_dir() or not lbl_src.is_dir():
            raise FileNotFoundError(f"Không thấy thư mục Cityscapes {split}: {img_src} hoặc {lbl_src}")

        imgs = {p.name[: -len("_leftImg8bit.png")]: p for p in sorted(img_src.rglob("*_leftImg8bit.png"))}
        lbls = {p.name[: -len("_gtFine_labelIds.png")]: p for p in sorted(lbl_src.rglob("*_gtFine_labelIds.png"))}
        if set(imgs) != set(lbls):
            raise RuntimeError(f"Cityscapes {split}: lệch cặp ảnh-nhãn ({len(imgs)} vs {len(lbls)})")

        out_split = out_root / "cityscapes_1024x512" / split
        (out_split / "img").mkdir(parents=True, exist_ok=True)
        (out_split / "lbl").mkdir(parents=True, exist_ok=True)

        stems = sorted(imgs)
        for idx, stem in enumerate(stems, start=1):
            im = cv2.imread(str(imgs[stem]), cv2.IMREAD_COLOR)
            raw_lb = cv2.imread(str(lbls[stem]), cv2.IMREAD_UNCHANGED)
            if im is None or raw_lb is None or raw_lb.ndim != 2:
                raise RuntimeError(f"Cityscapes {split}/{stem}: lỗi đọc file")

            mapped_lb = lut[raw_lb]
            im_rs = cv2.resize(im, target_wh, interpolation=cv2.INTER_AREA)
            lb_rs = cv2.resize(mapped_lb, target_wh, interpolation=cv2.INTER_NEAREST)
            validate_label(lb_rs)

            cv2.imwrite(str(out_split / "img" / f"{stem}.jpg"), im_rs, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            cv2.imwrite(str(out_split / "lbl" / f"{stem}.png"), lb_rs)

            if log_every > 0 and idx % log_every == 0:
                print(f"  [Cityscapes/{split}] đã xử lý {idx}/{len(stems)}")

        summary[split] = _verify_split_dir(out_split, target_wh, require_all_classes=(split == "train"))
        print(f"-> Xong Cityscapes/{split}: {summary[split]}")
    return summary


def prepare_bdd100k(
    bdd_root: Path,
    out_root: Path,
    fixes_csv: Path | None = None,
    jpeg_quality: int = 95,
    log_every: int = 1000,
) -> dict:
    """Chuyển BDD100K train/val sang 1024x576 (W x H), áp dụng rotation_fixes.csv."""
    fixes = load_rotation_fixes(fixes_csv)
    target_wh = (1024, 576)  # D4: 1280x720 -> 1024x576 (giữ tỉ lệ 16:9)
    summary = {}

    for split in ("train", "val"):
        img_src = bdd_root / "images" / "10k" / split
        lbl_src = bdd_root / "labels" / "sem_seg" / "masks" / split
        if not img_src.is_dir() or not lbl_src.is_dir():
            raise FileNotFoundError(f"Không thấy thư mục BDD100K {split}: {img_src} hoặc {lbl_src}")

        imgs = {p.stem: p for p in sorted(img_src.glob("*.jpg"))}
        lbls = {p.stem: p for p in sorted(lbl_src.glob("*.png"))}
        if set(imgs) != set(lbls):
            raise RuntimeError(f"BDD100K {split}: lệch cặp ảnh-nhãn ({len(imgs)} vs {len(lbls)})")

        out_split = out_root / "bdd100k_1024x576" / split
        (out_split / "img").mkdir(parents=True, exist_ok=True)
        (out_split / "lbl").mkdir(parents=True, exist_ok=True)

        excluded = 0
        kept_stems = []
        for stem in sorted(imgs):
            if fixes.get((split, stem)) == "exclude":
                excluded += 1
                continue
            kept_stems.append(stem)

        for idx, stem in enumerate(kept_stems, start=1):
            im = cv2.imread(str(imgs[stem]), cv2.IMREAD_COLOR)
            lb = cv2.imread(str(lbls[stem]), cv2.IMREAD_UNCHANGED)
            if im is None or lb is None or lb.ndim != 2:
                raise RuntimeError(f"BDD100K {split}/{stem}: lỗi đọc file")

            # Nếu ảnh nguồn còn nằm dọc (720x1280), xoay theo bảng rotation_fixes.csv
            action = fixes.get((split, stem))
            if im.shape[0] > im.shape[1] and action in ROT_K:
                im = np.ascontiguousarray(np.rot90(im, ROT_K[action]))

            if (im.shape[1], im.shape[0]) != (1280, 720) or (lb.shape[1], lb.shape[0]) != (1280, 720):
                raise RuntimeError(
                    f"BDD100K {split}/{stem}: kích thước đầu vào bất thường "
                    f"img={(im.shape[1], im.shape[0])}, lbl={(lb.shape[1], lb.shape[0])}"
                )

            im_rs = cv2.resize(im, target_wh, interpolation=cv2.INTER_AREA)
            lb_rs = cv2.resize(lb, target_wh, interpolation=cv2.INTER_NEAREST)
            validate_label(lb_rs)

            cv2.imwrite(str(out_split / "img" / f"{stem}.jpg"), im_rs, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            cv2.imwrite(str(out_split / "lbl" / f"{stem}.png"), lb_rs)

            if log_every > 0 and idx % log_every == 0:
                print(f"  [BDD100K/{split}] đã xử lý {idx}/{len(kept_stems)}")

        info = _verify_split_dir(out_split, target_wh, require_all_classes=(split == "train"))
        info["excluded_count"] = excluded
        summary[split] = info
        print(f"-> Xong BDD100K/{split}: {info}")
    return summary


def zip_processed(out_root: Path, zip_path: Path) -> float:
    """Nén thư mục data_proc thành file .zip để tải lên Google Drive."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in out_root.rglob("*") if p.is_file())
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p in files:
            zf.write(p, arcname=p.relative_to(out_root.parent))
    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"-> Đã nén {len(files)} file vào {zip_path} ({size_mb:.2f} MB)")
    return round(size_mb, 2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Tiền xử lý Cityscapes 1024x512 và BDD100K 1024x576 (W2-03)")
    ap.add_argument("--cs-root", default=r"D:\datasets\cityscapes")
    ap.add_argument("--bdd-root", default=r"D:\datasets\bdd100k")
    ap.add_argument("--fixes", default=r"data\rotation_fixes.csv")
    ap.add_argument("--out-dir", default=r"D:\datasets\data_proc")
    ap.add_argument("--zip-out", default=r"D:\datasets\data_proc.zip")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--skip-zip", action="store_true")
    ap.add_argument("--summary-out", default=r"results\eda\prepare_summary.json")
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    (out_root / "meta").mkdir(parents=True, exist_ok=True)
    (out_root / "splits").mkdir(parents=True, exist_ok=True)

    cs_sum = prepare_cityscapes(Path(args.cs_root), out_root, jpeg_quality=args.jpeg_quality)
    bdd_sum = prepare_bdd100k(
        Path(args.bdd_root),
        out_root,
        fixes_csv=Path(args.fixes) if args.fixes else None,
        jpeg_quality=args.jpeg_quality,
    )

    zip_mb = None
    if not args.skip_zip and args.zip_out:
        zip_mb = zip_processed(out_root, Path(args.zip_out))

    report = {
        "out_dir": str(out_root),
        "zip_path": str(args.zip_out) if zip_mb is not None else None,
        "zip_size_mb": zip_mb,
        "cityscapes_1024x512": cs_sum,
        "bdd100k_1024x576": bdd_sum,
    }
    if args.summary_out:
        sp = Path(args.summary_out)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Đã lưu tóm tắt: {sp}")

    print("\nKẾT LUẬN W2-03: ĐẠT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
