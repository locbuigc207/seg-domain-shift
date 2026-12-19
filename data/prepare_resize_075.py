"""Tao du lieu 0.75x truc tiep tu anh goc (tranh double-downsample) cho R18b (D24).

- Cityscapes train/val: 2048x1024 -> 768x384 (W x H, dung 0.75x so voi 1024x512).
- BDD100K val: 1280x720 -> 768x432 (W x H, dung 0.75x so voi 1024x576, ap dung rotation_fixes.csv).
"""
import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np

from data.label_mapping import IGNORE, validate_label
from data.prepare import load_rotation_fixes

_CS_LUT = np.full(256, IGNORE, dtype=np.uint8)
for _lid, _tid in {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9,
    23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18,
}.items():
    _CS_LUT[_lid] = _tid


def _rotate_by_tag(arr: np.ndarray, tag: str) -> np.ndarray:
    t = tag.strip().lower()
    if t in ("cw90", "rot90_cw", "90_cw", "cw", "90"):
        return cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
    if t in ("ccw90", "rot90_ccw", "90_ccw", "ccw", "270"):
        return cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if t in ("180", "rot180"):
        return cv2.rotate(arr, cv2.ROTATE_180)
    raise ValueError(f"Nhan xoay khong hop le trong rotation_fixes.csv: {tag!r}")


def build_cityscapes_768x384(cs_root: Path, out_root: Path, jpeg_quality: int = 95, log_every: int = 500) -> dict:
    target_wh = (768, 384)
    ref_base = out_root / "cityscapes_1024x512"
    summary = {}
    for split in ("train", "val"):
        img_src = cs_root / "leftImg8bit" / split
        lbl_src = cs_root / "gtFine" / split
        imgs = sorted(img_src.rglob("*_leftImg8bit.png"))
        if not imgs:
            raise FileNotFoundError(f"Khong thay anh goc Cityscapes {split}: {img_src}")

        out_split = out_root / "cityscapes_768x384" / split
        (out_split / "img").mkdir(parents=True, exist_ok=True)
        (out_split / "lbl").mkdir(parents=True, exist_ok=True)

        ref_lbl_dir = ref_base / split / "lbl"
        ref_stems = {p.stem for p in ref_lbl_dir.glob("*.png")} if ref_lbl_dir.is_dir() else set()
        out_stems = set()
        checked_lut = False

        for idx, ip in enumerate(imgs, start=1):
            stem = ip.name.removesuffix("_leftImg8bit.png")
            lp = lbl_src / ip.parent.name / f"{stem}_gtFine_labelIds.png"
            if not lp.is_file():
                raise FileNotFoundError(f"Thieu nhan goc cho {stem}: {lp}")

            im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
            lb = cv2.imread(str(lp), cv2.IMREAD_UNCHANGED)
            if im is None or lb is None:
                raise RuntimeError(f"Loi doc anh/nhan goc {split}/{stem}")
            if im.shape[:2] != (1024, 2048) or lb.shape[:2] != (1024, 2048):
                raise RuntimeError(f"Kich thuoc goc bat thuong {stem}: img={im.shape}, lbl={lb.shape}")

            lb_tid = _CS_LUT[lb]
            if not checked_lut and ref_lbl_dir.is_dir():
                ref_p = ref_lbl_dir / f"{stem}.png"
                if ref_p.is_file():
                    ref_lb = cv2.imread(str(ref_p), cv2.IMREAD_UNCHANGED)
                    chk_lb = cv2.resize(lb_tid, (1024, 512), interpolation=cv2.INTER_NEAREST)
                    if not np.array_equal(chk_lb, ref_lb):
                        raise RuntimeError(f"LUT khac biet voi {ref_p}! Kiem tra data/label_mapping.py.")
                    checked_lut = True

            im_rs = cv2.resize(im, target_wh, interpolation=cv2.INTER_AREA)
            lb_rs = cv2.resize(lb_tid, target_wh, interpolation=cv2.INTER_NEAREST)
            validate_label(lb_rs)

            cv2.imwrite(str(out_split / "img" / f"{stem}.jpg"), im_rs, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
            cv2.imwrite(str(out_split / "lbl" / f"{stem}.png"), lb_rs)
            out_stems.add(stem)

            if idx % log_every == 0 or idx == len(imgs):
                print(f"  [CS 768x384/{split}] {idx}/{len(imgs)}")

        if ref_stems and out_stems != ref_stems:
            raise RuntimeError(
                f"Lech stem Cityscapes {split}: thieu={sorted(ref_stems - out_stems)[:5]}, "
                f"thua={sorted(out_stems - ref_stems)[:5]}"
            )
        summary[split] = {"n": len(out_stems), "wh": list(target_wh), "lut_verified": checked_lut}
        print(f"-> Xong cityscapes_768x384/{split}: {summary[split]}")
    return summary


def build_bdd_val_768x432(
    bdd_root: Path,
    out_root: Path,
    fixes_csv: Path,
    jpeg_quality: int = 95,
    log_every: int = 250,
) -> dict:
    target_wh = (768, 432)
    fixes = load_rotation_fixes(fixes_csv)
    split = "val"
    img_src = bdd_root / "images" / "10k" / split
    ref_img_dir = out_root / "bdd100k_1024x576" / split / "img"
    if not ref_img_dir.is_dir():
        raise FileNotFoundError(f"Khong thay {ref_img_dir} de doi chieu stem hop le")
    ref_stems = sorted(p.stem for p in ref_img_dir.glob("*.jpg"))

    out_split = out_root / "bdd100k_768x432" / split
    (out_split / "img").mkdir(parents=True, exist_ok=True)
    rotated = 0

    for idx, stem in enumerate(ref_stems, start=1):
        ip = next((img_src / f"{stem}{ext}" for ext in (".jpg", ".png", ".jpeg") if (img_src / f"{stem}{ext}").is_file()), None)
        if ip is None:
            raise FileNotFoundError(f"Thieu anh BDD100K goc val/{stem}")
        im = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if im is None:
            raise RuntimeError(f"Loi doc anh BDD100K goc val/{stem}")

        if im.shape[:2] != (720, 1280):
            tag = fixes.get((split, stem))
            if not tag:
                raise RuntimeError(f"BDD val/{stem} kich thuoc {im.shape[:2]} nhung thieu trong {fixes_csv}")
            im = _rotate_by_tag(im, tag)
            rotated += 1
            ref_im = cv2.imread(str(ref_img_dir / f"{stem}.jpg"), cv2.IMREAD_COLOR)
            chk_im = cv2.resize(im, (1024, 576), interpolation=cv2.INTER_AREA)
            mad = float(np.abs(chk_im.astype(np.float32) - ref_im.astype(np.float32)).mean())
            if mad > 5.0:
                raise RuntimeError(f"BDD val/{stem}: huong xoay {tag!r} khong khop anh chuan (MAD={mad:.2f})")

        if im.shape[:2] != (720, 1280):
            raise RuntimeError(f"BDD val/{stem} sau xoay van lech kich thuoc: {im.shape[:2]}")

        im_rs = cv2.resize(im, target_wh, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_split / "img" / f"{stem}.jpg"), im_rs, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if idx % log_every == 0 or idx == len(ref_stems):
            print(f"  [BDD 768x432/{split}] {idx}/{len(ref_stems)}")

    info = {"n": len(ref_stems), "wh": list(target_wh), "rotated": rotated}
    print(f"-> Xong bdd100k_768x432/{split}: {info}")
    return {split: info}


def zip_folders(out_root: Path, folders: list[str], zip_path: Path) -> float:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for folder in folders:
            base = out_root / folder
            for p in sorted(base.rglob("*")):
                if p.is_file():
                    zf.write(p, arcname=p.relative_to(out_root))
    return zip_path.stat().st_size / (1024 * 1024)


def main() -> int:
    ap = argparse.ArgumentParser(description="Tao bo du lieu 0.75x truc tiep tu anh goc (R18b)")
    ap.add_argument("--cs-root", default=r"D:\datasets\cityscapes")
    ap.add_argument("--bdd-root", default=r"D:\datasets\bdd100k")
    ap.add_argument("--out-root", default=r"D:\datasets\data_proc")
    ap.add_argument("--fixes-csv", default="data/rotation_fixes.csv")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--zip-out", default="")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    cs_sum = build_cityscapes_768x384(Path(args.cs_root), out_root, jpeg_quality=args.jpeg_quality)
    bdd_sum = build_bdd_val_768x432(Path(args.bdd_root), out_root, Path(args.fixes_csv), jpeg_quality=args.jpeg_quality)
    meta_path = out_root / "meta" / "prepare_075_summary.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps({"cityscapes_768x384": cs_sum, "bdd100k_768x432": bdd_sum}, indent=2), encoding="utf-8")

    if args.zip_out:
        zp = Path(args.zip_out)
        mb = zip_folders(out_root, ["cityscapes_768x384", "bdd100k_768x432"], zp)
        print(f"-> Da nen {zp}: {mb:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())