"""Tiện ích dùng chung cho Dataset phân đoạn ngữ nghĩa (W2-05, D5, kiểm tra 4.8)."""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.label_mapping import CLASS_NAMES, IGNORE, validate_label

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Bảng màu chuẩn 19 lớp Cityscapes (RGB)
CITYSCAPES_PALETTE = np.array(
    [
        [128, 64, 128],   # 0: road
        [244, 35, 232],   # 1: sidewalk
        [70, 70, 70],     # 2: building
        [102, 102, 156],  # 3: wall
        [190, 153, 153],  # 4: fence
        [153, 153, 153],  # 5: pole
        [250, 170, 30],   # 6: traffic light
        [220, 220, 0],    # 7: traffic sign
        [107, 142, 35],   # 8: vegetation
        [152, 251, 152],  # 9: terrain
        [70, 130, 180],   # 10: sky
        [220, 20, 60],    # 11: person
        [255, 0, 0],      # 12: rider
        [0, 0, 142],      # 13: car
        [0, 0, 70],       # 14: truck
        [0, 60, 100],     # 15: bus
        [0, 80, 100],     # 16: train
        [0, 0, 230],      # 17: motorcycle
        [119, 11, 32],    # 18: bicycle
    ],
    dtype=np.uint8,
)


def read_split_stems(split_file: Path) -> list[str]:
    if not split_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy file danh sách chia tập: {split_file}")
    stems = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not stems:
        raise RuntimeError(f"File danh sách chia tập rỗng: {split_file}")
    return stems


def apply_light_aug_d5(
    rgb: np.ndarray,
    mask: np.ndarray,
    target_hw: tuple[int, int] = (512, 512),
    rng: random.Random | None = None,
    scale_range: tuple[float, float] = (0.5, 2.0),
    jitter: float = 0.2,
    flip_p: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """D5 mức nhẹ: scale 0.5-2.0 -> crop -> lật ngang -> jitter sáng/tương phản/bão hòa.

    Trả uint8 có kích thước <= target_hw. Phần thiếu được đệm SAU chuẩn hóa
    bởi to_normalized_tensors(pad_to=...), đúng D5 (ảnh đệm 0, nhãn đệm 255).
    """
    rng = rng or random.Random()
    th, tw = target_hw

    scale = rng.uniform(*scale_range)
    h, w = rgb.shape[:2]
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    if (nh, nw) != (h, w):
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (nw, nh), interpolation=interp)
        mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

    y0 = rng.randint(0, max(0, nh - th))
    x0 = rng.randint(0, max(0, nw - tw))
    rgb = rgb[y0 : y0 + th, x0 : x0 + tw]
    mask = mask[y0 : y0 + th, x0 : x0 + tw]

    if rng.random() < flip_p:
        rgb, mask = rgb[:, ::-1], mask[:, ::-1]

    if jitter > 0:
        luma = np.array([0.299, 0.587, 0.114], dtype=np.float32)
        img = rgb.astype(np.float32)
        img = np.clip(img * rng.uniform(1 - jitter, 1 + jitter), 0, 255)          # độ sáng
        mean = float((img @ luma).mean())
        img = np.clip((img - mean) * rng.uniform(1 - jitter, 1 + jitter) + mean, 0, 255)  # tương phản
        gray = (img @ luma)[..., None]
        img = np.clip((img - gray) * rng.uniform(1 - jitter, 1 + jitter) + gray, 0, 255)  # bão hòa
        rgb = img.astype(np.uint8)

    return np.ascontiguousarray(rgb), np.ascontiguousarray(mask)


def to_normalized_tensors(
    rgb: np.ndarray, mask: np.ndarray, pad_to: tuple[int, int] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """RGB uint8 -> float32 (3,H,W) chuẩn hóa ImageNet; mask -> int64 (H,W). pad_to: đệm ảnh 0, nhãn 255."""
    validate_label(mask)
    img_f = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    img_t = torch.from_numpy(np.transpose(img_f, (2, 0, 1))).contiguous()
    mask_t = torch.from_numpy(mask.astype(np.int64)).contiguous()
    if pad_to is not None:
        ph, pw = pad_to[0] - mask_t.shape[0], pad_to[1] - mask_t.shape[1]
        if ph > 0 or pw > 0:
            pad = (0, max(0, pw), 0, max(0, ph))
            img_t = torch.nn.functional.pad(img_t, pad, value=0.0)
            mask_t = torch.nn.functional.pad(mask_t, pad, value=int(IGNORE))
    return img_t, mask_t


class ResumableSampler(torch.utils.data.Sampler):
    """Sampler vô hạn, phát (index, số_thứ_tự_mẫu). Vị trí k chỉ phụ thuộc (seed, k) nên resume khớp tuyệt đối."""

    def __init__(self, n: int, seed: int = 42, start: int = 0) -> None:
        self.n, self.seed, self.start = n, seed, start

    def __iter__(self):
        k, epoch, perm = self.start, -1, None
        while True:
            if k // self.n != epoch:
                epoch = k // self.n
                g = torch.Generator().manual_seed(self.seed * 100003 + epoch)
                perm = torch.randperm(self.n, generator=g).tolist()
            yield perm[k % self.n], k
            k += 1


def denormalize_image(img_t: torch.Tensor) -> np.ndarray:
    """Giải chuẩn hóa tensor (3,H,W) về ảnh RGB uint8 (H,W,3) để trực quan hóa."""
    arr = img_t.detach().cpu().numpy().transpose(1, 2, 0)
    rgb = ((arr * IMAGENET_STD + IMAGENET_MEAN) * 255.0).clip(0.0, 255.0).astype(np.uint8)
    return rgb


def render_overlay(img_t: torch.Tensor, mask_t: torch.Tensor, title: str = "", alpha: float = 0.45) -> np.ndarray:
    """Tạo ảnh kiểm tra mắt thường: [RGB giải chuẩn hóa | Overlay nhãn 19 lớp] (trả về RGB uint8)."""
    rgb = denormalize_image(img_t)
    mask = mask_t.detach().cpu().numpy()

    color_mask = np.zeros_like(rgb)
    valid = (mask >= 0) & (mask < 19)
    color_mask[valid] = CITYSCAPES_PALETTE[mask[valid]]

    blended = rgb.copy()
    blended[valid] = (
        (1.0 - alpha) * rgb[valid].astype(np.float32) + alpha * color_mask[valid].astype(np.float32)
    ).astype(np.uint8)

    # Ghép ngang: bên trái là ảnh RGB sau BGR->RGB & giải chuẩn hóa, bên phải là overlay nhãn
    canvas = np.concatenate([rgb, blended], axis=1)

    # Thêm dải tiêu đề phía trên bằng OpenCV (chuyển tạm RGB -> BGR để vẽ chữ rồi trả về RGB)
    bar_h = 34
    bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    header = np.full((bar_h, bgr.shape[1], 3), 24, dtype=np.uint8)
    present_ids = [int(c) for c in np.unique(mask) if 0 <= c < 19]
    cls_preview = ",".join(CLASS_NAMES[c] for c in present_ids[:6])
    if len(present_ids) > 6:
        cls_preview += f"...(+{len(present_ids) - 6})"
    ign_pct = 100.0 * float((mask == IGNORE).mean())
    text = f"{title} | classes={len(present_ids)} [{cls_preview}] | ignore255={ign_pct:.1f}%"
    cv2.putText(header, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
    out_bgr = np.vstack([header, bgr])
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def verify_all_datasets_4_8(
    proc_dir: Path,
    splits_dir: Path,
    overlay_dir: Path,
    n_overlays: int = 12,
) -> dict:
    """Chạy kiểm tra mục 4.8 và xuất >= 10 ảnh overlay mỗi tập để kiểm tra bằng mắt."""
    from data.bdd100k import BDD100KDataset
    from data.cityscapes import CityscapesDataset

    checks = [
        ("cityscapes", "cs_train_core", False, (512, 1024), True),
        ("cityscapes", "cs_train_core", True, (512, 512), False),
        ("cityscapes", "cs_val_tune", False, (512, 1024), False),
        ("cityscapes", "cs_val", False, (512, 1024), True),
        ("bdd100k", "bdd_train_core", False, (576, 1024), True),
        ("bdd100k", "bdd_train_core", True, (512, 512), False),
        ("bdd100k", "bdd_val_tune", False, (576, 1024), False),
        ("bdd100k", "bdd_train_unlab", True, (512, 512), False),
        ("bdd100k", "bdd_val", False, (576, 1024), True),
    ]

    report: dict = {"checks": [], "overlays": {}, "passed": True}
    for domain, split_name, aug, expect_hw, save_ov in checks:
        ds = (
            CityscapesDataset(proc_dir=proc_dir, split=split_name, splits_dir=splits_dir, augment=aug, seed=42)
            if domain == "cityscapes"
            else BDD100KDataset(proc_dir=proc_dir, split=split_name, splits_dir=splits_dir, augment=aug, seed=42)
        )
        loader = DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
        imgs, masks = next(iter(loader))

        assert imgs.dtype == torch.float32, f"{split_name}: sai dtype ảnh {imgs.dtype}"
        assert masks.dtype == torch.int64, f"{split_name}: sai dtype nhãn {masks.dtype}"
        assert tuple(imgs.shape) == (2, 3, expect_hw[0], expect_hw[1]), f"{split_name}: sai shape ảnh {tuple(imgs.shape)}"
        assert tuple(masks.shape) == (2, expect_hw[0], expect_hw[1]), f"{split_name}: sai shape nhãn {tuple(masks.shape)}"
        assert torch.isfinite(imgs).all(), f"{split_name}: ảnh chứa NaN/Inf"

        img_min, img_max = float(imgs.min()), float(imgs.max())
        assert -3.5 <= img_min and img_max <= 3.5, f"{split_name}: dải chuẩn hóa bất thường [{img_min}, {img_max}]"

        uniq = sorted(int(v) for v in torch.unique(masks).tolist())
        assert set(uniq).issubset(set(range(19)) | {255}), f"{split_name}: nhãn ngoài {{0..18, 255}}: {uniq}"

        item_rep = {
            "domain": domain,
            "split": split_name,
            "augment": aug,
            "len": len(ds),
            "batch_img_shape": list(imgs.shape),
            "batch_mask_shape": list(masks.shape),
            "img_min_max": [round(img_min, 3), round(img_max, 3)],
            "batch_unique_labels": uniq,
        }
        report["checks"].append(item_rep)
        print(
            f"  [OK] {domain}/{split_name} (aug={aug}): len={len(ds)}, "
            f"img={tuple(imgs.shape)} [{img_min:.2f}, {img_max:.2f}], mask={tuple(masks.shape)}"
        )

        if save_ov:
            split_ov_dir = overlay_dir / domain / split_name
            split_ov_dir.mkdir(parents=True, exist_ok=True)
            step = max(1, len(ds) // n_overlays)
            indices = [i * step for i in range(min(n_overlays, len(ds)))]
            thumbs = []
            for idx in indices:
                img_t, mask_t, stem = ds.get_with_id(idx)
                vis_rgb = render_overlay(img_t, mask_t, title=f"{split_name} | {stem}")
                out_file = split_ov_dir / f"{stem}_overlay.png"
                cv2.imwrite(str(out_file), cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR))
                thumbs.append(cv2.resize(vis_rgb, (640, 190), interpolation=cv2.INTER_AREA))

            # Tạo thêm ảnh lưới tổng hợp (contact sheet) để xem nhanh toàn bộ mẫu của tập
            if thumbs:
                cols = 2
                rows = (len(thumbs) + cols - 1) // cols
                while len(thumbs) < rows * cols:
                    thumbs.append(np.zeros_like(thumbs[0]))
                grid_rows = [np.concatenate(thumbs[r * cols : (r + 1) * cols], axis=1) for r in range(rows)]
                grid_rgb = np.vstack(grid_rows)
                grid_path = overlay_dir / f"grid_{domain}_{split_name}.png"
                cv2.imwrite(str(grid_path), cv2.cvtColor(grid_rgb, cv2.COLOR_RGB2BGR))

            report["overlays"][f"{domain}/{split_name}"] = {
                "count": len(indices),
                "dir": str(split_ov_dir),
                "grid": str(overlay_dir / f"grid_{domain}_{split_name}.png"),
            }
            print(f"       -> Đã xuất {len(indices)} ảnh overlay vào {split_ov_dir}")

    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Kiểm tra 4.8 và vẽ ảnh overlay cho Cityscapes & BDD100K (W2-05)")
    ap.add_argument("--proc-dir", default=r"D:\datasets\data_proc")
    ap.add_argument("--splits-dir", default=r"data\splits")
    ap.add_argument("--overlay-dir", default=r"results\eda\overlays")
    ap.add_argument("--n-overlays", type=int, default=12)
    ap.add_argument("--report-out", default=r"results\eda\dataset_check_4_8.json")
    args = ap.parse_args()

    rep = verify_all_datasets_4_8(
        proc_dir=Path(args.proc_dir),
        splits_dir=Path(args.splits_dir),
        overlay_dir=Path(args.overlay_dir),
        n_overlays=args.n_overlays,
    )
    if args.report_out:
        rp = Path(args.report_out)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Đã lưu báo cáo 4.8: {rp}")

    print("\nKẾT LUẬN W2-05 (tự động): ĐẠT — Hãy mở thư mục results\\eda\\overlays kiểm tra bằng mắt!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
