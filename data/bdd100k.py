"""PyTorch Dataset cho BDD100K đã tiền xử lý 1024x576 (W2-05)."""
import random
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset

from data.dataset_utils import apply_light_aug_d5, read_split_stems, to_normalized_tensors

BDD_SPLIT_SUBDIR = {
    "bdd_train_core": "train",
    "bdd_val_tune": "train",
    "bdd_train_unlab": "train",
    "bdd_val": "val",
    "train": "train",
    "val": "val",
}


class BDD100KDataset(Dataset):
    """Dataset phân đoạn ngữ nghĩa BDD100K (kích thước chuẩn 576x1024 HxW, chuẩn hóa ImageNet)."""

    def __init__(
        self,
        proc_dir: str | Path = r"D:\datasets\data_proc",
        split: str = "bdd_val",
        splits_dir: str | Path | None = Path(__file__).resolve().parent / "splits",
        augment: bool = False,
        target_hw: tuple[int, int] = (576, 1024),
        seed: int = 42,
        crop_hw: tuple[int, int] = (512, 512),
        aug_preset: str = "light",
    ) -> None:
        if split not in BDD_SPLIT_SUBDIR:
            raise ValueError(f"Split BDD100K không hợp lệ: {split}. Hỗ trợ: {list(BDD_SPLIT_SUBDIR)}")
        self.proc_dir = Path(proc_dir)
        self.split = split
        self.augment = augment
        self.target_hw = target_hw
        self.crop_hw = tuple(crop_hw)
        self.seed = seed
        # "none" chỉ cắt ngẫu nhiên, dùng cho phép thử overfit (5.8)
        self.aug_kw = {"light": {}, "none": {"scale_range": (1.0, 1.0), "jitter": 0.0, "flip_p": 0.0}}[aug_preset]
        self.rng = random.Random(seed)

        sub = BDD_SPLIT_SUBDIR[split]
        base = self.proc_dir / "bdd100k_1024x576" / sub
        self.img_dir = base / "img"
        self.lbl_dir = base / "lbl"
        if not self.img_dir.is_dir() or not self.lbl_dir.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục BDD100K đã xử lý: {base}")

        if split in ("train", "val"):
            self.stems = sorted(p.stem for p in self.img_dir.glob("*.jpg"))
        else:
            sp_dir = Path(splits_dir) if splits_dir is not None else (self.proc_dir / "splits")
            self.stems = read_split_stems(sp_dir / f"{split}.txt")

        if not self.stems:
            raise RuntimeError(f"Danh sách mẫu rỗng cho {split}")

    def __len__(self) -> int:
        return len(self.stems)

    def get_with_id(self, index: int, rng: random.Random | None = None) -> tuple[torch.Tensor, torch.Tensor, str]:
        stem = self.stems[index]
        img_path = self.img_dir / f"{stem}.jpg"
        lbl_path = self.lbl_dir / f"{stem}.png"

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(lbl_path), cv2.IMREAD_UNCHANGED)
        if bgr is None or mask is None or mask.ndim != 2:
            raise RuntimeError(f"Lỗi đọc cặp ảnh/nhãn BDD100K: {stem}")

        # Chuyển BGR -> RGB trước khi tăng cường và chuẩn hóa ImageNet
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if self.augment:
            rgb, mask = apply_light_aug_d5(rgb, mask, target_hw=self.crop_hw, rng=rng or self.rng, **self.aug_kw)
        elif rgb.shape[:2] != self.target_hw:
            th, tw = self.target_hw
            rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST)

        img_t, mask_t = to_normalized_tensors(rgb, mask, pad_to=self.crop_hw if self.augment else None)
        return img_t, mask_t, stem

    def __getitem__(self, index) -> tuple[torch.Tensor, torch.Tensor]:
        rng = None
        if isinstance(index, tuple):  # từ ResumableSampler
            index, draw = index
            rng = random.Random(f"{self.seed}-{draw}")
        img_t, mask_t, _ = self.get_with_id(index, rng)
        return img_t, mask_t
