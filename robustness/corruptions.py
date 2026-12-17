"""Biến đổi nhiễu nhân tạo tất định theo ảnh cho đánh giá bền vững E2 (D23)."""
import hashlib
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "corruptions.yaml"


@lru_cache(maxsize=1)
def load_corruption_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))["corruptions"]


def list_corruptions() -> list[str]:
    return sorted(load_corruption_config().keys())


def _det_rng(name: str, corruption: str, severity: int) -> np.random.Generator:
    digest = hashlib.blake2b(f"{name}|{corruption}|{severity}".encode("utf-8"), digest_size=8).digest()
    seed = int.from_bytes(digest, "little") % (2**32)
    return np.random.default_rng(seed)


def _motion_kernel(k: int, angle_deg: float) -> np.ndarray:
    k = max(3, int(k))
    if k % 2 == 0:
        k += 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    mat = cv2.getRotationMatrix2D((k / 2.0 - 0.5, k / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, mat, (k, k))
    total = float(kernel.sum())
    return kernel / total if total > 1e-6 else kernel


def apply(img_rgb: np.ndarray, corruption: str, severity: int, name: str = "") -> np.ndarray:
    """Nhận RGB uint8 (H, W, 3), trả RGB uint8 (H, W, 3) đã áp nhiễu tất định."""
    if not corruption or corruption == "none" or int(severity) == 0:
        return np.ascontiguousarray(img_rgb, dtype=np.uint8)
    sev = int(severity)
    if sev < 1 or sev > 5:
        raise ValueError(f"severity phải thuộc 0..5, nhận được {sev}")
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3 or img_rgb.dtype != np.uint8:
        raise ValueError(f"Kỳ vọng ảnh RGB uint8 (H,W,3), nhận {img_rgb.shape} {img_rgb.dtype}")

    cfgs = load_corruption_config()
    if corruption not in cfgs:
        raise ValueError(f"Không có corruption '{corruption}'. Hỗ trợ: {sorted(cfgs.keys())}")
    params = cfgs[corruption]
    idx = sev - 1
    rng = _det_rng(str(name), corruption, sev)
    h, w = img_rgb.shape[:2]
    x = img_rgb.astype(np.float32) / 255.0

    if corruption == "gaussian_noise":
        std = float(params["std_01"][idx])
        out = x + rng.normal(0.0, std, size=x.shape).astype(np.float32)
    elif corruption == "defocus_blur":
        sigma = float(params["sigma"][idx])
        out = cv2.GaussianBlur(x, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT101)
    elif corruption == "motion_blur":
        k = int(params["kernel"][idx])
        max_ang = float(params.get("max_angle_deg", 15.0))
        angle = float(rng.uniform(-max_ang, max_ang))
        kernel = _motion_kernel(k, angle)
        out = cv2.filter2D(x, -1, kernel, borderType=cv2.BORDER_REFLECT101)
    elif corruption == "fog":
        alpha = float(params["alpha"][idx])
        veil = float(params["veil"][idx])
        lo = rng.uniform(0.65, 1.0, size=(max(4, h // 16), max(4, w // 16))).astype(np.float32)
        field = cv2.resize(lo, (w, h), interpolation=cv2.INTER_CUBIC)
        field = np.clip(field, 0.0, 1.0)[..., None]
        w_map = alpha * field
        out = x * (1.0 - w_map) + veil * w_map
    elif corruption == "rain":
        density = float(params["density"][idx])
        streak_len = int(params["streak_len"][idx])
        darken = float(params["darken"][idx])
        alpha = float(params["alpha"][idx])
        canvas = np.zeros((h, w), dtype=np.float32)
        n_drops = max(20, int(h * w * density))
        xs = rng.integers(0, w, size=n_drops)
        ys = rng.integers(0, h, size=n_drops)
        dx = int(rng.integers(-max(1, streak_len // 4), max(2, streak_len // 4 + 1)))
        for x0, y0 in zip(xs.tolist(), ys.tolist()):
            cv2.line(canvas, (x0, y0), (x0 + dx, y0 + streak_len), 1.0, thickness=1)
        canvas = cv2.GaussianBlur(canvas, (3, 3), sigmaX=0.8)
        canvas = np.clip(canvas, 0.0, 1.0)[..., None]
        out = x * darken * (1.0 - alpha * canvas) + 0.92 * (alpha * canvas)
    elif corruption == "low_light":
        gamma = float(params["gamma"][idx])
        gain = float(params["gain"][idx])
        out = np.power(np.clip(x, 0.0, 1.0), gamma) * gain
    else:
        raise ValueError(f"Chưa cài đặt corruption '{corruption}'")

    return np.ascontiguousarray(np.clip(out * 255.0, 0.0, 255.0).round().astype(np.uint8))
