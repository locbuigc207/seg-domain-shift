"""Fourier Domain Adaptation (Yang & Soatto, CVPR 2020) cho UDA-P1 (D5)."""
import math

import numpy as np
import torch


def _low_freq_mutate_amp(amp_src: torch.Tensor, amp_trg: torch.Tensor, beta: float) -> torch.Tensor:
    _, _, h, w = amp_src.shape
    b = int(math.floor(min(h, w) * float(beta)))
    if b <= 0:
        return amp_src
    ch, cw = h // 2, w // 2
    out = amp_src.clone()
    out[:, :, ch - b : ch + b, cw - b : cw + b] = amp_trg[:, :, ch - b : ch + b, cw - b : cw + b]
    return out


def apply_fda_torch(
    src_01: torch.Tensor,
    trg_01: torch.Tensor,
    beta: float = 0.05,
    prob: float = 1.0,
) -> torch.Tensor:
    """Hoán đổi biên độ tần số thấp từ trg_01 sang src_01 (dải [0, 1], shape (B,C,H,W) hoặc (C,H,W))."""
    if beta <= 0.0 or prob <= 0.0:
        return src_01
    squeeze = src_01.ndim == 3
    src = src_01.unsqueeze(0) if squeeze else src_01
    trg = trg_01.unsqueeze(0) if trg_01.ndim == 3 else trg_01
    if src.shape[-2:] != trg.shape[-2:]:
        raise ValueError(f"Kích thước ảnh nguồn {src.shape[-2:]} khác đích {trg.shape[-2:]}")

    b_src, b_trg = src.shape[0], trg.shape[0]
    if b_src != b_trg:
        idx = torch.arange(b_src, device=trg.device) % b_trg
        trg = trg[idx]
    trg = trg.to(device=src.device, dtype=torch.float32)
    src_f = src.float()

    fft_src = torch.fft.fft2(src_f, dim=(-2, -1))
    fft_trg = torch.fft.fft2(trg, dim=(-2, -1))
    amp_src = torch.fft.fftshift(torch.abs(fft_src), dim=(-2, -1))
    pha_src = torch.angle(fft_src)
    amp_trg = torch.fft.fftshift(torch.abs(fft_trg), dim=(-2, -1))

    amp_mut = _low_freq_mutate_amp(amp_src, amp_trg, beta)
    amp_mut = torch.fft.ifftshift(amp_mut, dim=(-2, -1))
    fft_new = torch.polar(amp_mut, pha_src)
    stylized = torch.fft.ifft2(fft_new, dim=(-2, -1)).real.clamp(0.0, 1.0)

    if prob < 1.0:
        apply_mask = (torch.rand(b_src, 1, 1, 1, device=src.device) < float(prob))
        out = torch.where(apply_mask, stylized, src_f)
    else:
        out = stylized
    return out.squeeze(0) if squeeze else out


def apply_fda(src, trg, beta: float = 0.05, prob: float = 1.0):
    """Giao diện chung cho torch.Tensor [0,1] và np.ndarray (H,W,C) uint8 hoặc float [0,1]."""
    if isinstance(src, torch.Tensor):
        return apply_fda_torch(src, trg, beta=beta, prob=prob)

    is_uint8 = src.dtype == np.uint8
    s_np = src.astype(np.float32) / 255.0 if is_uint8 else np.asarray(src, dtype=np.float32)
    t_np = trg.astype(np.float32) / 255.0 if trg.dtype == np.uint8 else np.asarray(trg, dtype=np.float32)
    s_t = torch.from_numpy(np.transpose(s_np, (2, 0, 1)))
    t_t = torch.from_numpy(np.transpose(t_np, (2, 0, 1)))
    out_t = apply_fda_torch(s_t, t_t, beta=beta, prob=prob)
    out_np = np.transpose(out_t.cpu().numpy(), (1, 2, 0))
    if is_uint8:
        return np.ascontiguousarray(np.clip(out_np * 255.0, 0.0, 255.0).round().astype(np.uint8))
    return np.ascontiguousarray(out_np)
