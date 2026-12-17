"""Tăng cường mạnh D5 trên GPU, EMA Teacher và bộ lọc nhãn giả CBST cho E4 (D5, D14, D23)."""
import copy

import torch
import torch.nn.functional as F


def _gaussian_kernel_2d(ksize: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(ksize, device=device, dtype=torch.float32) - (ksize - 1) / 2.0
    g1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    g1d = g1d / g1d.sum()
    return torch.outer(g1d, g1d)


def _rain_kernel_2d(ksize: int, slant: int, device: torch.device) -> torch.Tensor:
    ker = torch.zeros((ksize, ksize), device=device, dtype=torch.float32)
    mid = ksize // 2
    for r in range(ksize):
        c = int(round(mid + (r - mid) * slant / max(1, mid)))
        if 0 <= c < ksize:
            ker[r, c] = 1.0
    return ker / ker.sum().clamp(min=1.0)


def apply_strong_aug_torch(x_01: torch.Tensor, cfg: dict | None = None) -> torch.Tensor:
    """Áp dụng D5 mức mạnh lên batch float32 (B,3,H,W) trong dải [0, 1]."""
    c = cfg or {}
    jitter = float(c.get("jitter", 0.5))
    g_lo, g_hi = c.get("gamma_range", [0.6, 1.6])
    p_blur = float(c.get("p_blur", 0.2))
    p_noise = float(c.get("p_noise", 0.2))
    p_fog = float(c.get("p_fog", 0.2))
    p_rain = float(c.get("p_rain", 0.2))
    p_dark = float(c.get("p_dark", 0.2))

    device = x_01.device
    out = x_01.float().clone()
    luma_w = torch.tensor([0.299, 0.587, 0.114], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    bsz, _, h, w = out.shape

    for i in range(bsz):
        img = out[i : i + 1]
        if jitter > 0.0:
            b_fac = float(torch.empty(1, device=device).uniform_(1.0 - jitter, 1.0 + jitter))
            c_fac = float(torch.empty(1, device=device).uniform_(1.0 - jitter, 1.0 + jitter))
            s_fac = float(torch.empty(1, device=device).uniform_(1.0 - jitter, 1.0 + jitter))
            img = (img * b_fac).clamp(0.0, 1.0)
            gray = (img * luma_w).sum(dim=1, keepdim=True)
            mean = gray.mean(dim=(2, 3), keepdim=True)
            img = ((img - mean) * c_fac + mean).clamp(0.0, 1.0)
            gray = (img * luma_w).sum(dim=1, keepdim=True)
            img = ((img - gray) * s_fac + gray).clamp(0.0, 1.0)

        gamma = float(torch.empty(1, device=device).uniform_(float(g_lo), float(g_hi)))
        img = img.clamp(min=1e-6, max=1.0).pow(gamma)

        if float(torch.rand(1, device=device)) < p_blur:
            sigma = float(torch.empty(1, device=device).uniform_(0.6, 2.2))
            ker = _gaussian_kernel_2d(5, sigma, device).view(1, 1, 5, 5).repeat(3, 1, 1, 1)
            img = F.conv2d(F.pad(img, (2, 2, 2, 2), mode="reflect"), ker, groups=3)

        if float(torch.rand(1, device=device)) < p_noise:
            std = float(torch.empty(1, device=device).uniform_(0.02, 0.08))
            img = (img + torch.randn_like(img) * std).clamp(0.0, 1.0)

        if float(torch.rand(1, device=device)) < p_fog:
            alpha = float(torch.empty(1, device=device).uniform_(0.18, 0.50))
            veil = float(torch.empty(1, device=device).uniform_(0.75, 0.94))
            lo = torch.empty((1, 1, max(4, h // 16), max(4, w // 16)), device=device).uniform_(0.65, 1.0)
            field = F.interpolate(lo, size=(h, w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            w_map = alpha * field
            img = img * (1.0 - w_map) + veil * w_map

        if float(torch.rand(1, device=device)) < p_rain:
            density = float(torch.empty(1, device=device).uniform_(0.002, 0.008))
            darken = float(torch.empty(1, device=device).uniform_(0.78, 0.92))
            alpha = float(torch.empty(1, device=device).uniform_(0.35, 0.65))
            slant = int(torch.randint(-2, 3, (1,), device=device).item())
            seeds = (torch.rand((1, 1, h, w), device=device) < density).float()
            rker = _rain_kernel_2d(15, slant, device).view(1, 1, 15, 15) * 8.0
            streaks = F.conv2d(F.pad(seeds, (7, 7, 7, 7), mode="constant"), rker).clamp(0.0, 1.0)
            img = img * darken * (1.0 - alpha * streaks) + 0.92 * (alpha * streaks)

        if float(torch.rand(1, device=device)) < p_dark:
            d_gamma = float(torch.empty(1, device=device).uniform_(1.4, 2.6))
            d_gain = float(torch.empty(1, device=device).uniform_(0.35, 0.65))
            img = img.clamp(min=1e-6, max=1.0).pow(d_gamma) * d_gain

        out[i : i + 1] = img.clamp(0.0, 1.0)
    return out


def init_ema(student: torch.nn.Module) -> torch.nn.Module:
    teacher = copy.deepcopy(student).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


@torch.no_grad()
def update_ema(teacher: torch.nn.Module, student: torch.nn.Module, step: int, max_decay: float = 0.999) -> float:
    alpha = min(1.0 - 1.0 / (max(1, int(step)) + 1), float(max_decay))
    for p_t, p_s in zip(teacher.parameters(), student.parameters()):
        p_t.data.mul_(alpha).add_(p_s.data, alpha=1.0 - alpha)
    for b_t, b_s in zip(teacher.buffers(), student.buffers()):
        if b_t.is_floating_point():
            b_t.data.mul_(alpha).add_(b_s.data, alpha=1.0 - alpha)
        else:
            b_t.data.copy_(b_s.data)
    return alpha


class CBSTThresholdTracker:
    """Bộ theo dõi ngưỡng cân bằng theo lớp (CBST) với sàn/trần an toàn (D14)."""

    def __init__(
        self,
        num_classes: int = 19,
        keep_ratio: float = 0.5,
        min_conf: float = 0.60,
        max_thresh: float = 0.95,
        thresh_ema: float = 0.9,
        max_quantile_samples: int = 100000,
    ) -> None:
        self.num_classes = int(num_classes)
        self.keep_ratio = float(keep_ratio)
        self.min_conf = float(min_conf)
        self.max_thresh = float(max_thresh)
        self.thresh_ema = float(thresh_ema)
        self.max_quantile_samples = int(max_quantile_samples)
        self.thresholds = torch.full((self.num_classes,), self.min_conf, dtype=torch.float32)
        self.seen = torch.zeros((self.num_classes,), dtype=torch.bool)

    @torch.no_grad()
    def generate(self, logits_teacher: torch.Tensor, ignore_index: int = 255) -> tuple[torch.Tensor, float]:
        probs = F.softmax(logits_teacher.detach().float(), dim=1)
        conf, pred = probs.max(dim=1)
        q_level = max(0.0, min(1.0, 1.0 - self.keep_ratio))

        for c in range(self.num_classes):
            mask_c = pred == c
            n_c = int(mask_c.sum().item())
            if n_c == 0:
                continue
            vals = conf[mask_c]
            if n_c > self.max_quantile_samples:
                stride = max(1, n_c // self.max_quantile_samples)
                vals = vals[::stride][: self.max_quantile_samples]
            raw_t = float(torch.quantile(vals, q_level).item())
            clamped_t = min(max(raw_t, self.min_conf), self.max_thresh)
            if self.seen[c]:
                self.thresholds[c] = self.thresh_ema * self.thresholds[c] + (1.0 - self.thresh_ema) * clamped_t
            else:
                self.thresholds[c] = clamped_t
                self.seen[c] = True

        thresh_map = self.thresholds.to(device=conf.device)[pred]
        keep = conf >= thresh_map
        pseudo = torch.where(keep, pred, torch.full_like(pred, int(ignore_index)))
        valid_ratio = float(keep.float().mean().item())
        return pseudo, valid_ratio

    def state_dict(self) -> dict:
        return {"thresholds": self.thresholds.cpu().clone(), "seen": self.seen.cpu().clone()}

    def load_state_dict(self, state: dict) -> None:
        self.thresholds = state["thresholds"].cpu().float().clone()
        self.seen = state["seen"].cpu().bool().clone()
