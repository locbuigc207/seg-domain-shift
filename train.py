"""Huấn luyện theo hợp đồng 5.3: resume đủ trạng thái, AMP, clip, warm-up + poly, CE trên logit đã upsample.

Chạy: python train.py --config configs/exp/<run_id>.yaml --data_root <data_proc> --ckpt_root <ckpt>
"""
import argparse
import csv
import json
import math
import os
import random
import subprocess
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from torch.utils.data import Dataset

from data.bdd100k import BDD100KDataset
from data.cityscapes import CityscapesDataset
from data.dataset_utils import IMAGENET_MEAN, IMAGENET_STD, ResumableSampler, read_split_stems
from fda import apply_fda_torch
from pseudo_label import CBSTThresholdTracker, apply_strong_aug_torch, init_ema, update_ema
from metrics.miou import miou, new_confusion, pixel_acc, update_confusion
from models.factory import build, forward_logits, param_groups, poly_lr_factor
from utils.seed import set_seed

ROOT = Path(__file__).resolve().parent
TRAIN_SPLITS = {"cs_train_core", "bdd_train_core"}
MONITOR_SPLITS = {"cs_val_tune", "bdd_val_tune", "train_subset", None}  # cấm cs_val/bdd_val (D3)
DEBUG_EXPS = {"DBG", "OVF"}  # chạy thử, không bắt buộc git sạch
LOG_FIELDS = ["iter", "loss", "lr_enc", "lr_dec", "sec_per_iter", "vram_mb"]


def load_config(path):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg["run_id"] != Path(path).stem:
        raise ValueError(f"run_id '{cfg['run_id']}' khác tên file config")
    d = cfg["data"]
    if d["train"] not in TRAIN_SPLITS:
        raise ValueError(f"data.train phải thuộc {TRAIN_SPLITS}")
    if d.get("monitor") not in MONITOR_SPLITS:
        raise ValueError(f"data.monitor='{d.get('monitor')}' bị cấm (rò rỉ, D3)")
    if d.get("monitor") == "train_subset" and not d.get("train_subset"):
        raise ValueError("monitor=train_subset cần data.train_subset")
    adapt = cfg["adapt"]
    method = adapt["method"]
    if method not in {"none", "ctrl", "cbst", "cbst_fda", "cbst_saug", "p1"}:
        raise ValueError(f"adapt.method không hợp lệ: {method}")
    if method in {"ctrl", "cbst", "cbst_fda", "cbst_saug", "p1"} and not adapt.get("init_ckpt"):
        raise ValueError(f"adapt.method={method} yêu cầu adapt.init_ckpt")
    if method in {"cbst", "cbst_fda", "cbst_saug", "p1"}:
        if adapt.get("target_split") != "bdd_train_unlab":
            raise ValueError("D14: UDA chỉ được phép dùng target_split='bdd_train_unlab'")
        if d.get("monitor") in {"bdd_val", "bdd_val_tune"}:
            raise ValueError("D14: UDA không được dùng nhãn BDD để monitor")
    loss_cfg = cfg["loss"]
    loss_name = loss_cfg.get("name", "ce")
    if loss_name not in {"ce", "ce_dice", "ohem_ce", "ohem_ce_dice"}:
        raise ValueError(f"loss.name không hợp lệ: {loss_name}")
    if loss_name in {"ohem_ce", "ohem_ce_dice"}:
        th = float(loss_cfg.get("thresh", 0.7))
        if not (0.0 < th < 1.0):
            raise ValueError(f"loss.thresh phải thuộc (0, 1), nhận: {th}")
        ratio = float(loss_cfg.get("min_kept_ratio", 0.0625))
        if not (0.0 < ratio <= 1.0):
            raise ValueError(f"loss.min_kept_ratio phải thuộc (0, 1], nhận: {ratio}")
    return cfg


def parse_crop_hw(crop_val):
    if isinstance(crop_val, (list, tuple)):
        if len(crop_val) != 2:
            raise ValueError(f"data.crop dạng [H, W] phải có 2 phần tử, nhận: {crop_val}")
        return (int(crop_val[0]), int(crop_val[1]))
    s = int(crop_val)
    return (s, s)


def make_dataset(split, data_root, cfg, augment):
    cls = BDD100KDataset if split.startswith("bdd") else CityscapesDataset
    d, seed = cfg["data"], cfg["seed"]
    extra_kw = {"cs_dir": d["cs_dir"]} if (not split.startswith("bdd") and d.get("cs_dir")) else {}
    return cls(proc_dir=data_root, split=split, splits_dir=ROOT / "data" / "splits", augment=augment,
               target_hw=tuple(d["base_hw"]), seed=seed, crop_hw=parse_crop_hw(d["crop"]),
               aug_preset=cfg["aug"]["preset"], **extra_kw)


class UnlabeledBDDDataset(Dataset):
    """Chỉ đọc ảnh bdd_train_unlab; TUYỆT ĐỐI không mở thư mục lbl (D3, D14)."""

    def __init__(self, proc_dir, split="bdd_train_unlab", splits_dir=None, crop_hw=(512, 512), seed=42):
        if split != "bdd_train_unlab":
            raise ValueError(f"Chỉ hỗ trợ split bdd_train_unlab, nhận: {split}")
        self.img_dir = Path(proc_dir) / "bdd100k_1024x576" / "train" / "img"
        if not self.img_dir.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục ảnh BDD không nhãn: {self.img_dir}")
        sp_dir = Path(splits_dir) if splits_dir is not None else (ROOT / "data" / "splits")
        self.stems = read_split_stems(sp_dir / f"{split}.txt")
        self.crop_hw = tuple(crop_hw)
        self.seed = int(seed)
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.stems)

    def _find_img(self, stem):
        for ext in (".jpg", ".png", ".jpeg"):
            p = self.img_dir / f"{stem}{ext}"
            if p.exists():
                return p
        raise FileNotFoundError(f"Không thấy ảnh đích cho stem={stem} trong {self.img_dir}")

    def __getitem__(self, index):
        if isinstance(index, (tuple, list)):
            idx, sample_k = int(index[0]), int(index[1])
            rng = random.Random(self.seed * 100003 + sample_k)
        else:
            idx, rng = int(index), self.rng
        img_p = self._find_img(self.stems[idx])
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Lỗi đọc ảnh đích: {img_p}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        th, tw = self.crop_hw
        h, w = rgb.shape[:2]
        if h < th or w < tw:
            rgb = cv2.resize(rgb, (max(w, tw), max(h, th)), interpolation=cv2.INTER_LINEAR)
            h, w = rgb.shape[:2]
        y0 = rng.randint(0, h - th)
        x0 = rng.randint(0, w - tw)
        rgb = rgb[y0 : y0 + th, x0 : x0 + tw]
        if rng.random() < 0.5:
            rgb = rgb[:, ::-1]
        img_f = (np.ascontiguousarray(rgb).astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.transpose(img_f, (2, 0, 1))).contiguous()


def take_subset(ds, n, seed):
    ds.stems = sorted(random.Random(seed).sample(ds.stems, min(n, len(ds.stems))))
    return ds


def worker_init(_):
    cv2.setNumThreads(0)
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def compute_loss(model, img, lbl, ignore=255, loss_cfg=None):
    logits = forward_logits(model, img)
    logits_f = logits.float()
    cfg_l = loss_cfg or {"name": "ce"}
    name = cfg_l.get("name", "ce")
    valid = lbl != ignore

    if name == "ce":
        total = F.cross_entropy(logits_f, lbl, ignore_index=ignore, reduction="sum")
        return total / valid.sum().clamp(min=1)

    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return logits_f.sum() * 0.0

    def _dice_term(smooth_val):
        probs = F.softmax(logits_f, dim=1)
        lbl_safe = lbl.masked_fill(~valid, 0)
        oh = F.one_hot(lbl_safe, num_classes=logits_f.shape[1]).permute(0, 3, 1, 2).float()
        vm = valid.unsqueeze(1).float()
        probs = probs * vm
        oh = oh * vm
        dims = (0, 2, 3)
        inter = (probs * oh).sum(dim=dims)
        denom = (probs + oh).sum(dim=dims)
        present = oh.sum(dim=dims) > 0
        dice = (2.0 * inter[present] + smooth_val) / (denom[present] + smooth_val)
        return 1.0 - dice.mean()

    def _ohem_term():
        thresh = float(cfg_l.get("thresh", 0.7))
        min_kept_ratio = float(cfg_l.get("min_kept_ratio", 0.0625))
        min_kept_abs = int(cfg_l.get("min_kept_abs", 0))
        per_px = F.cross_entropy(logits_f, lbl, ignore_index=ignore, reduction="none")
        vl = per_px[valid]
        min_kept = max(1, int(n_valid * min_kept_ratio))
        if min_kept_abs > 0:
            min_kept = max(min_kept, min_kept_abs)
        min_kept = min(min_kept, n_valid)
        t_loss = -math.log(thresh)
        hard = vl[vl > t_loss]
        if hard.numel() >= min_kept:
            return hard.mean()
        topk_vals, _ = torch.topk(vl, k=min_kept)
        return topk_vals.mean()

    if name == "ce_dice":
        ce_w = float(cfg_l.get("ce_weight", 1.0))
        dice_w = float(cfg_l.get("dice_weight", 1.0))
        smooth = float(cfg_l.get("smooth", 1.0))
        loss_ce = F.cross_entropy(logits_f, lbl, ignore_index=ignore, reduction="mean")
        return ce_w * loss_ce + dice_w * _dice_term(smooth)

    if name == "ohem_ce":
        return _ohem_term()

    if name == "ohem_ce_dice":
        ohem_w = float(cfg_l.get("ohem_weight", 1.0))
        dice_w = float(cfg_l.get("dice_weight", 1.0))
        smooth = float(cfg_l.get("smooth", 1.0))
        return ohem_w * _ohem_term() + dice_w * _dice_term(smooth)

    raise ValueError(f"loss.name không hỗ trợ: {name}")


@torch.no_grad()
def monitor(model, loader, device, amp):
    model.eval()
    conf = new_confusion(device=device)
    for img, lbl in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            pred = forward_logits(model, img.to(device)).argmax(1)
        update_confusion(conf, pred, lbl.to(device))
    model.train()
    m, _, n = miou(conf)
    return m, pixel_acc(conf), n


def git_info(config_path, require_clean):
    def git(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
    commit = git("rev-parse", "--short", "HEAD").stdout.strip()
    dirty = bool(git("status", "--porcelain", "--untracked-files=no").stdout.strip())
    if require_clean:
        tracked = git("ls-files", "--error-unmatch", str(Path(config_path).resolve())).returncode == 0
        if not commit or dirty or not tracked:
            raise RuntimeError("D22: config phải được commit và git phải sạch trước khi chạy")
    return commit, dirty


def lib_versions():
    out = {}
    for p in ("torch", "torchvision", "segmentation-models-pytorch", "transformers", "numpy"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def rng_state():
    s = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"].cpu())
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in s["cuda"]][: torch.cuda.device_count()])


def save_ckpt(path, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # ghi nguyên tử: ngắt giữa chừng không hỏng last.pt


def open_csv(path, fields, start):
    """Giữ các dòng có iter <= start (bỏ dòng ghi sau checkpoint cuối), rồi mở để ghi tiếp."""
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if int(r["iter"]) <= start]
    f = path.open("w", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
    return f, w


def train(config_path, data_root, ckpt_root, num_workers=2, stop_at=None, device=None, init_ckpt_root=None):
    cfg = load_config(config_path)
    t, d, run_id, seed = cfg["train"], cfg["data"], cfg["run_id"], cfg["seed"]
    commit, dirty = git_info(config_path, require_clean=cfg["exp"] not in DEBUG_EXPS)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = device.type == "cuda"
    amp = bool(t["amp"]) and cuda
    torch.backends.cudnn.benchmark = cuda
    set_seed(seed)

    model = build(cfg["model"]["name"], pretrained=cfg["model"]["init"] == "imagenet")
    model = model.float().to(device).train()  # from_pretrained trả về eval()
    opt = torch.optim.AdamW(param_groups(model, float(t["lr_enc"]), float(t["lr_dec"]), t["weight_decay"]))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: poly_lr_factor(i, t["iters"], t["warmup_iters"], t["poly_power"]))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    adapt = cfg["adapt"]
    method = adapt["method"]
    is_uda = method in {"cbst", "cbst_fda", "cbst_saug", "p1"}
    init_ckpt_used = None
    teacher, tracker = None, None
    if is_uda:
        pl_cfg = adapt.get("pseudo_label", {})
        tracker = CBSTThresholdTracker(
            num_classes=pl_cfg.get("num_classes", 19),
            keep_ratio=pl_cfg.get("keep_ratio", 0.5),
            min_conf=pl_cfg.get("min_conf", 0.60),
            max_thresh=pl_cfg.get("max_thresh", 0.95),
            thresh_ema=pl_cfg.get("thresh_ema", 0.9),
            max_quantile_samples=pl_cfg.get("max_quantile_samples", 100000),
        )

    out = Path(ckpt_root) / run_id
    out.mkdir(parents=True, exist_ok=True)
    last, start = out / "last.pt", 0
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)  # ckpt do chính mình ghi
        if ck["config"] != cfg:
            raise RuntimeError("Config khác với checkpoint: tạo run_id mới, không sửa giữa chừng (D22)")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        start = ck["iteration"]
        if is_uda:
            teacher = init_ema(model)
            if "teacher" in ck:
                teacher.load_state_dict(ck["teacher"])
            if "cbst" in ck:
                tracker.load_state_dict(ck["cbst"])
        print(f"RESUME từ iter {start}")
    else:
        if adapt.get("init_ckpt"):
            cand = Path(adapt["init_ckpt"])
            if not cand.is_absolute() and not cand.exists():
                base_init = Path(init_ckpt_root) if init_ckpt_root else Path(ckpt_root)
                cand = base_init / adapt["init_ckpt"]
            if not cand.exists():
                raise FileNotFoundError(f"Không tìm thấy checkpoint khởi đầu E1: {cand}")
            ck_init = torch.load(cand, map_location="cpu", weights_only=False)
            model.load_state_dict(ck_init["model"], strict=True)
            init_ckpt_used = str(cand)
            print(f"INIT trọng số từ {cand}", flush=True)
        if is_uda:
            teacher = init_ema(model)

    train_ds = make_dataset(d["train"], data_root, cfg, augment=True)
    if d.get("train_subset"):
        take_subset(train_ds, d["train_subset"], seed)
    per_iter = t["batch_size"] * t["accum"]
    loader = DataLoader(train_ds, batch_size=t["batch_size"], num_workers=num_workers,
                        sampler=ResumableSampler(len(train_ds), seed, start * per_iter),
                        pin_memory=cuda, worker_init_fn=worker_init,
                        generator=torch.Generator().manual_seed(seed))
    mon_loader = None
    if d.get("monitor"):
        if d["monitor"] == "train_subset":
            mon_ds = take_subset(make_dataset(d["train"], data_root, cfg, False), d["train_subset"], seed)
        else:
            mon_ds = make_dataset(d["monitor"], data_root, cfg, False)
        mon_loader = DataLoader(mon_ds, batch_size=1, num_workers=num_workers, worker_init_fn=worker_init,
                                generator=torch.Generator().manual_seed(seed))  # không đụng RNG chung

    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"run_id": run_id, "sessions": []}
    meta["sessions"].append({
        "start_iter": start, "git_commit": commit, "git_dirty": dirty, "libs": lib_versions(),
        "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    if init_ckpt_used is not None:
        meta["init_ckpt"] = init_ckpt_used
    meta["finished"] = False
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    log_f, log = open_csv(out / "log.csv", LOG_FIELDS, start)
    mon_f, mon = open_csv(out / "monitor.csv", ["iter", "miou", "pixel_acc", "n_classes"], start)
    try:
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(out / "tb", purge_step=start + 1)
    except ImportError:
        tb = None

    tgt_batches = None
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    if is_uda:
        tgt_bs = int(adapt.get("tgt_batch_size", t["batch_size"]))
        tgt_ds = UnlabeledBDDDataset(data_root, split=adapt["target_split"],
                                     splits_dir=ROOT / "data" / "splits",
                                     crop_hw=parse_crop_hw(d["crop"]), seed=seed + 7919)
        tgt_loader = DataLoader(tgt_ds, batch_size=tgt_bs, num_workers=num_workers,
                                sampler=ResumableSampler(len(tgt_ds), seed + 7919, start * tgt_bs * t["accum"]),
                                pin_memory=cuda, worker_init_fn=worker_init,
                                generator=torch.Generator().manual_seed(seed + 7919))
        tgt_batches = iter(tgt_loader) if start < min(t["iters"], stop_at or t["iters"]) else None

    end = min(t["iters"], stop_at or t["iters"])
    batches = iter(loader) if start < end else None
    log_every = t.get("log_every", 20)
    it, t0, n_timed, running = start, time.time(), 0, 0.0
    running_tgt, running_pl = 0.0, 0.0
    ignore_idx = cfg["loss"]["ignore_index"]
    use_fda = bool(adapt.get("use_fda", False))
    use_strong = bool(adapt.get("use_strong_aug", False))
    fda_cfg = adapt.get("fda", {})
    saug_cfg = adapt.get("strong_aug", {})
    ema_decay = float(adapt.get("ema", {}).get("decay", 0.999))
    lambda_tgt = float(adapt.get("pseudo_label", {}).get("lambda_tgt", 0.5))
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    while it < end:
        opt.zero_grad(set_to_none=True)
        step_loss, step_tgt, step_pl = 0.0, 0.0, 0.0
        for _ in range(t["accum"]):
            img, lbl = next(batches)
            img, lbl = img.to(device, non_blocking=True), lbl.to(device, non_blocking=True)
            img_t = None
            if is_uda:
                img_t = next(tgt_batches).to(device, non_blocking=True)
                if use_fda or use_strong:
                    s_01 = (img.float() * std_t + mean_t).clamp(0.0, 1.0)
                    t_01 = (img_t.float() * std_t + mean_t).clamp(0.0, 1.0)
                    if use_fda:
                        s_01 = apply_fda_torch(s_01, t_01, beta=float(fda_cfg.get("beta", 0.05)),
                                               prob=float(fda_cfg.get("prob", 0.5)))
                    if use_strong:
                        s_01 = apply_strong_aug_torch(s_01, saug_cfg)
                    img = (s_01 - mean_t) / std_t
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss_s = compute_loss(model, img, lbl, ignore_idx, loss_cfg=cfg["loss"]) / t["accum"]
            scaler.scale(loss_s).backward()
            step_loss += loss_s.item()
            if is_uda:
                with torch.no_grad():
                    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                        logits_tea = forward_logits(teacher, img_t)
                    pseudo, pl_frac = tracker.generate(logits_tea, ignore_index=ignore_idx)
                step_pl += pl_frac / t["accum"]
                valid_px = int((pseudo != ignore_idx).sum().item())
                if valid_px > 0 and lambda_tgt > 0.0:
                    img_t_s = img_t
                    if use_strong:
                        t_s_01 = apply_strong_aug_torch((img_t.float() * std_t + mean_t).clamp(0.0, 1.0), saug_cfg)
                        img_t_s = (t_s_01 - mean_t) / std_t
                    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                        loss_t = compute_loss(model, img_t_s, pseudo, ignore_idx, loss_cfg=cfg["loss"])
                        scaled_t = (lambda_tgt * loss_t) / t["accum"]
                    scaler.scale(scaled_t).backward()
                    step_tgt += loss_t.item() / t["accum"]
                    step_loss += scaled_t.item()
        if not np.isfinite(step_loss):
            raise RuntimeError(f"Loss = {step_loss} tại iter {it + 1}; last.pt trước đó vẫn còn")
        lrs = [g["lr"] for g in opt.param_groups]  # LR dùng cho đúng bước này
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        it += 1
        if is_uda:
            update_ema(teacher, model, it, max_decay=ema_decay)
        running += step_loss
        running_tgt += step_tgt
        running_pl += step_pl
        n_timed += 1

        if it % log_every == 0 or it == end:
            sec = (time.time() - t0) / n_timed
            vram = round(torch.cuda.max_memory_allocated() / 2**20) if cuda else 0
            row = {"iter": it, "loss": round(running / n_timed, 5), "lr_enc": lrs[0], "lr_dec": lrs[1],
                   "sec_per_iter": round(sec, 4), "vram_mb": vram}
            log.writerow(row)
            log_f.flush()
            if tb:
                tb.add_scalar("loss", row["loss"], it)
                tb.add_scalar("lr_enc", lrs[0], it)
            extra = f" loss_tgt={running_tgt / n_timed:.4f} pl_frac={running_pl / n_timed:.3f}" if is_uda else ""
            print(" ".join(f"{k}={v}" for k, v in row.items()) + extra, flush=True)
            t0, n_timed, running, running_tgt, running_pl = time.time(), 0, 0.0, 0.0, 0.0

        # monitor TRƯỚC khi lưu ckpt để resume không bỏ sót
        if mon_loader is not None and (it % t["monitor_every"] == 0 or it == t["iters"]):
            m, pa, n = monitor(model, mon_loader, device, amp)
            mon.writerow({"iter": it, "miou": round(m, 5), "pixel_acc": round(pa, 5), "n_classes": n})
            mon_f.flush()
            if tb:
                tb.add_scalar("monitor/miou", m, it)
            print(f"[monitor {d['monitor']}] iter={it} mIoU={m:.4f} pixel_acc={pa:.4f} n_classes={n}", flush=True)
            t0, n_timed, running = time.time(), 0, 0.0
        if it % t["ckpt_every"] == 0 or it == end:
            ckpt_state = dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                              scaler=scaler.state_dict(), iteration=it, rng=rng_state(), config=cfg)
            if is_uda:
                ckpt_state["teacher"] = teacher.state_dict()
                ckpt_state["cbst"] = tracker.state_dict()
            save_ckpt(last, **ckpt_state)
            t0, n_timed, running, running_tgt, running_pl = time.time(), 0, 0.0, 0.0, 0.0

    log_f.close()
    mon_f.close()
    if tb:
        tb.close()
    meta["finished"] = it >= t["iters"]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{'XONG' if meta['finished'] else 'DỪNG'} tại iter {it}/{t['iters']} | {last}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data_root", default=os.environ.get("DATA_PROC"))
    ap.add_argument("--ckpt_root", default=os.environ.get("CKPT_ROOT", "runs"))
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--stop_at", type=int, help="giả lập ngắt phiên (5.8)")
    ap.add_argument("--init_ckpt_root", default=os.environ.get("INIT_CKPT_ROOT", ""))
    a = ap.parse_args()
    if not a.data_root:
        ap.error("cần --data_root hoặc biến môi trường DATA_PROC")
    train(a.config, a.data_root, a.ckpt_root, a.num_workers, a.stop_at, init_ckpt_root=a.init_ckpt_root or None)
