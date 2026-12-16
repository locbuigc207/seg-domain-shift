"""Huấn luyện theo hợp đồng 5.3: resume đủ trạng thái, AMP, clip, warm-up + poly, CE trên logit đã upsample.

Chạy: python train.py --config configs/exp/<run_id>.yaml --data_root <data_proc> --ckpt_root <ckpt>
"""
import argparse
import csv
import json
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

from data.bdd100k import BDD100KDataset
from data.cityscapes import CityscapesDataset
from data.dataset_utils import ResumableSampler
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
    if cfg["adapt"]["method"] != "none":
        raise NotImplementedError("adapt.method p1/cbst/ctrl sẽ cài ở Session 6")
    if cfg["loss"]["name"] != "ce":
        raise NotImplementedError("Dice/OHEM chỉ ở E7")
    return cfg


def make_dataset(split, data_root, cfg, augment):
    cls = BDD100KDataset if split.startswith("bdd") else CityscapesDataset
    d, seed = cfg["data"], cfg["seed"]
    return cls(proc_dir=data_root, split=split, splits_dir=ROOT / "data" / "splits", augment=augment,
               target_hw=tuple(d["base_hw"]), seed=seed, crop_hw=(d["crop"], d["crop"]),
               aug_preset=cfg["aug"]["preset"])


def take_subset(ds, n, seed):
    ds.stems = sorted(random.Random(seed).sample(ds.stems, min(n, len(ds.stems))))
    return ds


def worker_init(_):
    cv2.setNumThreads(0)
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def compute_loss(model, img, lbl, ignore=255):
    """CE (D6). Lấy tổng / số pixel hợp lệ để batch toàn 255 không sinh NaN. Session 6 mở rộng tại đây."""
    logits = forward_logits(model, img)
    total = F.cross_entropy(logits, lbl, ignore_index=ignore, reduction="sum")
    return total / (lbl != ignore).sum().clamp(min=1)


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


def train(config_path, data_root, ckpt_root, num_workers=2, stop_at=None, device=None):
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
        print(f"RESUME từ iter {start}")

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

    end = min(t["iters"], stop_at or t["iters"])
    batches = iter(loader) if start < end else None
    log_every = t.get("log_every", 20)
    it, t0, n_timed, running = start, time.time(), 0, 0.0
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    while it < end:
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(t["accum"]):
            img, lbl = next(batches)
            img, lbl = img.to(device, non_blocking=True), lbl.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = compute_loss(model, img, lbl, cfg["loss"]["ignore_index"]) / t["accum"]
            scaler.scale(loss).backward()
            step_loss += loss.item()
        if not np.isfinite(step_loss):
            raise RuntimeError(f"Loss = {step_loss} tại iter {it + 1}; last.pt trước đó vẫn còn")
        lrs = [g["lr"] for g in opt.param_groups]  # LR dùng cho đúng bước này
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
        scaler.step(opt)
        scaler.update()
        sched.step()
        it += 1
        running += step_loss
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
            print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
            t0, n_timed, running = time.time(), 0, 0.0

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
            save_ckpt(last, model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                      scaler=scaler.state_dict(), iteration=it, rng=rng_state(), config=cfg)
            t0, n_timed, running = time.time(), 0, 0.0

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
    a = ap.parse_args()
    if not a.data_root:
        ap.error("cần --data_root hoặc biến môi trường DATA_PROC")
    train(a.config, a.data_root, a.ckpt_root, a.num_workers, a.stop_at)
