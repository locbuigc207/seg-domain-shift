import argparse
import datetime
import importlib
import inspect
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from data.label_mapping import validate_label
from metrics.boundary import boundary_band
from metrics.miou import mean_acc, miou, new_confusion, per_image_confusion, pixel_acc
from models.factory import build, forward_logits

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

EVAL_SET_SPECS = {
    "cs_val_tune": ("cityscapes_1024x512", "train"),
    "cs_val": ("cityscapes_1024x512", "val"),
    "bdd_val_tune": ("bdd100k_1024x576", "train"),
    "bdd_val": ("bdd100k_1024x576", "val"),
    "acdc_val": ("acdc_1024x540", "val"),
    "cs_val_tune_s075": ("cityscapes_768x384", "train"),
    "cs_val_s075": ("cityscapes_768x384", "val"),
    "bdd_val_s075": ("bdd100k_768x432", "val"),
}
EVAL_GT_OVERRIDE = {
    "cs_val_tune_s075": ("cityscapes_1024x512", "cs_val_tune"),
    "cs_val_s075": ("cityscapes_1024x512", "cs_val"),
    "bdd_val_s075": ("bdd100k_1024x576", "bdd_val"),
}


def resolve_proc_dir(cli_proc_dir=None):
    if cli_proc_dir:
        return Path(cli_proc_dir)
    env_dir = os.environ.get("DATA_PROC_DIR")
    if env_dir:
        return Path(env_dir)
    for candidate in (Path("/content/data_proc"), Path(r"D:\datasets\data_proc"), Path("data_proc")):
        if candidate.exists():
            return candidate
    return Path("data_proc")


def find_file_with_stem(directory, stem, exts=(".png", ".jpg", ".jpeg")):
    for ext in exts:
        p = directory / f"{stem}{ext}"
        if p.exists():
            return p
    matches = list(directory.glob(f"{stem}.*"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Không tìm thấy tệp cho stem '{stem}' trong {directory}")


def load_eval_items(eval_set, proc_dir, split_file=None):
    if eval_set not in EVAL_SET_SPECS:
        raise ValueError(f"eval_set không hợp lệ: {eval_set}")
    ds_folder, sub_split = EVAL_SET_SPECS[eval_set]
    gt_folder, split_name = EVAL_GT_OVERRIDE.get(eval_set, (ds_folder, eval_set))
    sfile = Path(split_file) if split_file else Path("data/splits") / f"{split_name}.txt"
    if not sfile.exists():
        raise FileNotFoundError(f"Không tìm thấy danh sách split: {sfile}")
    stems = [line.strip() for line in sfile.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    img_dir = Path(proc_dir) / ds_folder / sub_split / "img"
    lbl_dir = Path(proc_dir) / gt_folder / sub_split / "lbl"
    if not img_dir.exists() or not lbl_dir.exists():
        raise FileNotFoundError(f"Thiếu thư mục dữ liệu đã tiền xử lý: {img_dir} hoặc {lbl_dir}")
    items = []
    for stem in stems:
        items.append((stem, find_file_with_stem(img_dir, stem), find_file_with_stem(lbl_dir, stem, exts=(".png",))))
    return items


def apply_optional_corruption(img_rgb, corruption, severity, name):
    if not corruption or corruption == "none" or int(severity) == 0:
        return img_rgb
    try:
        mod = importlib.import_module("robustness.corruptions")
    except Exception as exc:
        raise RuntimeError("Không thể nạp robustness.corruptions") from exc
    if not hasattr(mod, "apply"):
        raise NotImplementedError("robustness/corruptions.py chưa cài đặt hàm apply (làm ở W4-06)")
    return mod.apply(img_rgb, corruption, int(severity), name)


def preprocess_image_rgb(img_rgb):
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.transpose(x, (2, 0, 1))).contiguous()


def parse_model_from_run_id(run_id):
    parts = run_id.split("-")
    if len(parts) >= 2:
        return parts[1]
    raise ValueError(f"Không suy ra được tên mô hình từ run_id: {run_id}")


def load_pytorch_model(ckpt_path, run_id, model_name_override, device):
    ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt_obj.get("config", {}) if isinstance(ckpt_obj, dict) else {}
    model_name = model_name_override or cfg.get("model", {}).get("name") or parse_model_from_run_id(run_id)

    sig = inspect.signature(build)
    if "pretrained" in sig.parameters:
        model = build(model_name, pretrained=False)
    elif "encoder_weights" in sig.parameters:
        model = build(model_name, encoder_weights=None)
    else:
        model = build(model_name)

    if isinstance(ckpt_obj, dict):
        state = (
            ckpt_obj.get("model")
            or ckpt_obj.get("model_state_dict")
            or ckpt_obj.get("state_dict")
            or ckpt_obj
        )
    else:
        state = ckpt_obj
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    iters = int(ckpt_obj.get("iter", ckpt_obj.get("iteration", 0))) if isinstance(ckpt_obj, dict) else 0
    return model, model_name, iters


def get_git_commit():
    try:
        full = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        short = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        return full, short
    except Exception:
        return "unknown", "unknown"


def get_gpu_name(device):
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(device)
    return "cpu"


def collect_versions():
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
    }
    for pkg in ("torchvision", "segmentation_models_pytorch", "transformers", "albumentations", "onnx", "onnxruntime"):
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            versions[pkg] = "not_installed"
    return versions


def run_evaluation(args):
    t0 = time.time()
    out_dir = Path(args.out) if args.out else Path("results/raw") / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    proc_dir = resolve_proc_dir(args.proc_dir)
    items = load_eval_items(args.eval_set, proc_dir, split_file=args.split_file)

    corruption = args.corruption if args.corruption else "none"
    severity = int(args.severity) if args.severity is not None else 0

    ort_session = None
    ort_input_name = None
    if args.onnx:
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
        ort_session = ort.InferenceSession(str(args.onnx), providers=providers)
        ort_input_name = ort_session.get_inputs()[0].name
        model = None
        model_name = args.model or parse_model_from_run_id(args.run_id)
        ckpt_iters = 0
    else:
        if not args.ckpt:
            raise ValueError("Phải truyền --ckpt khi không dùng --onnx")
        model, model_name, ckpt_iters = load_pytorch_model(args.ckpt, args.run_id, args.model, device)

    total_conf = new_confusion(19, device="cpu")
    names = []
    per_img_conf = []
    per_img_band = []
    first_in_hw = None
    first_pad_hw = None
    first_gt_hw = None

    with torch.no_grad():
        for stem, img_path, lbl_path in items:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Không đọc được ảnh: {img_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = apply_optional_corruption(rgb, corruption, severity, stem)

            lbl = cv2.imread(str(lbl_path), cv2.IMREAD_UNCHANGED)
            if lbl is None:
                raise FileNotFoundError(f"Không đọc được nhãn: {lbl_path}")
            if lbl.ndim == 3:
                lbl = lbl[:, :, 0]
            validate_label(lbl)

            x = preprocess_image_rgb(rgb).unsqueeze(0)
            in_h, in_w = x.shape[-2:]
            gt_h, gt_w = lbl.shape[:2]
            pad_h = (32 - in_h % 32) % 32
            pad_w = (32 - in_w % 32) % 32
            if first_in_hw is None:
                first_in_hw = [int(in_h), int(in_w)]
                first_pad_hw = [int(pad_h), int(pad_w)]
                first_gt_hw = [int(gt_h), int(gt_w)]
            if pad_h or pad_w:
                x = torch.nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
            if ort_session is not None:
                logits_np = ort_session.run(None, {ort_input_name: x.numpy()})[0]
                logits = torch.from_numpy(logits_np)
            else:
                logits = forward_logits(model, x.to(device)).cpu()
            if pad_h or pad_w:
                logits = logits[:, :, :in_h, :in_w]
            if logits.shape[-2:] != (gt_h, gt_w):
                logits = torch.nn.functional.interpolate(
                    logits, size=(gt_h, gt_w), mode="bilinear", align_corners=False
                )

            pred = logits.argmax(dim=1).squeeze(0).long()
            target = torch.from_numpy(lbl.astype(np.int64))

            c_img = per_image_confusion(pred, target, num_classes=19, ignore=255)
            band_mask = boundary_band(lbl.astype(np.uint8), width=4, ignore=255)
            c_band = per_image_confusion(
                pred, target, num_classes=19, ignore=255, region=torch.from_numpy(band_mask)
            )

            total_conf += c_img
            names.append(stem)
            per_img_conf.append(c_img.numpy().astype(np.int32))
            per_img_band.append(c_band.numpy().astype(np.int32))

    conf_arr = np.stack(per_img_conf, axis=0) if per_img_conf else np.zeros((0, 19, 19), dtype=np.int32)
    band_arr = np.stack(per_img_band, axis=0) if per_img_band else np.zeros((0, 19, 19), dtype=np.int32)
    assert np.array_equal(total_conf.numpy(), conf_arr.sum(axis=0)), "Tổng per-image confusion không khớp tổng tập!"

    m_iou, iou_vec, n_present = miou(total_conf)
    p_acc = pixel_acc(total_conf)
    m_acc = mean_acc(total_conf)
    iou_list = [None if torch.isnan(v) else float(v.item()) for v in iou_vec]

    git_full, git_short = get_git_commit()
    gpu_name = get_gpu_name(device)
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    summary = {
        "run_id": args.run_id,
        "model": model_name,
        "iters": ckpt_iters,
        "eval_set": args.eval_set,
        "n_images": len(names),
        "miou": None if np.isnan(m_iou) else float(m_iou),
        "pixel_acc": None if np.isnan(p_acc) else float(p_acc),
        "mean_acc": None if np.isnan(m_acc) else float(m_acc),
        "iou_per_class": iou_list,
        "n_classes_present": int(n_present),
        "eval_input_hw": first_in_hw,
        "eval_pad_hw": first_pad_hw,
        "eval_gt_hw": first_gt_hw,
        "corruption": corruption,
        "severity": severity,
        "ckpt_path": str(args.ckpt) if args.ckpt else "",
        "onnx_path": str(args.onnx) if args.onnx else "",
        "git_commit": git_short,
        "gpu": gpu_name,
        "date": now_iso[:10],
    }

    meta = {
        "run_id": args.run_id,
        "eval_set": args.eval_set,
        "ckpt_path": str(args.ckpt) if args.ckpt else "",
        "onnx_path": str(args.onnx) if args.onnx else "",
        "proc_dir": str(proc_dir),
        "git_commit": git_full,
        "git_commit_short": git_short,
        "gpu": gpu_name,
        "versions": collect_versions(),
        "timestamp": now_iso,
        "elapsed_sec": round(time.time() - t0, 3),
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(
        out_dir / "per_image_confusion.npz",
        names=np.asarray(names),
        conf=conf_arr,
        conf_band=band_arr,
    )
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[OK] {args.run_id} | {args.eval_set} | n={len(names)} | "
        f"mIoU={summary['miou']:.4f} | pAcc={summary['pixel_acc']:.4f} -> {out_dir}"
    )


def build_parser():
    p = argparse.ArgumentParser(description="Đánh giá mô hình phân đoạn ngữ nghĩa theo giao thức 5.4")
    p.add_argument("--run_id", required=True, help="Mã định danh run, ví dụ E1-segformer_b1-cs-src-s42")
    p.add_argument("--ckpt", default="", help="Đường dẫn checkpoint .pt")
    p.add_argument(
        "--eval_set",
        required=True,
        choices=list(EVAL_SET_SPECS),
        help="Tập đánh giá",
    )
    p.add_argument("--corruption", default="none", help="Họ nhiễu nhân tạo (mục 6.7)")
    p.add_argument("--severity", type=int, default=0, choices=[0, 1, 2, 3, 4, 5], help="Mức nhiễu 0..5")
    p.add_argument("--onnx", default="", help="Đường dẫn mô hình ONNX (nếu đánh giá ONNX Runtime)")
    p.add_argument("--out", default="", help="Thư mục lưu summary.json, per_image_confusion.npz, meta.json")
    p.add_argument("--proc_dir", default="", help="Thư mục data_proc đã tiền xử lý")
    p.add_argument("--split_file", default="", help="Tùy chọn: tệp danh sách stem thay thế")
    p.add_argument("--model", default="", help="Tùy chọn: ghi đè tên mô hình trong factory")
    p.add_argument("--device", default="", help="Tùy chọn: cuda hoặc cpu")
    return p


if __name__ == "__main__":
    run_evaluation(build_parser().parse_args())
