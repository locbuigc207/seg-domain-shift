"""Tạo mô hình (D2), forward chung (D6), nhóm tham số, lịch LR, smoke test W1-07."""
import argparse
import time

import torch
import torch.nn.functional as F

NUM_CLASSES = 19
MODEL_NAMES = ("deeplabv3p_r50", "unet_r34", "segformer_b1", "segformer_b0", "deeplabv3p_mnv2")
SEGFORMER_CKPT = {"segformer_b0": "nvidia/mit-b0", "segformer_b1": "nvidia/mit-b1"}
# Chỉ dùng khi pretrained=False (test chạy không cần tải trọng số)
SEGFORMER_HIDDEN = {"segformer_b0": [32, 64, 160, 256], "segformer_b1": [64, 128, 320, 512]}


def build(name, pretrained=True):
    """Trả về module. pretrained=True: encoder ImageNet (D9).

    Lưu ý: from_pretrained trả mô hình ở chế độ eval(); train.py phải gọi model.train().
    """
    if name in SEGFORMER_CKPT:
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained:
            return SegformerForSemanticSegmentation.from_pretrained(
                SEGFORMER_CKPT[name], num_labels=NUM_CLASSES, ignore_mismatched_sizes=True)
        cfg = SegformerConfig(num_labels=NUM_CLASSES, hidden_sizes=SEGFORMER_HIDDEN[name],
                              depths=[2, 2, 2, 2], decoder_hidden_size=256)
        return SegformerForSemanticSegmentation(cfg)

    import segmentation_models_pytorch as smp
    weights = "imagenet" if pretrained else None
    if name == "deeplabv3p_r50":
        return smp.DeepLabV3Plus("resnet50", encoder_weights=weights,
                                 encoder_output_stride=16, classes=NUM_CLASSES)
    if name == "unet_r34":
        return smp.Unet("resnet34", encoder_weights=weights, classes=NUM_CLASSES)
    if name == "deeplabv3p_mnv2":
        return smp.DeepLabV3Plus("mobilenet_v2", encoder_weights=weights, classes=NUM_CLASSES)
    raise KeyError(f"Không có mô hình '{name}'. Chọn một trong {MODEL_NAMES}")


def _is_hf(model):
    return model.__class__.__module__.startswith("transformers")


def _raw_logits(model, x):
    out = model(pixel_values=x) if _is_hf(model) else model(x)
    return out.logits if hasattr(out, "logits") else out


def forward_logits(model, x):
    # D6: mọi loss và metric dùng logit đã nội suy về kích thước ảnh vào
    return F.interpolate(_raw_logits(model, x), size=x.shape[-2:],
                         mode="bilinear", align_corners=False)


def param_groups(model, lr_enc, lr_dec, weight_decay=0.01):
    if _is_hf(model):
        enc, dec = list(model.segformer.parameters()), list(model.decode_head.parameters())
    else:
        enc = list(model.encoder.parameters())
        dec = list(model.decoder.parameters()) + list(model.segmentation_head.parameters())
    assert len(enc) + len(dec) == len(list(model.parameters())), \
        "có tham số không thuộc encoder hoặc decoder"
    return [{"params": enc, "lr": lr_enc, "weight_decay": weight_decay},
            {"params": dec, "lr": lr_dec, "weight_decay": weight_decay}]


def poly_lr_factor(it, total, warmup, power=0.9):
    # dùng với torch.optim.lr_scheduler.LambdaLR(opt, lambda it: poly_lr_factor(it, N, W))
    if it < warmup:
        return (it + 1) / warmup
    return max(0.0, 1 - (it - warmup) / max(1, total - warmup)) ** power


def smoke_test(pretrained=True, device=None, names=MODEL_NAMES):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = device.startswith("cuda")
    gpu = torch.cuda.get_device_name(0) if cuda else "không có"
    print(f"torch {torch.__version__} | device {device} | GPU {gpu} | pretrained={pretrained}")
    for name in names:
        t0 = time.time()
        model = build(name, pretrained=pretrained)
        load_s = time.time() - t0
        param_groups(model, 6e-5, 6e-4)  # assert: không sót tham số
        model = model.to(device).eval()
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        for h, w in [(512, 1024), (576, 1024)]:
            x = torch.randn(1, 3, h, w, device=device)
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                out = forward_logits(model, x)
                vram = f"{torch.cuda.max_memory_allocated() / 2**20:.0f}MB" if cuda else "n/a"
                raw = _raw_logits(model, x)
            exp_raw = (1, NUM_CLASSES, h // 4, w // 4) if _is_hf(model) else (1, NUM_CLASSES, h, w)
            assert tuple(raw.shape) == exp_raw, (name, tuple(raw.shape), exp_raw)
            assert tuple(out.shape) == (1, NUM_CLASSES, h, w), (name, tuple(out.shape))
            print(f"{name:16s} {h}x{w} raw={tuple(raw.shape)} out={tuple(out.shape)} "
                  f"params={n_params:.2f}M load={load_s:.1f}s vram_infer={vram}")
            del x, out, raw
        del model
    print("SMOKE PASS")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pretrained", action="store_true", help="không tải trọng số")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    smoke_test(pretrained=not a.no_pretrained, device=a.device)
