"""Xuất mô hình (đã bọc forward_logits về full resolution) sang ONNX và kiểm tra độ lệch so với PyTorch."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from models.factory import build, forward_logits


class LogitsWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return forward_logits(self.model, x)


def load_model_from_ckpt(model_name, ckpt_path, device):
    model = build(model_name, pretrained=False)
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def export_one(model_name, ckpt_path, out_path, hw=(512, 1024), opset=17, verify=True, device="cpu"):
    h, w = int(hw[0]), int(hw[1])
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    model = load_model_from_ckpt(model_name, ckpt_path, device)
    wrapper = LogitsWrapper(model).to(device).eval()
    dummy = torch.randn(1, 3, h, w, device=device, dtype=torch.float32)

    export_kwargs = dict(
        input_names=["input"],
        output_names=["logits"],
        opset_version=opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, dummy, str(out_p), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy, str(out_p), **export_kwargs)

    info = {
        "model": model_name,
        "ckpt": str(ckpt_path),
        "onnx": str(out_p),
        "hw": [h, w],
        "opset": opset,
        "size_mb": round(out_p.stat().st_size / (1024 * 1024), 3),
    }

    if verify:
        import onnx
        import onnxruntime as ort

        onnx_model = onnx.load(str(out_p))
        onnx.checker.check_model(onnx_model)
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if str(device).startswith("cuda") else ["CPUExecutionProvider"]
        sess = ort.InferenceSession(str(out_p), providers=providers)
        with torch.no_grad():
            pt_out = wrapper(dummy).cpu().numpy()
        ort_out = sess.run(None, {sess.get_inputs()[0].name: dummy.cpu().numpy()})[0]
        diff = np.abs(pt_out - ort_out)
        agree = float((pt_out.argmax(axis=1) == ort_out.argmax(axis=1)).mean())
        info["ort_providers"] = sess.get_providers()
        info["max_abs_diff"] = float(diff.max())
        info["mean_abs_diff"] = float(diff.mean())
        info["argmax_agree"] = agree

    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hw", type=int, nargs=2, default=[512, 1024], metavar=("H", "W"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    info = export_one(a.model, a.ckpt, a.out, hw=tuple(a.hw), opset=a.opset, verify=not a.no_verify, device=a.device)
    print(json.dumps(info, indent=2))
    meta_p = Path(a.out).with_suffix(".export.json")
    meta_p.write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
