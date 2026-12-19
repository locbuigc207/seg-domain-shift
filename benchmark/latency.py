"""Đo E6: độ trễ & FPS trên cùng 1 GPU (PyTorch FP32, AMP FP16, ONNX Runtime CUDA)."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from models.factory import build, forward_logits


def _summarize(times_ms):
    arr = np.asarray(times_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "std_ms": round(float(arr.std()), 3),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def bench_pytorch(model, x, amp=False, warmup=30, iters=200):
    cuda = x.is_cuda
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(warmup):
            with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
                _ = forward_logits(model, x)
        if cuda:
            torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with torch.autocast(x.device.type, dtype=torch.float16, enabled=amp):
                _ = forward_logits(model, x)
            if cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    res = _summarize(times)
    res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else 0.0
    return res


def bench_onnx(onnx_path, hw, require_cuda=True, warmup=30, iters=200):
    import onnxruntime as ort

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if require_cuda else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    active = sess.get_providers()
    if require_cuda and "CUDAExecutionProvider" not in active:
        raise RuntimeError(f"ONNX Runtime không kích hoạt CUDAExecutionProvider! active={active}")
    inp_name = sess.get_inputs()[0].name
    x_np = np.random.randn(1, 3, hw[0], hw[1]).astype(np.float32)
    for _ in range(warmup):
        _ = sess.run(None, {inp_name: x_np})
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _ = sess.run(None, {inp_name: x_np})
        times.append((time.perf_counter() - t0) * 1000.0)
    res = _summarize(times)
    res["ort_providers"] = active
    res["onnx_mb"] = round(Path(onnx_path).stat().st_size / (1024 * 1024), 3)
    return res


def to_markdown(rows):
    hdr = "| Model | H×W | Params (M) | Backend | Mean (ms) | p50 (ms) | p95 (ms) | FPS | VRAM (MB) / Size (MB) |"
    sep = "| --- | :---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"
    out = [hdr, sep]
    for r in rows:
        extra = f"{r.get('peak_vram_mb', r.get('onnx_mb', '-'))}"
        out.append(
            f"| `{r['model']}` | {r['hw'][0]}×{r['hw'][1]} | {r['params_m']:.2f} | {r['backend']} "
            f"| {r['mean_ms']:.2f} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['fps']:.1f} | {extra} |"
        )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--hw", type=int, nargs=2, default=[512, 1024], metavar=("H", "W"))
    ap.add_argument("--onnx_dir", default="")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out_json", default="results/tables/e6_latency.json")
    ap.add_argument("--out_md", default="results/tables/T9_e6_latency.md")
    ap.add_argument("--allow_cpu_ort", action="store_true")
    a = ap.parse_args()

    device = torch.device(a.device)
    hw = tuple(a.hw)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    rows = []
    for name in a.models:
        model = build(name, pretrained=False).to(device).eval()
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        x = torch.randn(1, 3, hw[0], hw[1], device=device, dtype=torch.float32)

        fp32 = bench_pytorch(model, x, amp=False, warmup=a.warmup, iters=a.iters)
        rows.append({"model": name, "hw": list(hw), "params_m": round(params_m, 2), "backend": "pt_fp32", **fp32})
        print(f"[{name}] pt_fp32: {fp32}", flush=True)

        if device.type == "cuda":
            fp16 = bench_pytorch(model, x, amp=True, warmup=a.warmup, iters=a.iters)
            rows.append({"model": name, "hw": list(hw), "params_m": round(params_m, 2), "backend": "pt_amp_fp16", **fp16})
            print(f"[{name}] pt_amp_fp16: {fp16}", flush=True)

        del model, x
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if a.onnx_dir:
            op = Path(a.onnx_dir) / f"{name}_{hw[0]}x{hw[1]}.onnx"
            if op.exists():
                ort_res = bench_onnx(op, hw, require_cuda=(device.type == "cuda" and not a.allow_cpu_ort),
                                     warmup=a.warmup, iters=a.iters)
                rows.append({"model": name, "hw": list(hw), "params_m": round(params_m, 2), "backend": "onnx_rt", **ort_res})
                print(f"[{name}] onnx_rt: {ort_res}", flush=True)
            else:
                print(f"[{name}] bỏ qua ONNX (không thấy {op})", flush=True)

    payload = {"gpu": gpu_name, "torch": torch.__version__, "hw": list(hw), "warmup": a.warmup, "iters": a.iters, "rows": rows}
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = to_markdown(rows)
    Path(a.out_md).write_text(f"# E6 Latency Benchmark ({gpu_name}, H×W={hw[0]}×{hw[1]})\n\n{md}\n", encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
