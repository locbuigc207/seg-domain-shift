import csv
import json
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CLASSES = [
    "road", "sidewalk", "building", "wall", "fence",
    "pole", "t-light", "t-sign", "vegetation", "terrain",
    "sky", "person", "rider", "car", "truck",
    "bus", "train", "motorcycle", "bicycle",
]

ROOT = pathlib.Path(".")
RAW = ROOT / "results" / "raw"
LATENCY = RAW / "latency.csv"
OUT_TAB = ROOT / "results" / "tables"
OUT_FIG = ROOT / "results" / "figures"
OUT_TAB.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)


def load_csv(path: pathlib.Path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def parity_check():
    es = json.loads((ROOT / "results/e6/e6_export_summary.json").read_text(encoding="utf-8"))
    out_rows = []
    print("\n=== E6 ONNX vs PyTorch Parity (cs_val_tune) ===")
    for sfile in sorted((ROOT / "results/e6").glob("parity_*_cs_val_tune/summary.json")):
        s = json.loads(sfile.read_text(encoding="utf-8"))
        rid, model = s["run_id"], s["model"]
        onnx_miou = float(s["miou"])
        pt_file = RAW / f"{rid}__cs_val_tune" / "summary.json"
        assert pt_file.exists(), f"Missing PyTorch summary: {pt_file}"
        pt_s = json.loads(pt_file.read_text(encoding="utf-8"))
        assert pt_s["n_images"] == s["n_images"], f"n_images mismatch for {rid}"
        pt_miou = float(pt_s["miou"])
        delta = onnx_miou - pt_miou
        exp = es.get(model, {})
        out_rows.append({
            "model": model,
            "run_id": rid,
            "n_images": s["n_images"],
            "pt_miou": f"{pt_miou:.6f}",
            "onnx_miou": f"{onnx_miou:.6f}",
            "delta_onnx_minus_pt": f"{delta:+.6f}",
            "size_mb": exp.get("size_mb", ""),
            "max_abs_diff": exp.get("max_abs_diff", ""),
            "mean_abs_diff": exp.get("mean_abs_diff", ""),
            "argmax_agree": exp.get("argmax_agree", ""),
        })
        print(f"  {model:16s} | pt={pt_miou:.6f} | onnx={onnx_miou:.6f} | delta={delta:+.6f} | max_diff={exp.get('max_abs_diff'):.3e} | size={exp.get('size_mb')} MB")
    assert len(out_rows) == 5, f"Expected 5 models, got {len(out_rows)}"
    out_csv = OUT_TAB / "T9_e6_parity_check.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"WROTE: {out_csv}")


def plot_h7_pareto():
    bdd_miou = {}
    for sfile in sorted(RAW.glob("E1-*-cs-src-s42__bdd_val/summary.json")):
        s = json.loads(sfile.read_text(encoding="utf-8"))
        bdd_miou[s["model"]] = float(s["miou"]) * 100.0
    assert len(bdd_miou) == 5, f"Expected 5 E1 s42 bdd_val models, got {bdd_miou}"

    lat_rows = load_csv(LATENCY)
    by_model = {}
    for raw_r in lat_rows:
        r = {k.strip().lower(): (v or "").strip() for k, v in raw_r.items()}
        model, backend = r.get("model", ""), r.get("backend", "")
        fps = float(r["fps"]) if r.get("fps") else 1000.0 / float(r["mean_ms"])
        by_model.setdefault(model, {})[backend] = fps

    print("\n=== H7 PLOTTED POINTS (mIoU bdd_val % vs FPS on Tesla T4 512x1024) ===")
    fig, ax = plt.subplots(figsize=(7.8, 4.9))
    styles = {
        "pt_fp32": ("o", "white", "#111111", "PyTorch FP32"),
        "pt_amp_fp16": ("s", "#111111", "#111111", "PyTorch AMP FP16"),
        "onnx_rt": ("^", "#777777", "#111111", "ONNX Runtime (FP32)"),
    }
    offsets = {
        "deeplabv3p_mnv2": (0, 9),
        "segformer_b0": (7, -3),
        "deeplabv3p_r50": (7, 4),
        "unet_r34": (7, -6),
        "segformer_b1": (7, 2),
    }
    all_fps = []
    for model, miou in sorted(bdd_miou.items(), key=lambda kv: kv[1]):
        assert model in by_model, f"Missing latency for {model}"
        m_fps = by_model[model]
        fps_list = [m_fps[b] for b in ("onnx_rt", "pt_fp32", "pt_amp_fp16") if b in m_fps]
        all_fps.extend(fps_list)
        print(f"  {model:16s} | bdd={miou:5.2f}% | ort={m_fps.get('onnx_rt',0):5.2f} | fp32={m_fps.get('pt_fp32',0):5.2f} | fp16={m_fps.get('pt_amp_fp16',0):5.2f}")
        ax.plot(fps_list, [miou] * len(fps_list), color="#aaaaaa", linewidth=1.1, zorder=1)
        for b, (mk, fc, ec, _) in styles.items():
            if b in m_fps:
                ax.scatter(m_fps[b], miou, marker=mk, s=72, facecolors=fc, edgecolors=ec, linewidths=1.1, zorder=3)
        anchor_x = m_fps["pt_amp_fp16"]
        dx, dy = offsets.get(model, (7, 0))
        ha = "center" if model == "deeplabv3p_mnv2" else "left"
        ax.annotate(model, (anchor_x, miou), xytext=(dx, dy), textcoords="offset points", fontsize=8.3, ha=ha, va="center")

    for _, (mk, fc, ec, lbl) in styles.items():
        ax.scatter([], [], marker=mk, s=65, facecolors=fc, edgecolors=ec, linewidths=1.1, label=lbl)
    ymin, ymax = min(bdd_miou.values()), max(bdd_miou.values())
    ax.set_xlim(max(0.0, min(all_fps) - 6.0), max(all_fps) + 11.0)
    ax.set_ylim(ymin - 2.2, ymax + 2.2)
    ax.axvline(30.0, color="#333333", linestyle="--", linewidth=1.0, zorder=0)
    ax.text(31.2, ymin - 1.6, "30 FPS", fontsize=8.0, color="#333333", va="bottom")
    ax.set_xlabel("Tốc độ suy luận (FPS) trên Tesla T4, 512×1024")
    ax.set_ylabel("mIoU zero-shot trên bdd_val (%)")
    ax.set_title("H7. Đánh đổi mIoU (bdd_val) và FPS trên 3 backend")
    ax.grid(True, linestyle=":", linewidth=0.6, color="#cccccc")
    ax.legend(frameon=True, fontsize=8.2, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG / f"fig7_pareto_miou_fps.{ext}", dpi=300)
    plt.close(fig)
    print(f"WROTE: {OUT_FIG / 'fig7_pareto_miou_fps.{pdf,png}'}")


def extract_cm(npz_path: pathlib.Path):
    d = np.load(npz_path)
    for key in ("per_image_confusion", "per_image_cm", "cm", "confusion", "confusion_matrix", "conf"):
        if key in d.files:
            arr = d[key]
            break
    else:
        arr = next(d[k] for k in d.files if d[k].ndim >= 2 and d[k].shape[-2:] == (19, 19))
    if arr.ndim == 3:
        arr = arr.sum(axis=0)
    return arr.astype(np.float64)


def plot_h9_confusion():
    target = RAW / "E1-segformer_b1-cs-src-s42__bdd_val" / "per_image_confusion.npz"
    assert target.exists(), f"Missing {target}"
    cm = extract_cm(target)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums
    total = cm.sum()
    diag_acc = np.trace(cm) / max(total, 1.0)
    print(f"\nH9 source: {target.as_posix()} | pixels={int(total):,} | diag_acc={diag_acc:.4f}")

    fig, ax = plt.subplots(figsize=(8.4, 7.2))
    im = ax.imshow(cm_norm, cmap="Greys", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(19))
    ax.set_yticks(range(19))
    ax.set_xticklabels(CLASSES, rotation=50, ha="right", fontsize=7.5)
    ax.set_yticklabels(CLASSES, fontsize=7.5)
    for i in range(19):
        for j in range(19):
            val = cm_norm[i, j]
            if val >= 0.05:
                ax.text(j, i, f"{val*100:.0f}", ha="center", va="center",
                        fontsize=6.2, color="white" if val >= 0.55 else "black")
    ax.set_xlabel("Lớp dự đoán (Predicted)")
    ax.set_ylabel("Lớp thực tế (Ground Truth)")
    ax.set_title(f"H9. Ma trận nhầm lẫn chuẩn hóa theo hàng (%)\n({target.parent.name})")
    fig.colorbar(im, ax=ax, fraction=0.042, pad=0.03)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG / f"fig9_confusion_bdd_val.{ext}", dpi=300)
    plt.close(fig)
    print(f"WROTE: {OUT_FIG / 'fig9_confusion_bdd_val.{pdf,png}'}")

    pairs = []
    for i in range(19):
        for j in range(19):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), cm_norm[i, j] * 100.0, CLASSES[i], CLASSES[j]))
    pairs.sort(reverse=True)
    out_csv = OUT_TAB / "T11_top10_confusions_bdd_val.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "gt_class", "pred_class", "pixels", "pct_of_gt_class"])
        for rank, (pix, pct, gt, pr) in enumerate(pairs[:10], 1):
            w.writerow([rank, gt, pr, pix, f"{pct:.2f}"])
    print(f"WROTE: {out_csv}")
    for rank, (pix, pct, gt, pr) in enumerate(pairs[:10], 1):
        print(f"  #{rank:2d} {gt:11s} -> {pr:11s} | {pix:>9,} px | {pct:6.2f}% of {gt}")


if __name__ == "__main__":
    parity_check()
    plot_h7_pareto()
    plot_h9_confusion()
