"""Sinh biểu đồ vector PDF (+ PNG preview) nền trắng từ results/master.csv & tables/*.csv (D17)."""
import csv
import sys
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit(f"Thiếu matplotlib trong môi trường: {exc}")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.label_mapping import CLASS_NAMES

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

COLORS = {
    "cs_in": "#0072B2",
    "cs2bdd": "#D55E00",
    "orc_bdd": "#009E73",
    "bdd2cs": "#56B4E9",
    "e4_p1": "#CC79A7",
    "e4_ctrl": "#999999",
}


def load_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_fig(fig, out_dir: Path, name: str):
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] {name}.pdf / .png")


def fig1_domain_gap(clean_all: dict, out_dir: Path):
    models = ["deeplabv3p_mnv2", "unet_r34", "segformer_b0", "deeplabv3p_r50", "segformer_b1"]
    present = [m for m in models if (f"E1-{m}-cs-src-s42", "bdd_val") in clean_all]
    if not present:
        return
    x = np.arange(len(present))
    series = [
        ("E1 cs_val (nội miền CS)", lambda m: (f"E1-{m}-cs-src-s42", "cs_val"), COLORS["cs_in"]),
        ("E1 bdd_val (CS→BDD)", lambda m: (f"E1-{m}-cs-src-s42", "bdd_val"), COLORS["cs2bdd"]),
        ("E3 bdd_val (Oracle BDD)", lambda m: (f"E3-{m}-bdd-orc-s42", "bdd_val"), COLORS["orc_bdd"]),
        ("E3 cs_val (BDD→CS)", lambda m: (f"E3-{m}-bdd-orc-s42", "cs_val"), COLORS["bdd2cs"]),
    ]
    if any((f"E4-{m}-cs2bdd-p1-s42", "bdd_val") in clean_all for m in present):
        series.append(("E4-p1 bdd_val (UDA)", lambda m: (f"E4-{m}-cs2bdd-p1-s42", "bdd_val"), COLORS["e4_p1"]))

    w = 0.78 / len(series)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for i, (label, key_fn, col) in enumerate(series):
        vals, lo_e, hi_e = [], [], []
        for m in present:
            r = clean_all.get(key_fn(m))
            if r and r.get("miou"):
                v = float(r["miou"])
                lo = float(r["miou_ci_lo"]) if r.get("miou_ci_lo") else v
                hi = float(r["miou_ci_hi"]) if r.get("miou_ci_hi") else v
                vals.append(v); lo_e.append(max(0.0, v - lo)); hi_e.append(max(0.0, hi - v))
            else:
                vals.append(np.nan); lo_e.append(0.0); hi_e.append(0.0)
        offset = (i - (len(series) - 1) / 2.0) * w
        bars = ax.bar(x + offset, [0 if np.isnan(v) else v for v in vals], w * 0.92,
                      color=col, label=label, edgecolor="white", linewidth=0.5)
        for bx, v, le, he in zip(bars, vals, lo_e, hi_e):
            if np.isnan(v):
                bx.set_alpha(0.0)
            else:
                ax.errorbar(bx.get_x() + bx.get_width() / 2.0, v, yerr=[[le], [he]],
                            fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.5)
                ax.text(bx.get_x() + bx.get_width() / 2.0, v + he + 0.012, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(present)
    ax.set_ylabel("mIoU (D12, GT > 0)")
    ax.set_ylim(0, 0.88)
    ax.set_title("Hiệu năng nội miền, dịch chuyển CS⇄BDD và trần Oracle (95% CI bootstrap)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=min(len(series), 4), frameon=False)
    ax.set_axisbelow(True)
    save_fig(fig, out_dir, "fig1_domain_gap_main")


def fig2_per_class_bdd(clean_all: dict, out_dir: Path):
    items = [
        ("E1 DLv3+-R50", ("E1-deeplabv3p_r50-cs-src-s42", "bdd_val"), "#E69F00"),
        ("E1 SegFormer-B1", ("E1-segformer_b1-cs-src-s42", "bdd_val"), "#D55E00"),
        ("E3 DLv3+-R50 (Orc)", ("E3-deeplabv3p_r50-bdd-orc-s42", "bdd_val"), "#56B4E9"),
        ("E3 SegFormer-B1 (Orc)", ("E3-segformer_b1-bdd-orc-s42", "bdd_val"), "#009E73"),
    ]
    active = [(lbl, clean_all[k], col) for lbl, k, col in items if k in clean_all]
    if not active:
        return
    x = np.arange(19)
    w = 0.82 / len(active)
    fig, ax = plt.subplots(figsize=(12.8, 4.9))
    for i, (lbl, r, col) in enumerate(active):
        vals = [float(r[f"iou_{c:02d}"]) if r[f"iou_{c:02d}"] else 0.0 for c in range(19)]
        offset = (i - (len(active) - 1) / 2.0) * w
        ax.bar(x + offset, vals, w * 0.94, label=lbl, color=col, edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES, rotation=38, ha="right")
    ax.set_ylabel("IoU theo lớp trên bdd_val")
    ax.set_ylim(0, 1.03)
    ax.set_title("So sánh IoU 19 lớp trên bdd_val: Zero-shot E1 vs Oracle E3")
    ax.legend(loc="upper right", ncol=2, frameon=True, facecolor="white")
    ax.set_axisbelow(True)
    save_fig(fig, out_dir, "fig2_per_class_iou_bdd")


def fig3_boundary_vs_all(out_dir: Path, tables_dir: Path):
    rows = [r for r in load_csv(tables_dir / "T7_boundary_band.csv")
            if r["eval_set"] == "bdd_val" and r["run_id"].startswith(("E1-", "E3-", "E4-"))]
    if not rows:
        return
    labels = [r["run_id"].replace("-s42", "") for r in rows]
    v_all = [float(r["miou_all"]) for r in rows]
    v_band = [float(r["miou_band_4px"]) for r in rows]
    y = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9.2, max(4.2, 0.48 * len(labels))))
    ax.barh(y + 0.18, v_all, height=0.34, color=COLORS["cs_in"], label="Toàn ảnh (all)")
    ax.barh(y - 0.18, v_band, height=0.34, color=COLORS["cs2bdd"], label="Dải biên 4px")
    for yi, a, b in zip(y, v_all, v_band):
        ax.text(a + 0.008, yi + 0.18, f"{a:.3f}", va="center", fontsize=7.5)
        ax.text(b + 0.008, yi - 0.18, f"{b:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("mIoU trên bdd_val")
    ax.set_xlim(0, max(v_all) + 0.09)
    ax.set_title("Chất lượng toàn ảnh so với dải biên 4px trên bdd_val (D17)")
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.set_axisbelow(True)
    save_fig(fig, out_dir, "fig3_boundary_vs_all_bdd")


def fig4_bdd_proxy(out_dir: Path, tables_dir: Path):
    rows = [r for r in load_csv(tables_dir / "T6_bdd_conditions.csv")
            if r["eval_set"] == "bdd_val" and r["attr_key"] == "timeofday_proxy"]
    if not rows:
        return
    groups = sorted({r["attr_value"] for r in rows})
    runs = sorted({r["run_id"] for r in rows})
    if len(groups) < 2:
        return
    by_key = {(r["run_id"], r["attr_value"]): r for r in rows}
    x = np.arange(len(groups))
    w = 0.78 / len(runs)
    palette = ["#D55E00", "#E69F00", "#009E73", "#0072B2", "#CC79A7", "#999999"]
    fig, ax = plt.subplots(figsize=(9.0, 4.7))
    for i, rid in enumerate(runs):
        vals, lo_e, hi_e = [], [], []
        for g in groups:
            r = by_key.get((rid, g))
            if r and r["miou"]:
                v = float(r["miou"])
                lo = float(r["ci_lo"]) if r["ci_lo"] else v
                hi = float(r["ci_hi"]) if r["ci_hi"] else v
                vals.append(v); lo_e.append(max(0.0, v - lo)); hi_e.append(max(0.0, hi - v))
            else:
                vals.append(0.0); lo_e.append(0.0); hi_e.append(0.0)
        offset = (i - (len(runs) - 1) / 2.0) * w
        bars = ax.bar(x + offset, vals, w * 0.92, label=rid.replace("-s42", ""), color=palette[i % len(palette)])
        for bx, v, le, he in zip(bars, vals, lo_e, hi_e):
            ax.errorbar(bx.get_x() + bx.get_width() / 2.0, v, yerr=[[le], [he]],
                        fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.5)
    g_labels = []
    for g in groups:
        n_val = by_key[(runs[0], g)]["n_images"]
        g_labels.append(f"{g}\n(n={n_val})")
    ax.set_xticks(x)
    ax.set_xticklabels(g_labels)
    ax.set_ylabel("mIoU trên bdd_val (95% CI)")
    ax.set_ylim(0, 0.78)
    ax.set_title("Hiệu năng trên bdd_val theo nhóm độ sáng L* (timeofday_proxy)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    ax.set_axisbelow(True)
    save_fig(fig, out_dir, "fig4_bdd_proxy_conditions")


def fig5_lr_sweep(out_dir: Path, tables_dir: Path):
    rows = load_csv(tables_dir / "T2_lr_sweep.csv")
    if not rows:
        return
    models = [("deeplabv3p_r50", ["T01", "T02", "T03"]), ("unet_r34", ["T04", "T05", "T06"]), ("segformer_b1", ["T07", "T08", "T09"])]
    by_pref = {r["run_id"][:3]: r for r in rows}
    mults = ["×0.5", "×1.0", "×2.0"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for m_name, prefs in models:
        xs, ys, lo_e, hi_e = [], [], [], []
        for idx_m, pf in enumerate(prefs):
            if pf in by_pref:
                r = by_pref[pf]
                v = float(r["miou"])
                xs.append(idx_m); ys.append(v)
                lo_e.append(max(0.0, v - float(r["ci_lo"])))
                hi_e.append(max(0.0, float(r["ci_hi"]) - v))
        if ys:
            ax.errorbar(xs, ys, yerr=[lo_e, hi_e], marker="o", linewidth=1.8, capsize=4, label=m_name)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(mults)
    ax.set_xlabel("Hệ số LR so với mốc D7")
    ax.set_ylabel("mIoU trên cs_val_tune (4.000 iter)")
    ax.set_title("Mini-sweep LR W3-01 (T01–T09, chọn trên cs_val_tune)")
    ax.legend(frameon=True, facecolor="white")
    ax.set_axisbelow(True)
    save_fig(fig, out_dir, "fig5_lr_sweep_w301")


def fig6_e2_corruptions(clean_all: dict, tables_dir: Path, out_dir: Path):
    rows = load_csv(tables_dir / "T8_e2_corruptions.csv")
    if not rows:
        print("[SKIP] fig6_e2_corruptions (chưa có kết quả E2)")
        return
    corrs = sorted({r["corruption"] for r in rows})
    models = sorted({r["model"] for r in rows})
    n_c = len(corrs)
    cols = min(3, n_c)
    nrows = int(np.ceil(n_c / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(4.2 * cols, 3.5 * nrows), sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, corr in zip(axes_flat, corrs):
        for m in models:
            base = clean_all.get((f"E1-{m}-cs-src-s42", "cs_val"))
            pts = [(0, float(base["miou"]))] if base and base.get("miou") else []
            for r in rows:
                if r["corruption"] == corr and r["model"] == m:
                    pts.append((int(r["severity"]), float(r["miou"])))
            pts.sort()
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", linewidth=1.7, label=m)
        ax.set_title(corr)
        ax.set_xticks([0, 1, 3, 5])
        ax.set_xlabel("Severity")
        ax.set_axisbelow(True)
    for ax in axes_flat[n_c:]:
        ax.axis("off")
    axes_flat[0].set_ylabel("mIoU trên cs_val")
    axes_flat[0].legend(frameon=True, facecolor="white", fontsize=8.0)
    fig.suptitle("Độ bền vững trước nhiễu nhân tạo E2 (cs_val)", y=1.02)
    save_fig(fig, out_dir, "fig6_e2_corruptions")


def main():
    master_p = ROOT / "results" / "master.csv"
    tables_dir = ROOT / "results" / "tables"
    out_dir = ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_all = {
        (r["run_id"], r["eval_set"]): r
        for r in load_csv(master_p)
        if r["subset_key"] == "all" and r["corruption"] == "none" and str(r["severity"]) == "0"
    }
    fig1_domain_gap(clean_all, out_dir)
    fig2_per_class_bdd(clean_all, out_dir)
    fig3_boundary_vs_all(out_dir, tables_dir)
    fig4_bdd_proxy(out_dir, tables_dir)
    fig5_lr_sweep(out_dir, tables_dir)
    fig6_e2_corruptions(clean_all, tables_dir, out_dir)
    print(f"[OK] Đã xuất biểu đồ vào {out_dir}")


if __name__ == "__main__":
    main()
