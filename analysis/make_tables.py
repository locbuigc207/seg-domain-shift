"""Sinh toàn bộ bảng CSV/MD/LaTeX từ results/master.csv & per_image_confusion.npz (D12, D13, D16, D17)."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.safe_classes import load_raw_index, run as run_safe_classes, write_md_table
from metrics.bootstrap import bootstrap_miou, metrics_from_confusion_np, miou_np, paired_bootstrap_diff


def tex_esc(s: str) -> str:
    return str(s).replace("\\", "\\textbackslash{}").replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")


def save_csv(path: Path, fieldnames: list[str], rows: list[dict]):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def save_tex_table(path: Path, headers: list[str], rows: list[list[str]], align: str | None = None):
    col_spec = align or ("l" + "r" * (len(headers) - 1))
    lines = [
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\hline",
        " & ".join(tex_esc(h) for h in headers) + " \\\\",
        "\\hline",
    ]
    for r in rows:
        lines.append(" & ".join(tex_esc(x) for x in r) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_master(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_aligned_conf(npz_a: Path, npz_b: Path, key: str = "conf"):
    da = np.load(npz_a, allow_pickle=False)
    db = np.load(npz_b, allow_pickle=False)
    na = [str(x) for x in da["names"]]
    nb = [str(x) for x in db["names"]]
    map_a = {s: i for i, s in enumerate(na)}
    map_b = {s: i for i, s in enumerate(nb)}
    common = sorted(set(map_a) & set(map_b))
    if len(common) != len(na) or len(common) != len(nb):
        raise ValueError(f"Lệch tập ảnh giữa {npz_a.parent.name} ({len(na)}) và {npz_b.parent.name} ({len(nb)}); chung={len(common)}")
    ia = [map_a[s] for s in common]
    ib = [map_b[s] for s in common]
    return da[key][ia].astype(np.int64), db[key][ib].astype(np.int64), common


def d13_gate(n: int) -> str:
    if n >= 100:
        return "phân tích (>=100)"
    if n >= 30:
        return "tham khảo + CI (30-99)"
    return "chỉ liệt kê n (<30)"


def fnum(val: str | float | None, nd: int = 4, signed: bool = False) -> str:
    if val is None or val == "":
        return "—"
    v = float(val)
    if not np.isfinite(v):
        return "—"
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def main(n_boot: int = 1000, seed: int = 0):
    master_p = ROOT / "results" / "master.csv"
    raw_dir = ROOT / "results" / "raw"
    meta_dir = ROOT / "data" / "meta"
    out_dir = ROOT / "results" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_master(master_p)
    raw_idx = load_raw_index(raw_dir)

    # Chỉ mục nhanh cho subset=all, corruption=none
    clean_all = {}
    clean_band = {}
    for r in rows:
        if r["corruption"] == "none" and str(r["severity"]) == "0":
            if r["subset_key"] == "all":
                clean_all[(r["run_id"], r["eval_set"])] = r
            elif r["subset_key"] == "boundary_band":
                clean_band[(r["run_id"], r["eval_set"])] = r

    # ------------------------------------------------------------ T1: Bảng kết quả chính (E1/E3/E4)
    run_ids = sorted(
        {rid for (rid, _) in clean_all if rid.startswith(("E1-", "E3-", "E4-"))},
        key=lambda x: (x.split("-")[0], x),
    )
    t1_rows = []
    for rid in run_ids:
        def get_m(ev):
            return clean_all.get((rid, ev), {})
        cs_t, cs_v, bdd_v, bdd_t = get_m("cs_val_tune"), get_m("cs_val"), get_m("bdd_val"), get_m("bdd_val_tune")
        d_m = ""
        if bdd_v.get("miou") and cs_v.get("miou"):
            d_m = f"{float(bdd_v['miou']) - float(cs_v['miou']):+.6f}"
        t1_rows.append({
            "run_id": rid,
            "exp": rid.split("-")[0],
            "cs_val_tune_miou": cs_t.get("miou", ""),
            "cs_val_miou": cs_v.get("miou", ""),
            "cs_val_ci": f"[{fnum(cs_v.get('miou_ci_lo'))}, {fnum(cs_v.get('miou_ci_hi'))}]" if cs_v else "",
            "bdd_val_miou": bdd_v.get("miou", ""),
            "bdd_val_ci": f"[{fnum(bdd_v.get('miou_ci_lo'))}, {fnum(bdd_v.get('miou_ci_hi'))}]" if bdd_v else "",
            "bdd_val_pacc": bdd_v.get("pixel_acc", ""),
            "bdd_val_tune_miou": bdd_t.get("miou", ""),
            "delta_bdd_minus_cs": d_m,
        })
    save_csv(
        out_dir / "T1_main_results.csv",
        ["run_id", "exp", "cs_val_tune_miou", "cs_val_miou", "cs_val_ci", "bdd_val_miou", "bdd_val_ci", "bdd_val_pacc", "bdd_val_tune_miou", "delta_bdd_minus_cs"],
        t1_rows,
    )
    t1_disp = [
        [r["run_id"], fnum(r["cs_val_tune_miou"]), fnum(r["cs_val_miou"]), fnum(r["bdd_val_miou"]), r["bdd_val_ci"], fnum(r["bdd_val_pacc"]), fnum(r["delta_bdd_minus_cs"], signed=True)]
        for r in t1_rows
    ]
    write_md_table(out_dir / "T1_main_results.md", "T1. Kết quả chính E1 / E3 / E4 (subset=all, D12)", ["Run ID", "cs_val_tune", "cs_val", "bdd_val", "bdd_val 95% CI", "bdd pAcc", "Δ (bdd−cs)"], t1_disp)
    save_tex_table(out_dir / "T1_main_results.tex", ["Run ID", "cs_val_tune", "cs_val", "bdd_val", "bdd_val 95% CI", "bdd pAcc", "Δ(bdd-cs)"], t1_disp)

    # ------------------------------------------------------------ T2: Sweep LR W3-01 (T01-T09)
    t2_rows = []
    for (rid, ev), r in sorted(clean_all.items()):
        if rid.startswith("T0") and ev == "cs_val_tune":
            t2_rows.append({
                "run_id": rid,
                "model": r["model"],
                "iters": r["iters"],
                "miou": r["miou"],
                "ci_lo": r["miou_ci_lo"],
                "ci_hi": r["miou_ci_hi"],
                "pixel_acc": r["pixel_acc"],
            })
    save_csv(out_dir / "T2_lr_sweep.csv", ["run_id", "model", "iters", "miou", "ci_lo", "ci_hi", "pixel_acc"], t2_rows)

    # ------------------------------------------------------------ T3: Nhiễu huấn luyện D13 (segformer_b0 3 seed)
    sigma_b0 = {}
    t3_rows = []
    for ev in ("cs_val_tune", "cs_val", "bdd_val"):
        vals = [
            float(clean_all[(f"E1-segformer_b0-cs-src-s{sd}", ev)]["miou"])
            for sd in (42, 43, 44)
            if (f"E1-segformer_b0-cs-src-s{sd}", ev) in clean_all
        ]
        if len(vals) >= 2:
            mean_v, std_v, spread_v = float(np.mean(vals)), float(np.std(vals, ddof=1)), float(max(vals) - min(vals))
            sigma_b0[ev] = std_v
            t3_rows.append({
                "model": "segformer_b0",
                "eval_set": ev,
                "n_seeds": len(vals),
                "mean_miou": f"{mean_v:.6f}",
                "std_ddof1": f"{std_v:.6f}",
                "spread": f"{spread_v:.6f}",
                "values": ";".join(f"{v:.6f}" for v in vals),
            })
    save_csv(out_dir / "T3_d13_noise.csv", ["model", "eval_set", "n_seeds", "mean_miou", "std_ddof1", "spread", "values"], t3_rows)

    # ------------------------------------------------------------ T4: Gap closed D16 & hai chiều CS<->BDD
    t4_rows = []
    for m_name in ("deeplabv3p_r50", "segformer_b1"):
        e1_bdd = clean_all.get((f"E1-{m_name}-cs-src-s42", "bdd_val"))
        e1_cs = clean_all.get((f"E1-{m_name}-cs-src-s42", "cs_val"))
        e3_bdd = clean_all.get((f"E3-{m_name}-bdd-orc-s42", "bdd_val"))
        e3_cs = clean_all.get((f"E3-{m_name}-bdd-orc-s42", "cs_val"))
        if not (e1_bdd and e3_bdd):
            continue
        m_src, m_orc = float(e1_bdd["miou"]), float(e3_bdd["miou"])
        denom = m_orc - m_src
        row = {
            "model": m_name,
            "e1_cs_val": e1_cs["miou"] if e1_cs else "",
            "e1_bdd_val": f"{m_src:.6f}",
            "e3_bdd_val": f"{m_orc:.6f}",
            "oracle_gap_e3_minus_e1": f"{denom:.6f}",
            "e3_cs_val": e3_cs["miou"] if e3_cs else "",
            "drop_cs_to_bdd": f"{m_src - float(e1_cs['miou']):+.6f}" if e1_cs else "",
            "drop_bdd_to_cs": f"{float(e3_cs['miou']) - m_orc:+.6f}" if e3_cs else "",
        }
        for method in ("ctrl", "cbst", "cbst_fda", "cbst_saug", "p1"):
            e4_bdd = clean_all.get((f"E4-{m_name}-cs2bdd-{method}-s42", "bdd_val"))
            if e4_bdd:
                m_da = float(e4_bdd["miou"])
                gc = f"{(m_da - m_src) / denom * 100.0:.2f}" if denom >= 0.01 else "n/a"
                row[f"e4_{method}_bdd_val"] = f"{m_da:.6f}"
                row[f"gap_closed_{method}_pct"] = gc
            else:
                row[f"e4_{method}_bdd_val"] = ""
                row[f"gap_closed_{method}_pct"] = ""
        t4_rows.append(row)
    t4_cols = [
        "model",
        "e1_cs_val",
        "e1_bdd_val",
        "e3_bdd_val",
        "oracle_gap_e3_minus_e1",
        "e3_cs_val",
        "drop_cs_to_bdd",
        "drop_bdd_to_cs",
        "e4_ctrl_bdd_val",
        "gap_closed_ctrl_pct",
        "e4_cbst_bdd_val",
        "gap_closed_cbst_pct",
        "e4_cbst_fda_bdd_val",
        "gap_closed_cbst_fda_pct",
        "e4_cbst_saug_bdd_val",
        "gap_closed_cbst_saug_pct",
        "e4_p1_bdd_val",
        "gap_closed_p1_pct",
    ]
    save_csv(out_dir / "T4_gap_closed_d16.csv", t4_cols, t4_rows)
    write_md_table(
        out_dir / "T4_gap_closed_d16.md",
        "T4. Dịch chuyển hai chiều & mẫu số Gap closed (D16)",
        ["Model", "E1 cs_val", "E1 bdd_val", "E3 bdd_val", "Mẫu số E3−E1", "E3 cs_val", "Δ CS→BDD", "Δ BDD→CS", "E4 p1", "Gap closed p1 (%)"],
        [[r["model"], fnum(r["e1_cs_val"]), fnum(r["e1_bdd_val"]), fnum(r["e3_bdd_val"]), fnum(r["oracle_gap_e3_minus_e1"]), fnum(r["e3_cs_val"]), fnum(r["drop_cs_to_bdd"], signed=True), fnum(r["drop_bdd_to_cs"], signed=True), fnum(r["e4_p1_bdd_val"]), r["gap_closed_p1_pct"] or "—"] for r in t4_rows],
    )

    # ------------------------------------------------------------ T5: Paired bootstrap D13
    comparisons = [
        ("E1-deeplabv3p_r50-cs-src-s42", "E1-unet_r34-cs-src-s42", "cs_val_tune", "conf", "D15 chọn CNN đại diện"),
        ("E1-segformer_b1-cs-src-s42", "E1-deeplabv3p_r50-cs-src-s42", "cs_val", "conf", "E1 in-domain SegB1 vs DLv3+"),
        ("E1-segformer_b1-cs-src-s42", "E1-deeplabv3p_r50-cs-src-s42", "bdd_val", "conf", "E1 zero-shot SegB1 vs DLv3+"),
        ("E1-segformer_b1-cs-src-s42", "E1-unet_r34-cs-src-s42", "bdd_val", "conf", "E1 zero-shot SegB1 vs UNet"),
        ("E1-unet_r34-cs-src-s42", "E1-deeplabv3p_r50-cs-src-s42", "bdd_val", "conf", "E1 zero-shot UNet vs DLv3+"),
        ("E3-segformer_b1-bdd-orc-s42", "E3-deeplabv3p_r50-bdd-orc-s42", "bdd_val", "conf", "E3 Oracle SegB1 vs DLv3+"),
        ("E3-segformer_b1-bdd-orc-s42", "E3-deeplabv3p_r50-bdd-orc-s42", "cs_val", "conf", "E3 reverse BDD->CS SegB1 vs DLv3+"),
        ("E3-deeplabv3p_r50-bdd-orc-s42", "E1-deeplabv3p_r50-cs-src-s42", "bdd_val", "conf", "Oracle gain DLv3+"),
        ("E3-segformer_b1-bdd-orc-s42", "E1-segformer_b1-cs-src-s42", "bdd_val", "conf", "Oracle gain SegB1"),
        ("E1-segformer_b1-cs-src-s42", "E1-deeplabv3p_r50-cs-src-s42", "bdd_val", "conf_band", "Dải biên 4px E1 SegB1 vs DLv3+"),
        ("E3-segformer_b1-bdd-orc-s42", "E3-deeplabv3p_r50-bdd-orc-s42", "bdd_val", "conf_band", "Dải biên 4px E3 SegB1 vs DLv3+"),
    ]
    for m_name in ("deeplabv3p_r50", "segformer_b1"):
        comparisons.extend([
            (f"E4-{m_name}-cs2bdd-p1-s42", f"E1-{m_name}-cs-src-s42", "bdd_val", "conf", f"E4 p1 vs E1 ({m_name})"),
            (f"E4-{m_name}-cs2bdd-p1-s42", f"E4-{m_name}-cs2bdd-ctrl-s42", "bdd_val", "conf", f"E4 p1 vs ctrl ({m_name})"),
            (f"E4-{m_name}-cs2bdd-p1-s42", f"E4-{m_name}-cs2bdd-cbst-s42", "bdd_val", "conf", f"E4 p1 vs cbst ({m_name})"),
            (f"E4-{m_name}-cs2bdd-cbst-s42", f"E4-{m_name}-cs2bdd-ctrl-s42", "bdd_val", "conf", f"E4 cbst vs ctrl ({m_name})"),
            (f"E4-{m_name}-cs2bdd-cbst_fda-s42", f"E4-{m_name}-cs2bdd-cbst-s42", "bdd_val", "conf", f"E4 cbst_fda vs cbst ({m_name})"),
            (f"E4-{m_name}-cs2bdd-cbst_saug-s42", f"E4-{m_name}-cs2bdd-cbst-s42", "bdd_val", "conf", f"E4 cbst_saug vs cbst ({m_name})"),
            (f"E4-{m_name}-cs2bdd-p1-s42", f"E4-{m_name}-cs2bdd-cbst_fda-s42", "bdd_val", "conf", f"E4 p1 vs cbst_fda ({m_name})"),
            (f"E4-{m_name}-cs2bdd-p1-s42", f"E4-{m_name}-cs2bdd-cbst_saug-s42", "bdd_val", "conf", f"E4 p1 vs cbst_saug ({m_name})"),
            (f"E4-{m_name}-cs2bdd-cbst_fda-s42", f"E4-{m_name}-cs2bdd-cbst_saug-s42", "bdd_val", "conf", f"E4 cbst_fda vs cbst_saug ({m_name})"),
            (f"E4-{m_name}-cs2bdd-cbst-s42", f"E1-{m_name}-cs-src-s42", "cs_val", "conf", f"E4 cbst vs E1 cs_val ({m_name})"),
            (f"E4-{m_name}-cs2bdd-cbst_fda-s42", f"E1-{m_name}-cs-src-s42", "cs_val", "conf", f"E4 cbst_fda vs E1 cs_val ({m_name})"),
            (f"E4-{m_name}-cs2bdd-cbst_saug-s42", f"E1-{m_name}-cs-src-s42", "cs_val", "conf", f"E4 cbst_saug vs E1 cs_val ({m_name})"),
            (f"E4-{m_name}-cs2bdd-ctrl-s42", f"E1-{m_name}-cs-src-s42", "bdd_val", "conf", f"E4 ctrl vs E1 ({m_name})"),
        ])
    comparisons.extend([
        ("E4-segformer_b1-cs2bdd-p1-s42", "E4-deeplabv3p_r50-cs2bdd-p1-s42", "bdd_val", "conf", "E4 p1 SegB1 vs DLv3+"),
        ("E4-segformer_b1-cs2bdd-p1-s42", "E4-deeplabv3p_r50-cs2bdd-p1-s42", "bdd_val", "conf_band", "Dải biên 4px E4 p1 SegB1 vs DLv3+"),
        ("E4-deeplabv3p_r50-cs2bdd-p1-s42", "E3-deeplabv3p_r50-bdd-orc-s42", "bdd_val", "conf", "E4 p1 vs E3 Oracle (deeplabv3p_r50)"),
        ("E4-segformer_b1-cs2bdd-p1-s42", "E3-segformer_b1-bdd-orc-s42", "bdd_val", "conf", "E4 p1 vs E3 Oracle (segformer_b1)"),
        ("E4-deeplabv3p_r50-cs2bdd-p1-s42", "E1-deeplabv3p_r50-cs-src-s42", "cs_val", "conf", "E4 p1 vs E1 cs_val (deeplabv3p_r50)"),
        ("E4-segformer_b1-cs2bdd-p1-s42", "E1-segformer_b1-cs-src-s42", "cs_val", "conf", "E4 p1 vs E1 cs_val (segformer_b1)"),
        ("E4-segformer_b1-cs2bdd-cbst-s42", "E4-deeplabv3p_r50-cs2bdd-cbst-s42", "bdd_val", "conf", "E4 cbst SegB1 vs DLv3+"),
        ("E4-segformer_b1-cs2bdd-cbst-s42", "E4-deeplabv3p_r50-cs2bdd-cbst-s42", "bdd_val", "conf_band", "Dải biên 4px E4 cbst SegB1 vs DLv3+"),
        ("E4-segformer_b1-cs2bdd-cbst_fda-s42", "E4-deeplabv3p_r50-cs2bdd-cbst_fda-s42", "bdd_val", "conf", "E4 cbst_fda SegB1 vs DLv3+"),
        ("E4-segformer_b1-cs2bdd-cbst_fda-s42", "E4-deeplabv3p_r50-cs2bdd-cbst_fda-s42", "bdd_val", "conf_band", "Dải biên 4px E4 cbst_fda SegB1 vs DLv3+"),
        ("E4-segformer_b1-cs2bdd-cbst_saug-s42", "E4-deeplabv3p_r50-cs2bdd-cbst_saug-s42", "bdd_val", "conf", "E4 cbst_saug SegB1 vs DLv3+"),
        ("E4-segformer_b1-cs2bdd-cbst_saug-s42", "E4-{m}-cs2bdd-cbst_saug-s42".replace("{m}", "deeplabv3p_r50"), "bdd_val", "conf_band", "Dải biên 4px E4 cbst_saug SegB1 vs DLv3+"),
    ])

    t5_rows = []
    for ra, rb, ev, key, note in comparisons:
        pa, pb = raw_idx.get((ra, ev, "none", 0)), raw_idx.get((rb, ev, "none", 0))
        if pa is None or pb is None:
            continue
        ca, cb, common = load_aligned_conf(pa, pb, key=key)
        ma, _, _ = miou_np(ca.sum(0))
        mb, _, _ = miou_np(cb.sum(0))
        diff = ma - mb
        lo, hi = paired_bootstrap_diff(ca, cb, n_boot=n_boot, seed=seed)
        ci_ok = (lo > 0.0) or (hi < 0.0)
        sig_ref = sigma_b0.get(ev, float("nan"))
        exceeds_noise = abs(diff) > sig_ref if np.isfinite(sig_ref) else ""
        if ci_ok and (exceeds_noise is True or exceeds_noise == ""):
            verdict = "có ý nghĩa"
        elif ci_ok:
            verdict = "CI≠0 nhưng <= σ_b0"
        else:
            verdict = "chưa phân biệt được"
        t5_rows.append({
            "note": note,
            "run_a": ra,
            "run_b": rb,
            "eval_set": ev,
            "region": key,
            "n_images": len(common),
            "miou_a": f"{ma:.6f}",
            "miou_b": f"{mb:.6f}",
            "diff_a_minus_b": f"{diff:+.6f}",
            "ci_lo": f"{lo:+.6f}",
            "ci_hi": f"{hi:+.6f}",
            "sigma_b0_ref": f"{sig_ref:.6f}" if np.isfinite(sig_ref) else "",
            "exceeds_sigma_b0": str(exceeds_noise),
            "verdict_d13": verdict,
        })
    save_csv(
        out_dir / "T5_paired_bootstrap_d13.csv",
        ["note", "run_a", "run_b", "eval_set", "region", "n_images", "miou_a", "miou_b", "diff_a_minus_b", "ci_lo", "ci_hi", "sigma_b0_ref", "exceeds_sigma_b0", "verdict_d13"],
        t5_rows,
    )
    write_md_table(
        out_dir / "T5_paired_bootstrap_d13.md",
        f"T5. Kiểm định paired bootstrap (B={n_boot}, seed={seed}, D13)",
        ["So sánh", "Tập", "Vùng", "Δ (A−B)", "95% CI", "σ_b0", "Kết luận D13"],
        [[r["note"], r["eval_set"], r["region"], fnum(r["diff_a_minus_b"], signed=True), f"[{float(r['ci_lo']):+.4f}, {float(r['ci_hi']):+.4f}]", fnum(r["sigma_b0_ref"]), r["verdict_d13"]] for r in t5_rows],
    )

    # ------------------------------------------------------------ T6: Điều kiện BDD (gốc + proxy L*)
    t6_rows = []
    attr_files = [("bdd_val", meta_dir / "bdd_attr_val.csv"), ("bdd_val_tune", meta_dir / "bdd_attr_train.csv")]
    attr_summary = {}
    for ev, ap in attr_files:
        if not ap.exists():
            continue
        with ap.open("r", encoding="utf-8-sig", newline="") as f:
            amap = {Path(r["image_id"]).stem: r for r in csv.DictReader(f) if r.get("image_id")}
        rep_runs = [
            "E1-deeplabv3p_r50-cs-src-s42",
            "E1-segformer_b1-cs-src-s42",
            "E3-deeplabv3p_r50-bdd-orc-s42",
            "E3-segformer_b1-bdd-orc-s42",
        ]
        for rid, r_ev, corr, sev in sorted(raw_idx.keys()):
            if rid.startswith("E4-") and r_ev == ev and corr == "none" and sev == 0 and rid not in rep_runs:
                rep_runs.append(rid)

        for rid in rep_runs:
            npz_p = raw_idx.get((rid, ev, "none", 0))
            if npz_p is None:
                continue
            d = np.load(npz_p, allow_pickle=False)
            names = [str(x) for x in d["names"]]
            conf = d["conf"].astype(np.int64)
            if ev not in attr_summary:
                matched_n = sum(1 for s in names if str(amap.get(s, {}).get("matched", "0")).strip() == "1")
                attr_summary[ev] = {"n": len(names), "matched": matched_n, "cols": {}}
                for col in ("weather", "timeofday", "timeofday_proxy", "timeofday_effective"):
                    cnt = {}
                    for s in names:
                        v = (amap.get(s, {}).get(col) or "unknown").strip()
                        cnt[v] = cnt.get(v, 0) + 1
                    attr_summary[ev]["cols"][col] = cnt

            for col in ("weather", "timeofday", "timeofday_proxy", "timeofday_effective"):
                vals_list = [(amap.get(s, {}).get(col) or "unknown").strip() for s in names]
                for val in sorted(set(vals_list)):
                    idxs = [i for i, v in enumerate(vals_list) if v == val]
                    sub = conf[idxs]
                    m_iou, _, n_pres, p_acc, m_acc = metrics_from_confusion_np(sub.sum(0))
                    ci_lo, ci_hi = bootstrap_miou(sub, n_boot=n_boot, seed=seed)
                    t6_rows.append({
                        "eval_set": ev,
                        "run_id": rid,
                        "attr_key": col,
                        "attr_value": val,
                        "n_images": len(idxs),
                        "d13_status": d13_gate(len(idxs)),
                        "n_classes_present": n_pres,
                        "miou": f"{m_iou:.6f}" if np.isfinite(m_iou) else "",
                        "ci_lo": f"{ci_lo:.6f}" if np.isfinite(ci_lo) else "",
                        "ci_hi": f"{ci_hi:.6f}" if np.isfinite(ci_hi) else "",
                        "pixel_acc": f"{p_acc:.6f}" if np.isfinite(p_acc) else "",
                    })
    save_csv(
        out_dir / "T6_bdd_conditions.csv",
        ["eval_set", "run_id", "attr_key", "attr_value", "n_images", "d13_status", "n_classes_present", "miou", "ci_lo", "ci_hi", "pixel_acc"],
        t6_rows,
    )
    t6_md = [
        [r["run_id"], r["attr_value"], str(r["n_images"]), r["d13_status"], fnum(r["miou"]), f"[{fnum(r['ci_lo'])}, {fnum(r['ci_hi'])}]"]
        for r in t6_rows
        if r["eval_set"] == "bdd_val" and r["attr_key"] == "timeofday_proxy"
    ]
    write_md_table(
        out_dir / "T6_bdd_proxy_bdd_val.md",
        "T6. Kết quả trên bdd_val theo timeofday_proxy (độ sáng L*, n=998)",
        ["Run ID", "Nhóm proxy", "n ảnh", "Quy tắc D13", "mIoU", "95% CI"],
        t6_md,
    )

    # ------------------------------------------------------------ T7: Biên 4px vs toàn ảnh
    t7_rows = []
    for (rid, ev), r_all in sorted(clean_all.items()):
        if not rid.startswith(("E1-", "E3-", "E4-")):
            continue
        r_b = clean_band.get((rid, ev))
        if r_b is None:
            continue
        ma, mb = float(r_all["miou"]), float(r_b["miou"])
        t7_rows.append({
            "run_id": rid,
            "eval_set": ev,
            "miou_all": f"{ma:.6f}",
            "miou_band_4px": f"{mb:.6f}",
            "delta_band_minus_all": f"{mb - ma:+.6f}",
            "pacc_all": r_all["pixel_acc"],
            "pacc_band_4px": r_b["pixel_acc"],
        })
    save_csv(out_dir / "T7_boundary_band.csv", ["run_id", "eval_set", "miou_all", "miou_band_4px", "delta_band_minus_all", "pacc_all", "pacc_band_4px"], t7_rows)

    # ------------------------------------------------------------ T8: E2 Corruptions (tự động xuất khi có E2)
    t8_rows = [r for r in rows if r["exp"] == "E2" and r["subset_key"] == "all"]
    if t8_rows:
        save_csv(
            out_dir / "T8_e2_corruptions.csv",
            ["run_id", "model", "eval_set", "corruption", "severity", "miou", "miou_ci_lo", "miou_ci_hi", "pixel_acc"],
            [{k: r[k] for k in ("run_id", "model", "eval_set", "corruption", "severity", "miou", "miou_ci_lo", "miou_ci_hi", "pixel_acc")} for r in t8_rows],
        )

    # Gọi thêm safe_classes
    run_safe_classes(raw_dir=raw_dir, out_dir=out_dir, n_boot=n_boot, seed=seed)

    # In tóm tắt để kiểm tra nhanh
    print("\n=== TÓM TẮT PHÂN BỐ THUỘC TÍNH bdd_attr ===")
    for ev, info in attr_summary.items():
        print(f"  {ev}: matched={info['matched']}/{info['n']}")
        for col, cnt in info["cols"].items():
            print(f"    {col}: {dict(sorted(cnt.items()))}")

    print("\n=== TÓM TẮT T4: GAP CLOSED & HAI CHIỀU (D16) ===")
    for r in t4_rows:
        print(f"  {r['model']:<15} | E1 bdd={fnum(r['e1_bdd_val'])} | E3 bdd={fnum(r['e3_bdd_val'])} | mẫu số={fnum(r['oracle_gap_e3_minus_e1'])} | CS→BDD={fnum(r['drop_cs_to_bdd'])} | BDD→CS={fnum(r['drop_bdd_to_cs'])}")

    print("\n=== TÓM TẮT T5: PAIRED BOOTSTRAP D13 ===")
    for r in t5_rows:
        print(f"  {r['note']:<35} | Δ={float(r['diff_a_minus_b']):+.4f} [{float(r['ci_lo']):+.4f}, {float(r['ci_hi']):+.4f}] | σ_b0={fnum(r['sigma_b0_ref'])} | {r['verdict_d13']}")

    print("\n=== TÓM TẮT T6: bdd_val theo timeofday_proxy ===")
    for r in t6_md:
        print(f"  {r[0]:<32} | {r[1]:<15} | n={r[2]:>3} | mIoU={r[4]} {r[5]} | {r[3]}")

    print(f"\n[OK] Đã xuất toàn bộ bảng vào {out_dir}")


if __name__ == "__main__":
    main()
