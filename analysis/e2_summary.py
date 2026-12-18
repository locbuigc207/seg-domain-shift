from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "results" / "master.csv"
OUT_DIR = ROOT / "results" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_rows() -> list[dict[str, str]]:
    with MASTER.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    rows = load_rows()
    e2_rows = [r for r in rows if r["exp"] == "E2" and r["eval_set"] == "cs_val"]
    if not e2_rows:
        print("[SKIP] Không có dữ liệu E2 trong results/master.csv")
        return

    clean: dict[tuple[str, str], float] = {}
    for r in rows:
        if (
            r["exp"] == "E1"
            and r["eval_set"] == "cs_val"
            and r["corruption"] == "none"
            and str(r["severity"]) == "0"
            and r["miou"] != ""
        ):
            clean[(r["model"], r["subset_key"])] = float(r["miou"])

    models = sorted({r["model"] for r in e2_rows})
    if {"segformer_b1", "deeplabv3p_r50"}.issubset(models):
        models = ["segformer_b1", "deeplabv3p_r50"] + [m for m in models if m not in ("segformer_b1", "deeplabv3p_r50")]

    subsets = sorted({r["subset_key"] for r in e2_rows}, key=lambda s: (0 if s == "all" else 1, s))
    corrs = sorted({r["corruption"] for r in e2_rows})
    sevs = sorted({int(r["severity"]) for r in e2_rows})

    idx: dict[tuple[str, str, str, int], float] = {}
    pacc_idx: dict[tuple[str, str, str, int], float] = {}
    for r in e2_rows:
        key = (r["subset_key"], r["model"], r["corruption"], int(r["severity"]))
        idx[key] = float(r["miou"])
        if r.get("pixel_acc"):
            pacc_idx[key] = float(r["pixel_acc"])

    csv_rows: list[dict[str, str]] = []
    md_lines: list[str] = [
        "# Tóm tắt kết quả E2 — Độ bền vững trước nhiễu nhân tạo (`cs_val`, 500 ảnh)",
        "",
    ]

    for sub in subsets:
        md_lines.append(f"## Subset: `{sub}`")
        md_lines.append("")
        m_clean = {m: clean.get((m, sub)) for m in models}
        clean_str = " · ".join(
            f"`{m}` = {m_clean[m]:.4f}" if m_clean[m] is not None else f"`{m}` = —"
            for m in models
        )
        md_lines.append(f"Mốc sạch `E1 cs_val`: {clean_str}")
        md_lines.append("")

        has_pair = len(models) >= 2
        m_a, m_b = (models[0], models[1]) if has_pair else (models[0], models[0])

        # Bảng theo từng loại nhiễu
        hdr = f"| Loại nhiễu | " + " | ".join(f"`{m}` (s1/s3/s5)" for m in models) + " | " + " | ".join(f"TB `{m}`" for m in models)
        sep = "| --- | " + " | ".join("---:" for _ in models) + " | " + " | ".join("---:" for _ in models)
        if has_pair:
            hdr += f" | `Δ ({m_a} − {m_b})`"
            sep += " | ---:"
        md_lines.extend([hdr + " |", sep + " |"])

        corr_means: dict[str, list[float]] = defaultdict(list)
        sev_vals: dict[tuple[str, int], list[float]] = defaultdict(list)

        for corr in corrs:
            parts = [f"| `{corr}`"]
            m_avg: dict[str, float] = {}
            for m in models:
                vs = [idx[(sub, m, corr, s)] for s in sevs if (sub, m, corr, s) in idx]
                if len(vs) == len(sevs):
                    parts.append(" / ".join(f"{v:.4f}" for v in vs))
                else:
                    parts.append("—")
            for m in models:
                vs = [idx[(sub, m, corr, s)] for s in sevs if (sub, m, corr, s) in idx]
                avg = sum(vs) / len(vs) if vs else float("nan")
                m_avg[m] = avg
                corr_means[m].append(avg)
                for s in sevs:
                    if (sub, m, corr, s) in idx:
                        sev_vals[(m, s)].append(idx[(sub, m, corr, s)])
                parts.append(f"{avg:.4f}")
                c0 = m_clean[m]
                csv_rows.append({
                    "subset_key": sub,
                    "group": "corruption",
                    "name": corr,
                    "model": m,
                    "mean_miou": f"{avg:.6f}",
                    "clean_miou": "" if c0 is None else f"{c0:.6f}",
                    "drop_vs_clean": "" if c0 is None else f"{avg - c0:+.6f}",
                    "rpc_pct": "" if (c0 is None or c0 == 0) else f"{(avg / c0) * 100:.2f}",
                })
            if has_pair:
                parts.append(f"{m_avg[m_a] - m_avg[m_b]:+.4f}")
            md_lines.append(" | ".join(parts) + " |")

        # Dòng mPC / rPC tổng hợp
        mpc = {m: sum(corr_means[m]) / len(corr_means[m]) for m in models}
        mpc_parts = ["| **mPC (TB 18 lượt)**"] + ["—"] * len(models) + [f"**{mpc[m]:.4f}**" for m in models]
        if has_pair:
            mpc_parts.append(f"**{mpc[m_a] - mpc[m_b]:+.4f}**")
        md_lines.append(" | ".join(mpc_parts) + " |")

        if all(m_clean[m] for m in models):
            rpc = {m: (mpc[m] / m_clean[m]) * 100.0 for m in models}
            rpc_parts = ["| **rPC (mPC / clean %)**"] + ["—"] * len(models) + [f"**{rpc[m]:.2f}%**" for m in models]
            if has_pair:
                rpc_parts.append(f"**{rpc[m_a] - rpc[m_b]:+.2f} đ%**")
            md_lines.append(" | ".join(rpc_parts) + " |")

        for m in models:
            c0 = m_clean[m]
            csv_rows.append({
                "subset_key": sub,
                "group": "overall_mPC",
                "name": "all_corruptions",
                "model": m,
                "mean_miou": f"{mpc[m]:.6f}",
                "clean_miou": "" if c0 is None else f"{c0:.6f}",
                "drop_vs_clean": "" if c0 is None else f"{mpc[m] - c0:+.6f}",
                "rpc_pct": "" if (c0 is None or c0 == 0) else f"{(mpc[m] / c0) * 100:.2f}",
            })

        # Bảng theo mức severity
        md_lines.extend(["", "| Mức `severity` | " + " | ".join(f"TB `{m}`" for m in models) + (f" | `Δ ({m_a} − {m_b})`" if has_pair else "") + " |",
                         "| --- | " + " | ".join("---:" for _ in models) + (" | ---:" if has_pair else "") + " |"])
        for s in sevs:
            s_avg = {m: sum(sev_vals[(m, s)]) / len(sev_vals[(m, s)]) for m in models}
            line = [f"| `sev={s}`"] + [f"{s_avg[m]:.4f}" for m in models]
            if has_pair:
                line.append(f"{s_avg[m_a] - s_avg[m_b]:+.4f}")
            md_lines.append(" | ".join(line) + " |")
            for m in models:
                c0 = m_clean[m]
                csv_rows.append({
                    "subset_key": sub,
                    "group": "severity",
                    "name": f"sev_{s}",
                    "model": m,
                    "mean_miou": f"{s_avg[m]:.6f}",
                    "clean_miou": "" if c0 is None else f"{c0:.6f}",
                    "drop_vs_clean": "" if c0 is None else f"{s_avg[m] - c0:+.6f}",
                    "rpc_pct": "" if (c0 is None or c0 == 0) else f"{(s_avg[m] / c0) * 100:.2f}",
                })
        md_lines.append("")

    csv_out = OUT_DIR / "T8_e2_summary.csv"
    with csv_out.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["subset_key", "group", "name", "model", "mean_miou", "clean_miou", "drop_vs_clean", "rpc_pct"],
        )
        w.writeheader()
        w.writerows(csv_rows)

    md_out = OUT_DIR / "T8_e2_summary.md"
    md_out.write_text("\n".join(md_lines).rstrip() + "\n", encoding="utf-8", newline="\n")

    print(f"[OK] Đã xuất {csv_out.name} và {md_out.name}")
    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()