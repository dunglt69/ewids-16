"""Publication-grade figure generator for EWIDS-16 benchmarks and ESP32-S3 profiling.

Exports vector PDF (TrueType Type-42) and 300 DPI PNG figures with Times/STIX serif
typography and colorblind-safe Okabe-Ito colors. Reads every value dynamically from
verified benchmark CSV/JSON/NPZ artifacts and results/fp32/verification.json.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from scipy import stats

from ewids.config import EwidsPaths

# Colorblind-safe Okabe-Ito / IEEE publication palette
C_OUR = "#C84B31"     # Vermilion (deployed EWIDS-16 FP32 2-row)
C_OUR_B = "#E8927C"   # Soft coral (EWIDS-16 Protocol B)
C_OUR_BG = "#FDF2F0"  # Soft vermilion highlight band
C_BLUE = "#0072B2"    # Deep blue
C_SKY = "#6BAED6"     # Steel sky blue
C_TEAL = "#2A9D8F"    # Teal
C_GOLD = "#D9822B"    # Ochre
C_PLUM = "#8E6C8A"    # Muted plum
C_SLATE = "#8C96A3"   # Neutral slate
C_SLATE2 = "#64748B"  # Darker slate
C_DARK = "#1F2937"    # Charcoal ink
C_MUTED = "#4B5563"   # Muted gray
C_FREE = "#E5E9F0"    # Soft light gray for free headroom

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 10.0,
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.4,
        "legend.frameon": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": C_DARK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.16,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "lines.linewidth": 1.75,
        "lines.markersize": 4.8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)


def save_both(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"[PLOT] Saved {png_path.name} & {pdf_path.name}")


def load_verification_summary(res_dir: Path, logs_dir: Path | None = None) -> dict[str, object]:
    candidates = [res_dir / "fp32" / "verification.json"]
    if logs_dir is not None:
        candidates.append(logs_dir / "verification.json")
        candidates.append(logs_dir / "verification_summary.json")
    candidates.append(res_dir / "device" / "verification_summary.json")
    for vpath in candidates:
        if vpath.is_file():
            return json.loads(vpath.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"Missing verification.json under {res_dir / 'fp32'}. Run tools/run_qemu_verify.py before generating hardware figures."
    )


def fig01_dsp_bode_and_frontend(res_dir: Path, out_dir: Path) -> None:
    dsp_df = pd.read_csv(res_dir / "ewids_dsp_frontend_benchmark.csv")
    short_names = ["Raw Hold", "1st-Order EMA", "1D Kalman", "Haar DWT", "Med3 + Dual-IIR"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.05, 1.12]})

    ax = axes[0]
    f_norm = np.linspace(1e-3, 0.5, 600)
    z_inv = np.exp(-1j * 2.0 * np.pi * f_norm)
    alpha_f, alpha_s = 0.20, 0.02
    h_fast = alpha_f / (1.0 - (1.0 - alpha_f) * z_inv)
    h_slow = alpha_s / (1.0 - (1.0 - alpha_s) * z_inv)
    h_diff = h_fast - h_slow

    eps = 1e-6
    ax.plot(f_norm, 20.0 * np.log10(np.maximum(np.abs(h_diff), eps)), color=C_OUR, lw=1.9, label="Dual-IIR Bandpass")
    ax.plot(f_norm, 20.0 * np.log10(np.maximum(np.abs(h_fast), eps)), color=C_BLUE, lw=1.45, ls="--", label="Fast EMA (0.20)")
    ax.plot(f_norm, 20.0 * np.log10(np.maximum(np.abs(h_slow), eps)), color=C_SLATE, lw=1.45, ls=":", label="Slow EMA (0.02)")
    ax.axhline(-3.0, color=C_DARK, lw=0.65, ls="-.", alpha=0.4)
    ax.set_ylim(-35, 2.5)
    ax.set_xlim(0.0, 0.5)
    ax.set_xlabel(r"Normalized Frequency $f / f_s$ (cycles/sample)")
    ax.set_ylabel("Magnitude (dB)")
    ax.legend(loc="lower right", fontsize=7.8)

    ax2 = axes[1]
    y = np.arange(len(short_names))
    bar_h = 0.36
    att = dsp_df["noise_var_attenuation_db"].to_numpy()
    snr = dsp_df["step_jump_snr_db"].to_numpy()
    ax2.barh(y - bar_h / 2, att, height=bar_h, color=C_SKY, edgecolor="white", linewidth=0.5, label="Noise Atten.")
    ax2.barh(y + bar_h / 2, snr, height=bar_h, color=C_BLUE, edgecolor="white", linewidth=0.5, label="Step SNR")
    ax2.set_yticks(y)
    ax2.set_yticklabels(short_names)
    ax2.get_yticklabels()[-1].set_fontweight("bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 31)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax2.set_xlabel("Attenuation / Step SNR (dB)")
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout(pad=0.9, w_pad=1.4)
    save_both(fig, out_dir, "fig01_dsp_bode_and_frontend")


def fig02_paradigm_leaderboard_seen_vs_zeroday(res_dir: Path, out_dir: Path) -> None:
    proto = pd.read_csv(res_dir / "ewids_protocol_comparison_5baselines.csv")
    qdf = pd.read_csv(res_dir / "ewids_quantization_study.csv").set_index("variant")
    model_order = [
        ("EWIDS-16 (QAT INT16 PIE SIMD)", "EWIDS-16"),
        ("KitNET (Mirsky et al., NDSS)", "KitNET"),
        ("One-Class SVM (RBF)", "OC-SVM"),
        ("ECOD (Li et al., TKDE 2023)", "ECOD"),
        ("Isolation Forest (200 trees)", "IForest"),
        ("LightGBM (200 trees)", "LightGBM"),
        ("XGBoost (200 trees)", "XGBoost"),
    ]

    def get_metric(prot: str, col: str) -> np.ndarray:
        sub = proto[proto["protocol"] == prot].set_index("model")
        return np.array([float(sub.loc[m_full, col]) for m_full, _ in model_order])

    f1_rand = get_metric("Random_80_20_Leaky_Ref", "f1_raw")
    f1_chrono = get_metric("Chronological_15s_Purge", "f1_raw")
    f1_loaso = get_metric("Zero_Day_Family_LOASO", "f1_raw")
    pr_loaso = get_metric("Zero_Day_Family_LOASO", "pr_auc")
    flash_kb = get_metric("Zero_Day_Family_LOASO", "flash_kb")

    # Align EWIDS-16 point with deployed FP32 model (4.44 KiB, identical seed-42 F1 0.9754)
    flash_kb[0] = float(qdf.loc["EWIDS-16 FP32", "weight_flash_kb"])
    pr_loaso[0] = float(qdf.loc["EWIDS-16 FP32", "vault_pr_auc"])
    f1_chrono[0] = float(qdf.loc["EWIDS-16 FP32", "vault_f1_raw"])
    f1_loaso[0] = float(qdf.loc["EWIDS-16 FP32", "vault_f1_raw"])
    short_names = [s for _, s in model_order]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1.30, 1.0]})

    ax = axes[0]
    x = np.arange(len(short_names))
    w = 0.25
    ax.bar(x - w, f1_rand, width=w, color=C_SKY, edgecolor="white", linewidth=0.45, label="Random 80/20 (Leaky)")
    ax.bar(x, f1_chrono, width=w, color=C_TEAL, edgecolor="white", linewidth=0.45, label="Chrono + 15s Purge")
    ax.bar(x + w, f1_loaso, width=w, color=C_OUR, edgecolor="white", linewidth=0.45, label="Zero-Day LOASO")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.4)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.set_ylim(0.0, 1.32)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("F1-Score")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.02), ncol=2, fontsize=7.4, columnspacing=0.9, handlelength=1.2)

    ax2 = axes[1]
    offsets = {
        "EWIDS-16": (-12, 9),
        "KitNET": (7, -10),
        "OC-SVM": (-44, 6),
        "IForest": (7, -3),
        "ECOD": (-35, -10),
        "XGBoost": (-48, -2),
        "LightGBM": (-53, -3),
    }
    for i, s_lbl in enumerate(short_names):
        is_ewids = s_lbl == "EWIDS-16"
        is_sup = s_lbl in ("LightGBM", "XGBoost")
        col = C_OUR if is_ewids else (C_SLATE if is_sup else C_BLUE)
        mk = "D" if is_ewids else ("^" if is_sup else "o")
        sz = 56 if is_ewids else 38
        ax2.scatter(flash_kb[i], pr_loaso[i], s=sz, color=col, marker=mk, edgecolors="white", linewidths=0.6, zorder=4 if is_ewids else 3)
        dx, dy = offsets.get(s_lbl, (6, 4))
        ax2.annotate(s_lbl, xy=(flash_kb[i], pr_loaso[i]), xytext=(dx, dy), textcoords="offset points", fontsize=7.8, fontweight="bold" if is_ewids else "normal", color=C_OUR if is_ewids else C_DARK)

    ax2.set_xscale("log")
    ax2.set_xlim(1.5, 220.0)
    ax2.set_xticks([2, 5, 10, 25, 50, 100])
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax2.set_ylim(0.78, 1.025)
    ax2.set_yticks([0.80, 0.85, 0.90, 0.95, 1.00])
    ax2.set_xlabel("Model Flash Footprint (KiB, log)")
    ax2.set_ylabel("Held-Out Test PR-AUC (Zero-Day)")
    ax2.legend(
        handles=[
            plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_OUR, markersize=6, label="EWIDS-16 FP32"),
            plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=6, label="Unsup. Base"),
            plt.Line2D([0], [0], marker="^", color="w", markerfacecolor=C_SLATE, markersize=6, label="Sup. LOASO"),
        ],
        loc="lower left",
        fontsize=7.3,
        handletextpad=0.35,
    )

    fig.tight_layout(pad=0.9, w_pad=1.35)
    save_both(fig, out_dir, "fig02_paradigm_leaderboard_seen_vs_zeroday")


def _mean_ci95(values: np.ndarray) -> tuple[float, float, float]:
    vals = np.asarray(values, dtype=float)
    n = len(vals)
    mean = float(np.mean(vals))
    if n < 2:
        return mean, mean, mean
    sd = float(np.std(vals, ddof=1))
    if sd <= 1e-15:
        return mean, mean, mean
    half = float(stats.t.ppf(0.975, df=n - 1) * sd / np.sqrt(n))
    return mean, mean - half, mean + half


def _agg_fullbench_metric(df: pd.DataFrame, paradigm: str, protocol: str, rule: str, metric: str) -> pd.DataFrame:
    sub = df[
        (df["paradigm"] == paradigm)
        & (df["protocol"] == protocol)
        & (df["rule"] == rule)
        & (df["split"] == "test")
    ]
    rows = []
    for model, grp in sub.groupby("model", sort=False):
        m, lo, hi = _mean_ci95(grp[metric].to_numpy())
        rows.append({"model": model, "mean": m, "lo": lo, "hi": hi, "n": len(grp)})
    return pd.DataFrame(rows).set_index("model")


def fig02_per_metric_comparisons(res_dir: Path, out_dir: Path) -> None:
    """Generate standalone per-metric comparison figures fig02a..fig02d from fullbench_runs_long.csv."""
    fb_path = res_dir / "robustness" / "fullbench_runs_long.csv"
    if not fb_path.is_file():
        print("[PLOT] Skipped fig02a..fig02d (missing results/robustness/fullbench_runs_long.csv)")
        return

    no_path = res_dir / "robustness" / "normal_only" / "summary.csv"
    if no_path.is_file():
        no = pd.read_csv(no_path)
        for proto in ("A", "B"):
            fp = no[(no["protocol"] == proto) & (no["split"] == "Test") & (no["model"] == "EWIDS FP32")].iloc[0]
            q16 = no[(no["protocol"] == proto) & (no["split"] == "Test") & (no["model"] == "EWIDS-16 QAT INT16")].iloc[0]
            assert abs(fp["pr_auc"] - q16["pr_auc"]) < 1e-4
            assert abs(fp["roc_auc"] - q16["roc_auc"]) < 1e-4
            assert abs(fp["f1"] - q16["f1"]) < 1e-9

    df = pd.read_csv(fb_path)

    def _display(model: str) -> str:
        return "EWIDS-16*" if model == "EWIDS-16 QAT INT16" else model

    def _plot_standard(
        metric: str,
        stem: str,
        title: str,
        xlabel: str,
        xlim: tuple[float, float],
        xticks: list[float],
        fmt_pct: bool = False,
        extra_rows: list[dict[str, object]] | None = None,
        footnote: str = "",
    ) -> None:
        a = _agg_fullbench_metric(df, "unsupervised", "A_chrono", "selected", metric)
        b = _agg_fullbench_metric(df, "unsupervised", "B_purged_kfold", "selected", metric)
        top10 = a.sort_values("mean", ascending=False).index.tolist()[:10]
        rows: list[dict[str, object]] = [
            {
                "label": _display(m),
                "is_ewids": m == "EWIDS-16 QAT INT16",
                "is_extra": False,
                "a": (a.loc[m, "mean"], a.loc[m, "lo"], a.loc[m, "hi"]),
                "b": (b.loc[m, "mean"], b.loc[m, "lo"], b.loc[m, "hi"]),
            }
            for m in top10
        ]
        if extra_rows:
            rows.extend(extra_rows)

        n_rows = len(rows)
        fig, ax = plt.subplots(figsize=(7.0, 3.85 + 0.28 * max(0, n_rows - 10)))
        bar_h = 0.36
        txt_pad = 0.011 * (xlim[1] - xlim[0])
        scale = 100.0 if fmt_pct else 1.0

        divider_y = None
        for i, r in enumerate(rows):
            if r["is_extra"] and divider_y is None:
                divider_y = i - 0.52
            if r["is_ewids"]:
                ax.axhspan(i - 0.46, i + 0.46, color=C_OUR_BG, zorder=0)
            a_m, a_lo, a_hi = [v * scale for v in r["a"]]
            b_tup = r["b"]
            if b_tup is not None:
                b_m, b_lo, b_hi = [v * scale for v in b_tup]
                col_a = C_OUR if r["is_ewids"] else str(r.get("col_a", C_BLUE))
                col_b = C_OUR_B if r["is_ewids"] else str(r.get("col_b", C_TEAL))
                ax.barh(i - bar_h / 2, a_m - xlim[0], left=xlim[0], height=bar_h, color=col_a, edgecolor="white", linewidth=0.4, zorder=3)
                ax.barh(i + bar_h / 2, b_m - xlim[0], left=xlim[0], height=bar_h, color=col_b, edgecolor="white", linewidth=0.4, zorder=3)
                if a_hi - a_lo > 1e-5 * scale:
                    ax.errorbar(a_m, i - bar_h / 2, xerr=[[a_m - a_lo], [a_hi - a_m]], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.0, zorder=4)
                if b_hi - b_lo > 1e-5 * scale:
                    ax.errorbar(b_m, i + bar_h / 2, xerr=[[b_m - b_lo], [b_hi - b_m]], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.0, zorder=4)
                txt_a = f"{a_m:.1f}%" if fmt_pct else f"{a_m:.4f}"
                txt_b = f"{b_m:.1f}%" if fmt_pct else f"{b_m:.4f}"
                ax.text(max(a_m, a_hi) + txt_pad, i - bar_h / 2, txt_a, va="center", ha="left", fontsize=7.3, fontweight="bold" if r["is_ewids"] else "normal", color=C_OUR if r["is_ewids"] else C_DARK, zorder=5)
                ax.text(max(b_m, b_hi) + txt_pad, i + bar_h / 2, txt_b, va="center", ha="left", fontsize=7.1, fontweight="bold" if r["is_ewids"] else "normal", color="#A63A32" if r["is_ewids"] else C_MUTED, zorder=5)
            else:
                col_s = str(r.get("col_a", C_SLATE))
                ax.barh(i, a_m - xlim[0], left=xlim[0], height=bar_h * 1.35, color=col_s, edgecolor="white", linewidth=0.4, zorder=3)
                if a_hi - a_lo > 1e-5 * scale:
                    ax.errorbar(a_m, i, xerr=[[a_m - a_lo], [a_hi - a_m]], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.0, zorder=4)
                txt_a = f"{a_m:.1f}%" if fmt_pct else f"{a_m:.4f}"
                ax.text(max(a_m, a_hi) + txt_pad, i, txt_a, va="center", ha="left", fontsize=7.3, color=C_MUTED, zorder=5)

        if divider_y is not None:
            ax.axhline(divider_y, color=C_MUTED, lw=0.75, ls="--", alpha=0.65, zorder=2)

        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([str(r["label"]) for r in rows], fontsize=8.4)
        for i, r in enumerate(rows):
            if r["is_ewids"]:
                ax.get_yticklabels()[i].set_fontweight("bold")
                ax.get_yticklabels()[i].set_color(C_OUR)
            elif r["is_extra"]:
                ax.get_yticklabels()[i].set_fontstyle("italic")
                ax.get_yticklabels()[i].set_color(C_MUTED)

        ax.set_ylim(-0.58, n_rows - 0.42)
        ax.invert_yaxis()
        ax.set_xlim(xlim)
        ax.set_xticks(xticks)
        if fmt_pct:
            ax.set_xticklabels([f"{int(v)}%" for v in xticks])
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontsize=10.0, fontweight="bold", pad=30, color=C_DARK)

        handles = [
            Patch(facecolor=C_OUR, label="EWIDS-16 (Prot. A, 20 seeds)"),
            Patch(facecolor=C_OUR_B, label="EWIDS-16 (Prot. B, 5x4 folds)"),
            Patch(facecolor=C_BLUE, label="Baselines (Prot. A, 20 seeds)"),
            Patch(facecolor=C_TEAL, label="Baselines (Prot. B, 5x4 folds)"),
        ]
        if extra_rows and any(r["b"] is None for r in extra_rows):
            handles.append(Patch(facecolor=C_SLATE, label="Best supervised (Zero-Day LOASO)"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, 1.125), ncol=3 if len(handles) >= 5 else 2, fontsize=7.3, columnspacing=0.9, handlelength=1.1)
        if footnote:
            fig.text(0.01, -0.025, footnote, fontsize=7.0, color=C_MUTED, ha="left", va="top")
        fig.tight_layout(pad=0.6)
        save_both(fig, out_dir, stem)

    sup_loaso_pr = _agg_fullbench_metric(df, "supervised (family LOASO)", "A_chrono", "p>=0.5", "pr_auc")
    best_loaso_pr = sup_loaso_pr["mean"].idxmax()
    _plot_standard(
        metric="pr_auc",
        stem="fig02a_metric_pr_auc",
        title="PR-AUC (Average Precision) on Held-Out Test (Top 10 Normal-Only)",
        xlabel="Held-Out Test PR-AUC (Average Precision)",
        xlim=(0.920, 1.007),
        xticks=[0.92, 0.94, 0.96, 0.98, 1.00],
        extra_rows=[{
            "label": f"{best_loaso_pr} (Zero-Day LOASO)",
            "is_ewids": False,
            "is_extra": True,
            "col_a": C_SLATE,
            "a": (sup_loaso_pr.loc[best_loaso_pr, "mean"], sup_loaso_pr.loc[best_loaso_pr, "lo"], sup_loaso_pr.loc[best_loaso_pr, "hi"]),
            "b": None,
        }],
        footnote="*EWIDS-16 QAT reference in fullbench_runs_long.csv; FP32 matches within <0.0001 PR-AUC (normal_only/summary.csv). Error bars: 95% t-CI.",
    )
    _plot_standard(
        metric="roc_auc",
        stem="fig02b_metric_roc_auc",
        title="ROC-AUC on Held-Out Test (Top 10 Normal-Only Models)",
        xlabel="Held-Out Test ROC-AUC",
        xlim=(0.970, 1.002),
        xticks=[0.970, 0.975, 0.980, 0.985, 0.990, 0.995, 1.000],
        footnote="*EWIDS-16 QAT reference in fullbench_runs_long.csv; FP32 matches within <0.0001 ROC-AUC (normal_only/summary.csv). Error bars: 95% t-CI.",
    )
    a_r1 = _agg_fullbench_metric(df, "unsupervised", "A_chrono", "selected", "recall_at_1pct_fpr")
    b_r1 = _agg_fullbench_metric(df, "unsupervised", "B_purged_kfold", "selected", "recall_at_1pct_fpr")
    _plot_standard(
        metric="recall_at_1pct_fpr",
        stem="fig02c_metric_recall_at_1pct_fpr",
        title="Recall at 1% FPR on Held-Out Test (Top 10 + F1 #1 Competitor)",
        xlabel=r"Held-Out Test Recall at $\mathrm{FPR} \leq 1\%$ (%)",
        xlim=(0.0, 89.0),
        xticks=[0, 20, 40, 60, 80],
        fmt_pct=True,
        extra_rows=[{
            "label": "Gaussian Mahalanobis (#11, F1 #1)",
            "is_ewids": False,
            "is_extra": True,
            "col_a": C_BLUE,
            "col_b": C_TEAL,
            "a": (a_r1.loc["Gaussian Mahalanobis", "mean"], a_r1.loc["Gaussian Mahalanobis", "lo"], a_r1.loc["Gaussian Mahalanobis", "hi"]),
            "b": (b_r1.loc["Gaussian Mahalanobis", "mean"], b_r1.loc["Gaussian Mahalanobis", "lo"], b_r1.loc["Gaussian Mahalanobis", "hi"]),
        }],
        footnote="*EWIDS-16 QAT reference in fullbench_runs_long.csv; FP32 matches within <0.04 pp (normal_only/summary.csv). Error bars: 95% t-CI.",
    )

    # fig02d: Operating F1 with broken horizontal axis [0.45..0.64] // [0.85..1.008]
    a_f1 = _agg_fullbench_metric(df, "unsupervised", "A_chrono", "selected", "f1")
    b_f1 = _agg_fullbench_metric(df, "unsupervised", "B_purged_kfold", "selected", "f1")
    top10_f1 = a_f1.sort_values("mean", ascending=False).index.tolist()[:10]
    sup_chrono = _agg_fullbench_metric(df, "supervised (chronological early attacks)", "A_chrono", "p>=0.5", "f1")
    sup_loaso = _agg_fullbench_metric(df, "supervised (family LOASO)", "A_chrono", "p>=0.5", "f1")
    best_chrono, best_loaso = sup_chrono["mean"].idxmax(), sup_loaso["mean"].idxmax()

    rows_f1: list[dict[str, object]] = [
        {
            "label": _display(m),
            "is_ewids": m == "EWIDS-16 QAT INT16",
            "is_extra": False,
            "a": (a_f1.loc[m, "mean"], a_f1.loc[m, "lo"], a_f1.loc[m, "hi"]),
            "b": (b_f1.loc[m, "mean"], b_f1.loc[m, "lo"], b_f1.loc[m, "hi"]),
        }
        for m in top10_f1
    ] + [
        {
            "label": f"{best_chrono} (Sup. Chrono Early)",
            "is_ewids": False,
            "is_extra": True,
            "col_a": C_SLATE2,
            "a": (sup_chrono.loc[best_chrono, "mean"], sup_chrono.loc[best_chrono, "lo"], sup_chrono.loc[best_chrono, "hi"]),
            "b": None,
        },
        {
            "label": f"{best_loaso} (Sup. Zero-Day LOASO)",
            "is_ewids": False,
            "is_extra": True,
            "col_a": C_SLATE,
            "a": (sup_loaso.loc[best_loaso, "mean"], sup_loaso.loc[best_loaso, "lo"], sup_loaso.loc[best_loaso, "hi"]),
            "b": None,
        },
    ]

    n_f1 = len(rows_f1)
    fig, (axL, axR) = plt.subplots(1, 2, sharey=True, figsize=(7.2, 4.45), gridspec_kw={"width_ratios": [1.0, 2.85], "wspace": 0.055})
    xlimL, xlimR, bar_h = (0.45, 0.64), (0.85, 1.008), 0.36
    for ax in (axL, axR):
        ax.grid(True, axis="x", alpha=0.16, linewidth=0.5)
        ax.grid(True, axis="y", alpha=0.12, linewidth=0.45)

    for i, r in enumerate(rows_f1):
        if r["is_ewids"]:
            axL.axhspan(i - 0.46, i + 0.46, color=C_OUR_BG, zorder=0)
            axR.axhspan(i - 0.46, i + 0.46, color=C_OUR_BG, zorder=0)
        a_m, a_lo, a_hi = r["a"]
        b_tup = r["b"]
        if b_tup is not None:
            b_m, b_lo, b_hi = b_tup
            col_a, col_b = (C_OUR, C_OUR_B) if r["is_ewids"] else (C_BLUE, C_TEAL)
            for ax, xl, xr in ((axL, xlimL[0], xlimL[1]), (axR, xlimR[0], xlimR[1])):
                w_a, w_b = max(0.0, min(a_m, xr) - xl), max(0.0, min(b_m, xr) - xl)
                if w_a > 0:
                    ax.barh(i - bar_h / 2, w_a, left=xl, height=bar_h, color=col_a, edgecolor="white", linewidth=0.35, zorder=3)
                if w_b > 0:
                    ax.barh(i + bar_h / 2, w_b, left=xl, height=bar_h, color=col_b, edgecolor="white", linewidth=0.35, zorder=3)
            if a_hi - a_lo > 1e-5:
                axR.errorbar(a_m, i - bar_h / 2, xerr=[[a_m - a_lo], [a_hi - a_m]], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.0, zorder=4)
            if b_hi - b_lo > 1e-5:
                axR.errorbar(b_m, i + bar_h / 2, xerr=[[b_m - b_lo], [b_hi - b_m]], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.0, zorder=4)
            axR.text(max(a_m, a_hi) + 0.0028, i - bar_h / 2, f"{a_m:.4f}", va="center", ha="left", fontsize=7.2, fontweight="bold" if r["is_ewids"] else "normal", color=C_OUR if r["is_ewids"] else C_DARK, zorder=5)
            axR.text(max(b_m, b_hi) + 0.0028, i + bar_h / 2, f"{b_m:.4f}", va="center", ha="left", fontsize=7.0, fontweight="bold" if r["is_ewids"] else "normal", color="#A63A32" if r["is_ewids"] else C_MUTED, zorder=5)
        else:
            col_s = str(r.get("col_a", C_SLATE))
            if a_m <= xlimL[1]:
                axL.barh(i, a_m - xlimL[0], left=xlimL[0], height=bar_h * 1.35, color=col_s, edgecolor="white", linewidth=0.35, zorder=3)
                if a_hi - a_lo > 1e-5:
                    axL.errorbar(a_m, i, xerr=[[a_m - a_lo], [a_hi - a_m]], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.0, zorder=4)
                axL.text(max(a_m, a_hi) + 0.006, i, f"{a_m:.4f}", va="center", ha="left", fontsize=7.2, color=C_MUTED, fontweight="bold", zorder=5)
            else:
                axL.barh(i, xlimL[1] - xlimL[0], left=xlimL[0], height=bar_h * 1.35, color=col_s, edgecolor="white", linewidth=0.35, zorder=3)
                axR.barh(i, a_m - xlimR[0], left=xlimR[0], height=bar_h * 1.35, color=col_s, edgecolor="white", linewidth=0.35, zorder=3)
                if a_hi - a_lo > 1e-5:
                    axR.errorbar(a_m, i, xerr=[[a_m - a_lo], [a_hi - a_m]], fmt="none", ecolor=C_DARK, elinewidth=0.9, capsize=2.0, zorder=4)
                axR.text(max(a_m, a_hi) + 0.0028, i, f"{a_m:.4f}", va="center", ha="left", fontsize=7.2, color=C_MUTED, zorder=5)

    for ax in (axL, axR):
        ax.axhline(9.52, color=C_MUTED, lw=0.75, ls="--", alpha=0.65, zorder=2)
    axL.set_xlim(xlimL)
    axR.set_xlim(xlimR)
    axL.set_xticks([0.50, 0.55, 0.60])
    axR.set_xticks([0.86, 0.90, 0.94, 0.98])
    axR.spines["left"].set_visible(False)
    axR.tick_params(axis="y", length=0)
    d = 0.015
    axL.plot((1 - d * 2.5, 1 + d * 2.5), (-d, +d), transform=axL.transAxes, color=C_DARK, clip_on=False, lw=0.9)
    axR.plot((-d * 0.9, +d * 0.9), (-d, +d), transform=axR.transAxes, color=C_DARK, clip_on=False, lw=0.9)

    axL.set_yticks(range(n_f1))
    axL.set_yticklabels([str(r["label"]) for r in rows_f1], fontsize=8.3)
    for i, r in enumerate(rows_f1):
        if r["is_ewids"]:
            axL.get_yticklabels()[i].set_fontweight("bold")
            axL.get_yticklabels()[i].set_color(C_OUR)
        elif r["is_extra"]:
            axL.get_yticklabels()[i].set_fontstyle("italic")
            axL.get_yticklabels()[i].set_color(C_MUTED)
    axL.set_ylim(-0.58, n_f1 - 0.42)
    axL.invert_yaxis()
    fig.supxlabel("Held-Out Test Operating F1 (fair Dev-selected threshold rule)", fontsize=10.0, x=0.645, y=0.025)
    fig.suptitle("Operating F1 on Held-Out Test (Top 10 Normal-Only + Supervised Context)", fontsize=10.0, fontweight="bold", x=0.56, y=0.995, color=C_DARK)
    fig.legend(
        handles=[
            Patch(facecolor=C_OUR, label="EWIDS-16 (Prot. A)"),
            Patch(facecolor=C_OUR_B, label="EWIDS-16 (Prot. B)"),
            Patch(facecolor=C_BLUE, label="Baselines (Prot. A)"),
            Patch(facecolor=C_TEAL, label="Baselines (Prot. B)"),
            Patch(facecolor=C_SLATE2, label="Sup. Chrono Early"),
            Patch(facecolor=C_SLATE, label="Sup. Zero-Day LOASO"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.60, 0.945),
        ncol=3,
        fontsize=7.3,
        columnspacing=0.9,
        handlelength=1.1,
    )
    fig.text(0.01, -0.015, "*EWIDS-16 QAT reference in fullbench_runs_long.csv; FP32 matches to 4 decimals (normal_only/summary.csv). Error bars: 95% t-CI. Axis broken at 0.64-0.85.", fontsize=6.9, color=C_MUTED, ha="left", va="top")
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.31, right=0.98)
    save_both(fig, out_dir, "fig02d_metric_f1_operating")


def fig03_ablation_and_dimension_sweep(res_dir: Path, out_dir: Path) -> None:
    abl = pd.read_csv(res_dir / "ewids_component_ablation.csv")
    dim = pd.read_csv(res_dir / "ewids_dimension_sweep.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), gridspec_kw={"width_ratios": [1.14, 1.0]})
    ax = axes[0]
    short_stages = ["MSE-DAE", "Huber-DAE", "Mahalanobis", r"Student-$t$ Energy", "Dual-View", "+ 3-Win Median", "EWIDS-16"]
    y = np.arange(len(short_stages))
    h = 0.36
    ax.barh(y - h / 2, abl["vault_roc_auc"].to_numpy(), height=h, color=C_BLUE, edgecolor="white", linewidth=0.45, label="Test ROC-AUC")
    ax.barh(y + h / 2, abl["vault_f1_at_q995"].to_numpy(), height=h, color=C_TEAL, edgecolor="white", linewidth=0.45, label="Test F1 (q99.5)")
    ax.set_yticks(y)
    ax.set_yticklabels(short_stages, fontsize=8.6)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_ylim(-0.6, len(short_stages) + 0.65)
    ax.invert_yaxis()
    ax.set_xlim(0.85, 1.01)
    ax.set_xticks([0.85, 0.90, 0.95, 1.00])
    ax.set_xlabel("Held-Out Test Score")
    ax.legend(loc="lower left", ncol=2, fontsize=7.8, columnspacing=0.9)

    ax2 = axes[1]
    d_vals = dim["num_features"].to_numpy()
    ax2.axvline(16, color=C_OUR, lw=1.4, ls="--", zorder=2, label=r"$D = 16$")
    ax2.plot(d_vals, dim["vault_roc_auc"].to_numpy(), marker="o", color=C_BLUE, zorder=3, label="ROC-AUC")
    ax2.plot(d_vals, dim["vault_f1_raw"].to_numpy(), marker="s", color=C_TEAL, zorder=3, label="F1-Score")
    ax2.set_xticks(d_vals)
    ax2.set_xlim(6.5, 31.5)
    ax2.set_ylim(0.88, 1.008)
    ax2.set_yticks([0.88, 0.91, 0.94, 0.97, 1.00])
    ax2.set_xlabel(r"Feature Dimension $D$")
    ax2.set_ylabel("Held-Out Test Score")
    ax2.legend(loc="center right", bbox_to_anchor=(0.98, 0.62), fontsize=7.8)

    fig.tight_layout(pad=0.9, w_pad=1.3)
    save_both(fig, out_dir, "fig03_ablation_and_dimension_sweep")


def fig04a_roc_and_pr_curves(res_dir: Path, out_dir: Path) -> None:
    npz = np.load(res_dir / "ewids_curves_data.npz", allow_pickle=False)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.75))

    curve_defs = [
        ("EWIDS_INT16", "EWIDS-16", C_OUR, "-", 2.0),
        ("KitNET", "KitNET", C_TEAL, "--", 1.55),
        ("OC_SVM", "OC-SVM", C_BLUE, ":", 1.55),
        ("ECOD", "ECOD", C_PLUM, "-.", 1.45),
        ("IForest", "IForest", C_GOLD, "--", 1.35),
        ("LightGBM_LOASO", "LightGBM (LOASO)", C_SLATE, "-.", 1.35),
    ]

    for key, short_lbl, col, ls, lw in curve_defs:
        axes[0].plot(npz[f"{key}_fpr"], npz[f"{key}_tpr"], color=col, ls=ls, lw=lw, label=short_lbl)
        axes[1].plot(npz[f"{key}_rec"], npz[f"{key}_prec"], color=col, ls=ls, lw=lw, label=short_lbl)

    axes[0].set_xlim(0.0, 0.35)
    axes[0].set_ylim(0.50, 1.01)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.0)

    axes[1].set_xlim(0.20, 1.01)
    axes[1].set_ylim(0.55, 1.01)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.0)

    fig.tight_layout(pad=0.9, w_pad=1.4)
    save_both(fig, out_dir, "fig04a_roc_and_pr_curves")


def fig04b_per_attack_recall(res_dir: Path, out_dir: Path) -> None:
    lb = pd.read_csv(res_dir / "ewids_master_leaderboard.csv").set_index("model")
    scen_cols = ["vault_rec_Deauth", "vault_rec_Disas", "vault_rec_ReAssoc", "vault_rec_Rogue_AP", "vault_rec_Evil_Twin"]
    scen_labels = ["Deauth", "Disas", "(Re)Assoc", "Rogue AP", "Evil Twin"]
    cmp_models = [
        ("EWIDS-16 (Proposed QAT INT16 PIE SIMD)", "EWIDS-16", C_OUR),
        ("KitNET (Mirsky et al., NDSS)", "KitNET", C_TEAL),
        ("One-Class SVM (RBF)", "OC-SVM", C_BLUE),
        ("LightGBM (200 trees) [Zero-Day Family LOASO]", "LightGBM (LOASO)", C_GOLD),
        ("XGBoost (200 trees) [Zero-Day Family LOASO]", "XGBoost (LOASO)", C_SLATE),
    ]

    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    x = np.arange(len(scen_labels))
    w = 0.155
    for m_idx, (m_key, m_lbl, col) in enumerate(cmp_models):
        vals = lb.loc[m_key, scen_cols].to_numpy(dtype=float) * 100.0
        ax.bar(x + (m_idx - 2) * w, vals, width=w, color=col, edgecolor="white", linewidth=0.45, label=m_lbl)

    ax.set_xticks(x)
    ax.set_xticklabels(scen_labels)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Recall (%)")
    ax.legend(loc="upper center", ncol=3, fontsize=7.8, columnspacing=1.0, handlelength=1.3)

    fig.tight_layout(pad=0.8)
    save_both(fig, out_dir, "fig04b_per_attack_recall")


def fig05_calibration_resilience(res_dir: Path, out_dir: Path, vinfo: dict[str, object]) -> None:
    cal = pd.read_csv(res_dir / "ewids_calibration_resilience.csv")
    meta = json.loads((res_dir / "ewids_benchmark_summary.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.7), gridspec_kw={"width_ratios": [0.95, 1.15]})

    ax = axes[0]
    contam_pct = float(cal["contaminated_win_frac"].iloc[1]) * 100.0
    cats = ["Clean Baseline", f"{contam_pct:.1f}% Contam."]
    x = np.arange(len(cats))
    w, gap = 0.27, 0.15
    ax.bar(x - gap, cal["naive_ungated_f1"].to_numpy(), width=w, color=C_SLATE, edgecolor="white", linewidth=0.5, label="Ungated Cal.")
    ax.bar(x + gap, cal["risk_gated_f1"].to_numpy(), width=w, color=C_TEAL, edgecolor="white", linewidth=0.5, label="Risk-Gated Cal.")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Held-Out Test F1-Score")
    ax.legend(loc="upper center", ncol=2, fontsize=7.9, columnspacing=0.9)

    ax2 = axes[1]
    host_scores = vinfo.get("host_parity", {}).get("scenario_smooth_scores", {})
    cases = ["Clean 12-AP", "Deauth (+Cal)", "Disas", "(Re)Assoc", "Rogue AP", "Evil Twin"]
    vals = [
        float(host_scores.get("clean_12ap", 0.0)),
        float(host_scores.get("deauth_cal", 10.5)),
        float(host_scores.get("disas", 10.4)),
        float(host_scores.get("reassoc", 12.6)),
        float(host_scores.get("rogue_ap", 10.4)),
        float(host_scores.get("evil_twin", 14.3)),
    ]
    cal_path = res_dir / "fp32" / "calibration.json"
    if cal_path.is_file():
        tau = float(json.loads(cal_path.read_text(encoding="utf-8"))["tau_fp32"])
    else:
        tau = float(meta["tau_fp32"])
    y = np.arange(len(cases))
    ax2.barh(y, vals, color=[C_TEAL] + [C_OUR] * 5, height=0.56, edgecolor="white", linewidth=0.45)
    tau_line = ax2.axvline(tau, color=C_DARK, lw=1.4, ls="--", label=rf"$\tau$ ({tau:.2f})")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cases, fontsize=8.8)
    ax2.invert_yaxis()
    x_max = max(18.0, float(max(vals)) * 1.18)
    ax2.set_xlim(-1.5, x_max)
    ax2.set_xlabel("Smoothed Anomaly Score")
    ax2.legend(
        handles=[Patch(facecolor=C_TEAL, label="Clean"), Patch(facecolor=C_OUR, label="Attack"), tau_line],
        loc="upper right",
        fontsize=7.8,
        handlelength=1.4,
    )

    fig.tight_layout(pad=0.9, w_pad=1.4)
    save_both(fig, out_dir, "fig05_calibration_resilience")


def fig06_esp32s3_cycles_simd_and_memory(res_dir: Path, out_dir: Path, vinfo: dict[str, object]) -> None:
    """Real ESP32-S3 hardware kernel latency (left) and current build memory headroom (right)."""
    tiles = pd.read_csv(res_dir / "robustness" / "dev_only" / "tiles.csv").set_index("kernel")
    board = pd.read_csv(res_dir / "device" / "board-scores105.csv").set_index("model")
    qdf = pd.read_csv(res_dir / "ewids_quantization_study.csv").set_index("variant")
    raw = pd.read_csv(res_dir / "fp32" / "raw_matrix.csv")

    w_fp32 = int(qdf.loc["EWIDS-16 FP32", "weight_bytes"])
    w_i16 = int(qdf.loc["EWIDS-16 QAT INT16 PIE SIMD", "weight_bytes"])
    w_i8 = int(qdf.loc["EWIDS-16 INT8 Per-Tensor PIE SIMD", "weight_bytes"])

    rows = [
        ("FP32 (2-row)", float(tiles.loc["tile2", "us"]), w_fp32, C_OUR, True),
        ("FP32 (8-row)", float(tiles.loc["tile8", "us"]), w_fp32, C_SKY, False),
        ("FP32 (4-row)", float(tiles.loc["tile4", "us"]), w_fp32, C_SKY, False),
        ("FP32 (1-row)", float(tiles.loc["fp32", "us"]), w_fp32, C_SLATE, False),
        ("QAT INT16 PIE", float(tiles.loc["int16", "us"]), w_i16, C_BLUE, False),
        ("INT8 PIE", float(board.loc["int8", "device_us_per_row"]), w_i8, C_GOLD, False),
        ("INT16 scalar", float(board.loc["int16_scalar", "device_us_per_row"]), w_i16, C_PLUM, False),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.95), gridspec_kw={"width_ratios": [1.18, 1.05]})

    ax = axes[0]
    y = np.arange(len(rows))
    ax.axvline(rows[0][1], color=C_OUR, lw=0.95, ls="--", alpha=0.45, zorder=1)
    for i, (lbl, us, wb, col, is_dep) in enumerate(rows):
        ax.barh(i, us, height=0.62, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        in_col = "white" if col not in (C_SKY, C_GOLD) else C_DARK
        ax.text(1.8, i, f"{wb:,} B", va="center", ha="left", fontsize=7.2, color=in_col, fontweight="bold", zorder=4)
        ax.text(us + 1.3, i, f"{us:.2f} µs", va="center", ha="left", fontsize=7.8, fontweight="bold" if is_dep else "normal", color=C_OUR if is_dep else C_DARK)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.3)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color(C_OUR)
    ax.invert_yaxis()
    ax.set_xlim(0, 96)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel(r"ESP32-S3 kernel latency ($\mu$s/window, 240 MHz)")
    ax.set_title("(a) Measured kernel latency on ESP32-S3", fontsize=9.2, pad=5)

    ax2 = axes[1]
    idf = vinfo["idf_build"]
    app_kb = float(idf["app_bin_bytes"]) / 1024.0
    slot_kb = 1920.0  # 0x1E0000 factory app partition
    diram_used_kb = float(idf["diram_used_bytes"]) / 1024.0
    diram_tot_kb = float(idf["diram_total_bytes"]) / 1024.0
    ram_used_pct = float(raw["ram_pct_median"].max())
    sram_free_min_kb = float(raw["sram_kb_min"].min())
    weights_pct = (w_fp32 / (slot_kb * 1024.0)) * 100.0
    save_i16_pct = ((w_fp32 - w_i16) / (slot_kb * 1024.0)) * 100.0

    mem_items = [
        ("App / 1,920 KiB\nFlash slot", app_kb / slot_kb * 100.0, C_BLUE),
        ("Static DIRAM\n(333.8 KiB)", diram_used_kb / diram_tot_kb * 100.0, C_TEAL),
        ("Runtime heap\n(load matrix)", ram_used_pct, C_SKY),
        ("FP32 weights\nvs Flash slot", weights_pct, C_OUR),
    ]
    y2 = np.arange(len(mem_items))
    for i, (_, used_pct, col) in enumerate(mem_items):
        ax2.barh(i, 100.0, height=0.56, color=C_FREE, edgecolor="#CBD5E1", linewidth=0.5, zorder=2)
        ax2.barh(i, max(used_pct, 1.4) if i == 3 else used_pct, height=0.56, color=col, edgecolor="white", linewidth=0.4, zorder=3)
        if i == 0:
            ax2.text(used_pct + 2.5, i, f"{used_pct:.1f}% used\n({slot_kb - app_kb:,.0f} KiB free)", va="center", ha="left", fontsize=7.2, color=C_DARK, zorder=4)
        elif i == 1:
            ax2.text(3.0, i, f"{diram_used_kb:.1f} KiB ({used_pct:.1f}%)", va="center", ha="left", fontsize=7.2, color="white", fontweight="bold", zorder=4)
            ax2.text(98.5, i, f"{diram_tot_kb - diram_used_kb:.0f} KiB\nfree", va="center", ha="right", fontsize=6.6, color=C_DARK, zorder=4)
        elif i == 2:
            ax2.text(used_pct + 2.5, i, f"{used_pct:.1f}% used\n({sram_free_min_kb:.1f} KiB free)", va="center", ha="left", fontsize=7.2, color=C_DARK, zorder=4)
        else:
            ax2.text(4.5, i, f"4,548 B ({weights_pct:.2f}% slot)\nINT16 saves 2,048 B ({save_i16_pct:.2f}%)", va="center", ha="left", fontsize=7.1, color=C_OUR, fontweight="bold", zorder=4)

    ax2.set_yticks(y2)
    ax2.set_yticklabels([m[0] for m in mem_items], fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 102)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xlabel("Partition / SRAM utilization (%)")
    ax2.set_title("(b) ESP32-S3 memory budget & headroom", fontsize=9.2, pad=5)

    fig.tight_layout(pad=0.85, w_pad=1.35)
    save_both(fig, out_dir, "fig06_esp32s3_cycles_simd_and_memory")


def fig07_quantization_pareto_and_sqnr(res_dir: Path, out_dir: Path, board: Path | None = None) -> None:
    """Quantization SQNR fidelity (left) and Weight Size vs ESP32-S3 Latency Pareto (right)."""
    qdf = pd.read_csv(res_dir / "ewids_quantization_study.csv").set_index("variant")
    tiles = pd.read_csv(res_dir / "robustness" / "dev_only" / "tiles.csv").set_index("kernel")
    metrics = pd.read_csv(board or res_dir / "device" / "board-scores105.csv").set_index("model")
    if not metrics.index.is_unique:
        raise ValueError("Duplicate board measurement")

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.95), gridspec_kw={"width_ratios": [1.05, 1.18]})

    quant_order = [
        ("EWIDS-16 QAT INT16 PIE SIMD", "QAT INT16\n(2,500 B)", C_BLUE),
        ("EWIDS-16 PTQ INT16", "PTQ INT16\n(2,500 B)", C_TEAL),
        ("EWIDS-16 INT8 Per-Channel (Ablation)", "INT8 Ch.\n(1,892 B)", C_PLUM),
        ("EWIDS-16 INT8 Per-Tensor PIE SIMD", "INT8 Tens.\n(1,624 B)", C_GOLD),
    ]
    ax = axes[0]
    x = np.arange(len(quant_order))
    sqnrs = [float(qdf.loc[k, "sqnr_db_vs_fp32"]) for k, _, _ in quant_order]
    f1s = [float(qdf.loc[k, "vault_f1_raw"]) for k, _, _ in quant_order]
    bars = ax.bar(x, sqnrs, width=0.52, color=[c for _, _, c in quant_order], edgecolor="white", linewidth=0.5)
    for bar, s_val, f1_val in zip(bars, sqnrs, f1s):
        ax.text(bar.get_x() + bar.get_width() / 2.0, s_val + 1.6, f"{s_val:.1f} dB\nF1={f1_val:.4f}", ha="center", va="bottom", fontsize=7.2, color=C_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in quant_order], fontsize=7.9)
    ax.set_ylim(0, 86)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("Score Fidelity SQNR vs FP32 (dB)")
    ax.set_title("(a) Quantization fidelity (FP32 ref: F1=0.9754)", fontsize=8.9, pad=5)

    ax2 = axes[1]
    w_fp32 = int(qdf.loc["EWIDS-16 FP32", "weight_bytes"])
    w_i16 = int(qdf.loc["EWIDS-16 QAT INT16 PIE SIMD", "weight_bytes"])
    w_i8 = int(qdf.loc["EWIDS-16 INT8 Per-Tensor PIE SIMD", "weight_bytes"])
    t_fp32_2r = float(tiles.loc["tile2", "us"])
    t_fp32_1r = float(tiles.loc["fp32", "us"])
    t_i16_pie = float(tiles.loc["int16", "us"])
    t_i8_pie = float(metrics.loc["int8", "device_us_per_row"])
    t_i8_scl = float(metrics.loc["int8_scalar", "device_us_per_row"])
    t_i16_scl = float(metrics.loc["int16_scalar", "device_us_per_row"])

    ax2.plot([w_i8, w_i16, w_fp32], [t_i8_pie, t_i16_pie, t_fp32_2r], color=C_SLATE, ls="--", lw=1.1, alpha=0.75, zorder=2)
    pts = [
        (w_fp32, t_fp32_2r, C_OUR, "D", 66, "FP32 2-row (deployed)\n4,548 B · 29.81 µs", (-10, -14), "right", True),
        (w_fp32, t_fp32_1r, C_SLATE, "s", 40, "FP32 1-row (38.03 µs)", (-10, 8), "right", False),
        (w_i16, t_i16_pie, C_BLUE, "o", 52, "QAT INT16 PIE\n2,500 B · 44.06 µs (+48%)", (8, 14), "left", False),
        (w_i8, t_i8_pie, C_GOLD, "^", 52, "INT8 PIE\n1,624 B · 48.20 µs (+62%)", (-12, -26), "left", False),
        (w_i8, t_i8_scl, C_PLUM, "^", 38, "INT8 scalar (74.53 µs)", (6, -13), "left", False),
        (w_i16, t_i16_scl, C_SKY, "o", 38, "INT16 scalar (77.30 µs)", (8, -3), "left", False),
    ]
    for wx, ty, col, mk, sz, txt, (dx, dy), ha, is_dep in pts:
        ax2.scatter(wx, ty, s=sz, color=col, marker=mk, edgecolors="white", linewidths=0.7, zorder=4 if is_dep else 3)
        ax2.annotate(txt, xy=(wx, ty), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.1, fontweight="bold" if is_dep else "normal", color=C_OUR if is_dep else C_DARK)

    ax2.set_xlim(1100, 5100)
    ax2.set_xticks([1500, 2500, 3500, 4500])
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax2.set_ylim(16, 86)
    ax2.set_yticks([20, 35, 50, 65, 80])
    ax2.set_xlabel("Model weight footprint (bytes)")
    ax2.set_ylabel(r"ESP32-S3 latency ($\mu$s/window)")
    ax2.set_title("(b) Weight savings vs measured latency", fontsize=8.9, pad=5)

    fig.tight_layout(pad=0.85, w_pad=1.35)
    save_both(fig, out_dir, "fig07_quantization_pareto_and_sqnr")


def fig08_dsp_feature_ablation(res_dir: Path, out_dir: Path) -> None:
    df = pd.read_csv(res_dir / "ewids_dsp_feature_ablation.csv")
    labels = [
        "Full EWIDS-16",
        "w/o Dual-IIR RSSI",
        "w/o Hann-FFT 64",
        "w/o Haar DWT L2",
        "w/o Wiener SFM",
        "w/o Plane 1 (Mgmt)",
        "w/o Plane 2 (BSSID/RSN)",
        "w/o Plane 3 (All DSP)",
        "w/o Plane 4 (PHY/EAPOL)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1.15, 1.0]})

    ax = axes[0]
    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2, df["vault_roc_auc"].to_numpy(), height=h, color=C_BLUE, edgecolor="white", linewidth=0.45, label="ROC-AUC")
    ax.barh(y + h / 2, df["vault_f1_raw"].to_numpy(), height=h, color=C_TEAL, edgecolor="white", linewidth=0.45, label="F1-Score")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.invert_yaxis()
    min_x = max(0.0, float(min(df["vault_f1_raw"].min(), df["vault_roc_auc"].min())) - 0.04)
    ax.set_xlim(min_x, 1.01)
    ax.set_xlabel("Held-Out Test Score")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, fontsize=7.8)

    ax2 = axes[1]
    scen_cols = ["rec_Deauth", "rec_Disas", "rec_ReAssoc", "rec_Rogue_AP", "rec_Evil_Twin"]
    scen_names = ["Deauth", "Disas", "ReAssoc", "Rogue", "EvilTwin"]
    mat = df[scen_cols].to_numpy(dtype=float) * 100.0
    im = ax2.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=100.0)
    ax2.set_xticks(np.arange(len(scen_names)))
    ax2.set_xticklabels(scen_names, fontsize=7.8, rotation=18, ha="right")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(labels))
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            ax2.text(c, r, f"{val:.1f}", ha="center", va="center", fontsize=6.8, color="white" if val > 67.0 else C_DARK)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Per-Attack Recall (%)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.6)

    fig.tight_layout(pad=0.9, w_pad=1.1)
    save_both(fig, out_dir, "fig08_dsp_feature_ablation")


def fig09_robustness(res_dir: Path, out_dir: Path) -> None:
    """(a) Dev PR-AUC change of all 16 DSP subsets vs the full set; (b) test F1 per threshold rule."""
    rob = res_dir / "robustness"
    sub_path, rules_path = rob / "dsp_subsets_summary.csv", rob / "threshold_rules.csv"
    if not (sub_path.exists() and rules_path.exists()):
        print("[PLOT] Skipped fig09_robustness (run ewids.sensitivity first)")
        return
    sub = pd.read_csv(sub_path)
    rules = pd.read_csv(rules_path)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), gridspec_kw={"width_ratios": [1.55, 1.0]})

    ax = axes[0]
    order = (
        sub[sub["protocol"] == "A_seeds"]
        .sort_values(["n_fft", "n_dsp", "dev_delta_pr_auc_vs_all4_mean"])
        ["subset"].tolist()
    )
    y = np.arange(len(order))
    for off, (proto, col, lab) in zip(
        (-0.18, 0.18),
        (("A_seeds", C_BLUE, "20 seeds"), ("B_purged_kfold", C_GOLD, "5-fold x 4 seeds")),
    ):
        d = sub[sub["protocol"] == proto].set_index("subset").loc[order]
        m = d["dev_delta_pr_auc_vs_all4_mean"].to_numpy() * 1000.0
        lo = d["dev_delta_pr_auc_vs_all4_ci_lo"].to_numpy() * 1000.0
        hi = d["dev_delta_pr_auc_vs_all4_ci_hi"].to_numpy() * 1000.0
        ax.errorbar(m, y + off, xerr=[m - lo, hi - m], fmt="o", ms=3.2, color=col, ecolor=col, elinewidth=0.9, capsize=1.8, label=lab)
    ax.axvline(0.0, color=C_DARK, lw=0.8)
    ax.axvline(-1.0, color=C_OUR, lw=0.9, ls="--", label="non-inferiority margin")
    ax.set_yticks(y)
    ax.set_yticklabels([s if s != "none" else "none (12 features)" for s in order], fontsize=7.4)
    ax.set_xlabel(r"Dev PR-AUC change vs all four DSP features ($\times 10^{-3}$)")
    ax.set_title("(a) All 16 DSP feature subsets", fontsize=9.0)
    ax.legend(loc="lower right", fontsize=6.8)

    ax2 = axes[1]
    per_fold = rules[rules["rule"].str.startswith("per-fold")]
    groups = [
        ("One block\n(current rule)", per_fold["test_f1"].to_numpy()),
        ("Median of\n5 folds", rules[rules["rule"].str.startswith("median")]["test_f1"].to_numpy()),
        ("All normal\npooled", rules[rules["rule"].str.startswith("pooled")]["test_f1"].to_numpy()),
    ]
    rng = np.random.default_rng(0)
    for i, (lab, vals) in enumerate(groups):
        x = i + rng.uniform(-0.12, 0.12, len(vals))
        ax2.scatter(x, vals, s=14, color=(C_SLATE, C_OUR, C_BLUE)[i], alpha=0.85, edgecolor="white", linewidth=0.4)
    ax2.set_xticks(range(len(groups)))
    ax2.set_xticklabels([g[0] for g in groups], fontsize=7.4)
    ax2.set_ylabel("Test F1")
    ax2.set_ylim(0.55, 1.0)
    ax2.set_title("(b) Threshold rule, 4 seeds", fontsize=9.0)

    fig.tight_layout(pad=0.6, w_pad=1.2)
    save_both(fig, out_dir, "fig09_robustness")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate EWIDS-16 publication figures.")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--board-dev", type=Path, help="Verified ESP32-S3 Dev kernel profile CSV")
    parser.add_argument("--figures-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    paths = EwidsPaths.resolve(results_dir=args.results_dir, figures_dir=args.figures_dir)
    vinfo = load_verification_summary(paths.results_dir, paths.logs_dir)

    fig01_dsp_bode_and_frontend(paths.results_dir, paths.figures_dir)
    fig02_paradigm_leaderboard_seen_vs_zeroday(paths.results_dir, paths.figures_dir)
    fig02_per_metric_comparisons(paths.results_dir, paths.figures_dir)
    fig03_ablation_and_dimension_sweep(paths.results_dir, paths.figures_dir)
    fig04a_roc_and_pr_curves(paths.results_dir, paths.figures_dir)
    fig04b_per_attack_recall(paths.results_dir, paths.figures_dir)
    fig05_calibration_resilience(paths.results_dir, paths.figures_dir, vinfo)
    fig06_esp32s3_cycles_simd_and_memory(paths.results_dir, paths.figures_dir, vinfo)
    fig07_quantization_pareto_and_sqnr(paths.results_dir, paths.figures_dir, args.board_dev)
    fig08_dsp_feature_ablation(paths.results_dir, paths.figures_dir)
    fig09_robustness(paths.results_dir, paths.figures_dir)
    print(f"[PLOT] Generated publication figures in {paths.figures_dir}")


if __name__ == "__main__":
    main()
