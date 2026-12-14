"""Validate and aggregate raw-frame fixture runs without publishing network addresses."""

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CASE_NAMES = ("idle", "mixed", "stress")


def _fmt_duration(seconds: float) -> str:
    if seconds >= 120 and abs(seconds % 60) < 1e-6:
        return f"{int(round(seconds / 60))} min"
    return f"{int(round(seconds))} s"


def read(folder, case, expected_n=None):
    lines = (folder / (case + ".log")).read_text().splitlines()
    records = pd.DataFrame(
        json.loads(s.partition(":")[2]) for s in lines if s.startswith("@EWIDS_TELEM:")
    )
    end = [s for s in lines if s.startswith("@LAB_END:")]
    n = len(records) - 40
    if len(end) != 1 or n < 300 or (expected_n is not None and n != expected_n):
        raise ValueError(f"{case}: incomplete run (n={n}, expected={expected_n})")
    frames, late = map(int, end[0].split(":")[1].split(","))
    np.testing.assert_array_equal(records.win, np.arange(n + 40))
    np.testing.assert_array_equal(
        np.diff(records.win_start_us), np.full(n + 39, 250000)
    )
    if not (records.ch.eq(6) & records.hop.eq(0)).all():
        raise ValueError("Channel mismatch")
    df = records.iloc[40:].reset_index(drop=True)
    if (
        not np.isfinite(df.win_us).all()
        or (df.win_us >= 250000).any()
        or (df.win_us <= 0).any()
    ):
        raise ValueError("Window processing outside deadline")
    if (records[["drops", "shed", "win_ovf"]] != 0).any(axis=None):
        raise ValueError("Receiver queue lost frames")
    row = {
        "case": case,
        "windows": len(df),
        "duration_s": len(df) * 0.25,
        "source_frames_including_warmup": frames,
        "late_including_warmup": late,
        "alerts": int(df.alert.sum()),
        "cal_states": ",".join(sorted(df.cal.unique())),
        "packets": int(df.pkts.sum()),
        "valid": int(df.valid_pkts.sum()),
    }
    for metric in [
        "cpu0_pct",
        "cpu1_pct",
        "temp_c",
        "sram_kb",
        "ram_pct",
        "win_us",
        "dsp_us",
        "gate_us",
        "infer_us",
    ]:
        x = df[metric].dropna().astype(float)
        if not len(x) or not np.all(np.isfinite(x)):
            raise ValueError(metric)
        for label, q in [("min", 0), ("median", 0.5), ("p95", 0.95), ("max", 1)]:
            row[metric + "_" + label] = float(x.quantile(q))
        row[metric + "_n"] = len(x)
    for key in ["drops", "shed", "win_ovf", "rx_discarded"]:
        row[key + "_end"] = int(df[key].iloc[-1])
        row[key + "_start"] = int(records[key].iloc[39])
    return df, row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--windows", type=int, default=None)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)

    prewarm_label = None
    if (args.source / "prewarm.log").is_file():
        pw_df, pw_row = read(args.source, "prewarm")
        prewarm_label = _fmt_duration(pw_row["duration_s"])
        print(
            f"[PREWARM] {pw_row['windows']} windows ({prewarm_label}), "
            f"temp {pw_df.temp_c.iloc[0]:.1f} -> {pw_df.temp_c.iloc[-1]:.1f} C "
            f"(med {pw_row['temp_c_median']:.1f} C)"
        )

    loaded = []
    expected_n = args.windows
    for case in CASE_NAMES:
        df, row = read(args.source, case, expected_n=expected_n)
        if expected_n is None:
            expected_n = row["windows"]
        loaded.append((case, df, row))

    dur_label = _fmt_duration(expected_n * 0.25)
    titles = [
        f"Normal traffic · {dur_label}",
        f"Mixed trace · {dur_label}",
        f"Attack windows · {dur_label}",
    ]

    fig, axes = plt.subplots(
        3, 3, figsize=(12, 6.4), sharex="col", sharey="row", layout="constrained"
    )
    summary = []
    all_temp = np.concatenate([df.temp_c.to_numpy(float) for _, df, _ in loaded])
    all_cpu1 = np.concatenate([df.cpu1_pct.to_numpy(float) for _, df, _ in loaded])
    all_heap = np.concatenate([df.sram_kb.to_numpy(float) for _, df, _ in loaded])

    t_mid = 0.5 * (float(all_temp.min()) + float(all_temp.max()))
    t_half = max(6.0, 0.5 * (float(all_temp.max()) - float(all_temp.min())) + 2.5)
    temp_ylim = (math.floor(t_mid - t_half), math.ceil(t_mid + t_half))
    cpu_ylim = (0.0, max(32.0, math.ceil(float(all_cpu1.max()) + 4.5)))
    heap_med = float(np.median(all_heap))
    heap_ylim = (heap_med - 6.0, heap_med + 6.0)

    for col, (case, df, row) in enumerate(loaded):
        summary.append(row)
        t = (df.win + 1 - 40) / 240.0
        axes[0, col].set_title(
            titles[col],
            color="#00376F",
            weight="bold",
            fontsize=11,
        )
        for i, (key, title, color) in enumerate(
            [
                ("temp_c", "Die temperature (°C)", "#B23A3A"),
                ("cpu1_pct", "CPU load (%)", "#005596"),
                ("sram_kb", "Free heap (KiB)", "#007567"),
            ]
        ):
            ax = axes[i, col]
            if i == 1:
                ax.plot(t, df.cpu0_pct, lw=0.75, color="#CA8327", label="Core 0")
            ax.plot(t, df[key], lw=0.85, color=color, label="Core 1")
            if col == 0:
                ax.set_ylabel(title)
            if i == 2:
                ax.set_xlabel("Elapsed time (min)")
            ax.grid(axis="y", lw=0.5, alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
    axes[0, 0].set_ylim(*temp_ylim)
    axes[1, 0].set_ylim(*cpu_ylim)
    axes[2, 0].set_ylim(*heap_ylim)
    axes[1, 0].legend(loc="best", ncol=2, fontsize=7.5)

    mode_str = (
        f"Pre-warmed ({prewarm_label}) synthetic frame replay"
        if prewarm_label
        else "Offline synthetic frame replay"
    )
    fig.suptitle(
        f"ESP32-S3   /   {mode_str}   •   Channel 6   •   250 ms windows",
        fontsize=12.5,
        color="#00376F",
        weight="bold",
    )
    pd.DataFrame(summary).to_csv(args.output / "raw_matrix.csv", index=False)
    for ext in ("pdf", "png"):
        fig.savefig(args.output / f"fig11_raw_matrix.{ext}", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
