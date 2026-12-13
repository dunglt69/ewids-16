"""Validate and aggregate raw-frame fixture runs without publishing network addresses."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CASES = [("idle", 300), ("mixed", 300), ("stress", 300)]


def read(folder, case, n):
    lines = (folder / (case + ".log")).read_text().splitlines()
    records = pd.DataFrame(
        json.loads(s.partition(":")[2]) for s in lines if s.startswith("@EWIDS_TELEM:")
    )
    end = [s for s in lines if s.startswith("@LAB_END:")]
    if len(end) != 1 or len(records) != 40 + n:
        raise ValueError(f"{case}: incomplete run")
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
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    fig, axes = plt.subplots(
        3, 3, figsize=(12, 6.4), sharex="col", sharey="row", layout="constrained"
    )
    summary = []
    for col, (case, n) in enumerate(CASES):
        df, row = read(args.source, case, n)
        summary.append(row)
        t = (df.win + 1 - 40) / 240
        axes[0, col].set_title(
            ["Normal traffic · 75 s", "Mixed trace · 75 s", "Attack windows · 75 s"][
                col
            ],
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
                ax.plot(t, df.cpu0_pct, lw=0.7, color="#CA8327", label="Core 0")
            ax.plot(t, df[key], lw=0.8, color=color, label="Core 1")
            if col == 0:
                ax.set_ylabel(title)
            if i == 2:
                ax.set_xlabel("Elapsed time (min)")
            ax.grid(axis="y", lw=0.5, alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
    axes[1, 0].legend(loc="best", ncol=2, fontsize=7)
    fig.suptitle(
        "ESP32-S3   /   Offline synthetic frame replay   •   Channel 6   •   250 ms windows",
        fontsize=13,
        color="#00376F",
        weight="bold",
    )
    pd.DataFrame(summary).to_csv(args.output / "raw_matrix.csv", index=False)
    for ext in ("pdf", "png"):
        fig.savefig(args.output / f"fig11_raw_matrix.{ext}", dpi=240)


if __name__ == "__main__":
    main()
