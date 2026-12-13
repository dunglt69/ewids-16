#!/usr/bin/env python3
"""EWIDS-16 Hardware-in-the-Loop (HIL) & Live-RF Telemetry Profiler.

Captures structured `@EWIDS_TELEM:` JSONL streams from a flashed ESP32-S3 over USB-Serial/UART,
computes performance & computational metrics (CPU%, DSP/inference latency, SRAM/stack HWM,
die temperature, 2.4 GHz FCS interference, SPSC drops, alert & false-alarm rates), and renders
a 4-panel publication-grade telemetry report (`hil_telemetry_profile.pdf/.png`).

Examples:
    python tools/hil_profiler.py --port COM5 --duration-s 300 --label office_clean_hop
    python tools/hil_profiler.py --port /dev/ttyACM0 --channel 6 --duration-s 180 --label ble_stress
    python tools/hil_profiler.py --from-jsonl results/hil_runs/demo/telemetry.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

TELEM_PREFIX = "@EWIDS_TELEM:"
EVT_PREFIX = "@EWIDS_EVT:"

C_OUR = "#C84B31"
C_BLUE = "#0072B2"
C_TEAL = "#2A9D8F"
C_GOLD = "#D9822B"
C_DARK = "#1F2937"


def resolve_serial_port(cli_port: str | None) -> str:
    if cli_port:
        return cli_port
    env_port = os.environ.get("EWIDS_PORT")
    if env_port:
        return env_port
    if list_ports is not None:
        ports = list(list_ports.comports())
        if len(ports) == 1:
            return str(ports[0].device)
        if len(ports) > 1:
            names = ", ".join(f"{p.device} ({p.description})" for p in ports)
            raise RuntimeError(f"Multiple serial ports detected ({names}). Specify --port or EWIDS_PORT.")
    raise RuntimeError("No serial port specified or detected. Pass --port or set EWIDS_PORT.")


def capture_live_telemetry(
    port: str,
    baud: int,
    duration_s: float,
    channel: int | None,
    hop: bool | None,
    dwell_wins: int | None,
    calibrate_wins: int | None,
    out_dir: Path,
    cooldown_s: float = 300.0,
    reset_cool_s: float = 0.0,
) -> Path:
    if serial is None:
        raise RuntimeError("pyserial is required for live capture. Install via `pip install pyserial`.")

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "telemetry.jsonl"
    raw_log_path = out_dir / "serial_raw.log"

    ser = serial.Serial(baudrate=baud, timeout=0.25)
    ser.port = port
    if reset_cool_s:
        # The Espressif automatic-reset circuit connects RTS to EN.
        ser.dtr = False
        ser.rts = False
    ser.open()

    def send_cmd(cmd: str) -> None:
        ser.write((cmd.strip() + "\n").encode("utf-8"))
        ser.flush()
        time.sleep(0.12)

    try:
        boot_status_pending = bool(reset_cool_s)
        if reset_cool_s:
            print(f"[HIL] Holding ESP32 in reset for {reset_cool_s:g}s before boot capture")
            ser.rts = True
            time.sleep(0.35)
            ser.reset_input_buffer()
            reset_start = time.monotonic()
            reset_utc = datetime.now(timezone.utc).isoformat()
            while time.monotonic() - reset_start < reset_cool_s:
                if ser.read(ser.in_waiting or 1):
                    raise RuntimeError("UART active during reset. Verify RTS-to-EN support on the selected port.")
            ser.rts = False
            (out_dir / "reset_cooldown.json").write_text(json.dumps({
                "port": port,
                "reset_hold_s": round(time.monotonic() - reset_start, 3),
                "hold_started_utc": reset_utc,
                "reset_released_utc": datetime.now(timezone.utc).isoformat(),
            }, indent=2) + "\n", encoding="utf-8")
        else:
            time.sleep(0.35)
            send_cmd("MODE:LIVE")
            if dwell_wins is not None:
                send_cmd(f"DWELL:{dwell_wins}")
            if channel is not None:
                send_cmd(f"CH:{channel}")
            elif hop is not None:
                send_cmd("HOP:ON" if hop else "HOP:OFF")
            send_cmd("STATUS")

        if cooldown_s > 0:
            print(f"[HIL] Recording pre-measurement temperature for {cooldown_s:g}s")
            cooldown_start = time.monotonic()
            with (out_dir / "cooldown_telemetry.jsonl").open("w", encoding="utf-8") as cooldown_log:
                while time.monotonic() - cooldown_start < cooldown_s:
                    line = ser.readline().decode("utf-8", errors="replace").strip()
                    if line.startswith(TELEM_PREFIX):
                        try:
                            rec = json.loads(line[len(TELEM_PREFIX) :])
                        except json.JSONDecodeError:
                            continue
                        cooldown_log.write(json.dumps({
                            "host_elapsed_s": time.monotonic() - cooldown_start,
                            "win": rec.get("win"),
                            "temp_c": rec.get("temp_c"),
                        }) + "\n")
        if calibrate_wins is not None:
            send_cmd(f"CAL:{calibrate_wins}")

        t_start = time.monotonic()
        n_records = 0
        print(f"[HIL] Capturing from {port} @ {baud} baud for {duration_s:.0f}s -> {out_dir}")

        with (
            open(jsonl_path, "w", encoding="utf-8") as f_jsonl,
            open(raw_log_path, "w", encoding="utf-8") as f_raw,
        ):
            while (time.monotonic() - t_start) < duration_s:
                if boot_status_pending and time.monotonic() - t_start >= 4.0:
                    send_cmd("STATUS")
                    boot_status_pending = False
                line_bytes = ser.readline()
                if not line_bytes:
                    continue
                line = line_bytes.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                f_raw.write(line + "\n")
                if line.startswith(EVT_PREFIX):
                    print(f"[EVT] {line[len(EVT_PREFIX):]}")
                elif line.startswith(TELEM_PREFIX):
                    payload = line[len(TELEM_PREFIX) :]
                    try:
                        rec = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    rec["host_elapsed_s"] = round(time.monotonic() - t_start, 3)
                    rec["host_utc"] = datetime.now(timezone.utc).isoformat()
                    f_jsonl.write(json.dumps(rec) + "\n")
                    n_records += 1
                    if n_records % 20 == 0:
                        temp_c = rec.get("temp_c")
                        temp_display = f"{temp_c:.1f}C" if temp_c is not None else "unavailable"
                        print(
                            f"[HIL] t={rec['host_elapsed_s']:6.1f}s | win={rec.get('win')} "
                            f"ch={rec.get('ch')} aps={rec.get('aps')} pkts={rec.get('pkts')} "
                            f"smooth={rec.get('smooth')} cpu0_pct={rec.get('cpu0_pct')} "
                            f"cpu1_pct={rec.get('cpu1_pct')} sram_kb={rec.get('sram_kb')} "
                            f"temp={temp_display} atk={rec.get('atk')}"
                        )
        print(f"[HIL] Capture complete: {n_records} telemetry windows saved to {jsonl_path}")
    finally:
        if reset_cool_s:
            ser.rts = False
        ser.close()

    return jsonl_path


def summarize_and_plot(jsonl_path: Path, out_dir: Path, label: str) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    if not records:
        raise RuntimeError(f"No @EWIDS_TELEM records found in {jsonl_path}")

    flat_rows = [{k: v for k, v in r.items() if k != "x16"} for r in records]
    df = pd.DataFrame(flat_rows)
    df.to_csv(out_dir / "telemetry.csv", index=False)

    n_wins = len(df)
    gaps = df["win"].diff() if "win" in df.columns else None
    missing_windows = int((gaps[gaps > 1] - 1).sum()) if gaps is not None else None
    discontinuities = int((gaps <= 0).sum()) if gaps is not None else None
    timestamps = df.get("win_start_us")
    regular_timing = bool(timestamps is not None and timestamps.notna().all() and
                          (timestamps.diff().iloc[1:] == 250_000).all())
    host_times = df.get("host_elapsed_s")
    observed_span_s = (
        float(host_times.iloc[-1] - host_times.iloc[0])
        if host_times is not None and host_times.notna().all() and host_times.is_monotonic_increasing
        else None
    )
    alert = df["alert"].astype(bool) if "alert" in df.columns else None
    confirmed_windows = int(alert.sum()) if alert is not None else None
    raw_windows = int(df["raw_alert"].sum()) if "raw_alert" in df.columns else None
    observed_onsets = None
    if alert is not None and gaps is not None:
        observed_onsets = int((alert & ~alert.shift(fill_value=False) & gaps.eq(1)).sum())

    def stats(col: str) -> dict[str, float] | None:
        if col not in df.columns:
            return None
        arr = df[col].to_numpy(dtype=float)
        arr = arr[np.isfinite(arr)]
        if not arr.size:
            return None
        return {
            "mean": round(float(np.mean(arr)), 3),
            "p50": round(float(np.median(arr)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3),
            "max": round(float(np.max(arr)), 3),
            "min": round(float(np.min(arr)), 3),
        }

    def counter_delta(col: str) -> int | None:
        if col not in df.columns or discontinuities:
            return None
        first, last = df[col].iloc[[0, -1]]
        return int(last - first) if pd.notna(first) and pd.notna(last) and last >= first else None

    alert_onsets_per_hour = None
    if observed_onsets is not None and not missing_windows and not discontinuities and regular_timing and n_wins > 1:
        alert_onsets_per_hour = round(observed_onsets * 3600.0 / ((n_wins - 1) * 0.25), 2)

    summary: dict[str, Any] = {
        "label": label,
        "windows_captured": n_wins,
        "host_observed_span_s": observed_span_s,
        "unobserved_window_ids": missing_windows,
        "window_id_resets_or_duplicates": discontinuities,
        "detection": {
            "confirmed_alert_windows": confirmed_windows,
            "raw_alert_windows": raw_windows,
            "confirmed_alert_window_pct": round(100.0 * confirmed_windows / n_wins, 4)
            if confirmed_windows is not None else None,
            "observed_alert_onsets": observed_onsets,
            "alert_onsets_per_hour_if_benign": alert_onsets_per_hour,
            "smooth_score": stats("smooth"),
            "active_aps": stats("aps"),
            "pkts_per_window": stats("pkts"),
            "rx_pps_mean": round(float(df["pkts"].mean() * 4.0), 1) if "pkts" in df.columns else 0.0,
        },
        "compute_and_resources": {
            "dsp_us": stats("dsp_us"),
            "gate_us": stats("gate_us"),
            "infer_us": stats("infer_us"),
            "total_window_us": stats("win_us"),
            "core0_cpu_pct": stats("cpu0_pct"),
            "core1_cpu_pct": stats("cpu1_pct"),
            "sram_free_kb": stats("sram_kb"),
            "sram_min_kb": round(float(df["sram_min_kb"].min()), 2) if "sram_min_kb" in df.columns else None,
            "stack_hwm_core1_bytes": int(df["stk_core1_b"].min()) if "stk_core1_b" in df.columns else None,
            "stack_hwm_ux_bytes": int(df["stk_ux_b"].min()) if "stk_ux_b" in df.columns else None,
            "die_temp_c": stats("temp_c"),
            "fcs_fail_pct": stats("fcs_pct"),
            "spsc_drops_delta": counter_delta("drops"),
            "flood_shed_delta": counter_delta("shed"),
            "rx_discarded_delta": counter_delta("rx_discarded"),
        },
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    render_profile_figure(df, out_dir, label)
    return summary


def render_profile_figure(df: pd.DataFrame, out_dir: Path, label: str) -> None:
    t_s = (
        df["host_elapsed_s"].to_numpy(dtype=float)
        if "host_elapsed_s" in df.columns
        else np.arange(len(df), dtype=float) * 0.25
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.18,
            "font.size": 9.5,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2), sharex=True)

    # Panel A: Anomaly score vs threshold
    ax = axes[0, 0]
    if "smooth" in df.columns:
        ax.plot(t_s, df["smooth"], color=C_BLUE, lw=1.3, label="Smoothed Score")
    if "tau" in df.columns:
        ax.axhline(float(df["tau"].iloc[-1]), color=C_OUR, ls="--", lw=1.2, label=r"Threshold $\tau$")
    if "alert" in df.columns and df["alert"].sum() > 0:
        m = df["alert"].to_numpy(dtype=int) == 1
        if "smooth" in df.columns:
            ax.scatter(t_s[m], df["smooth"].to_numpy()[m], color=C_OUR, s=18, zorder=4, label="Confirmed Alert")
    ax.set_ylabel("EWIDS-16 Score")
    ax.set_title(f"Anomaly Score ({label})", fontsize=9.8)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper right", fontsize=7.6, frameon=False)

    # Panel B: Core 0 & Core 1 CPU Utilization + Window Compute Latency
    ax = axes[0, 1]
    if "cpu0_pct" in df.columns:
        ax.plot(t_s, df["cpu0_pct"], color=C_GOLD, lw=1.2, label="Core 0 CPU (%)")
    if "cpu1_pct" in df.columns:
        ax.plot(t_s, df["cpu1_pct"], color=C_TEAL, lw=1.2, label="Core 1 CPU (%)")
    ax.set_ylabel("CPU Utilization (%)")
    ax.set_title("Dual-Core CPU Load & Core 1 Latency", fontsize=9.8)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", fontsize=7.6, frameon=False)
    if "win_us" in df.columns:
        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.plot(t_s, df["win_us"], color=C_OUR, lw=1.0, alpha=0.75, ls=":", label=r"Core 1 ($\mu$s)")
        ax_r.set_ylabel(r"Window Compute ($\mu$s)", color=C_OUR)
        ax_r.tick_params(axis="y", labelcolor=C_OUR)

    # Panel C: Internal SRAM Free & Minimum High-Water Mark
    ax = axes[1, 0]
    if "sram_kb" in df.columns:
        ax.plot(t_s, df["sram_kb"], color=C_BLUE, lw=1.3, label="Free Internal SRAM")
    if "sram_min_kb" in df.columns:
        ax.plot(t_s, df["sram_min_kb"], color=C_OUR, lw=1.1, ls="--", label="Min Free SRAM HWM")
    ax.set_xlabel("Elapsed Time (s)")
    ax.set_ylabel("Internal SRAM (KB)")
    ax.set_title("Memory Headroom & Leak Stability", fontsize=9.8)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower left", fontsize=7.6, frameon=False)

    # Panel D: Die Temperature & 2.4 GHz FCS Interference
    ax = axes[1, 1]
    if "temp_c" in df.columns and df["temp_c"].notna().any():
        ax.plot(t_s, pd.to_numeric(df["temp_c"], errors="coerce"), color=C_OUR, lw=1.3, label="SoC Die Temp (C)")
    ax.set_xlabel("Elapsed Time (s)")
    ax.set_ylabel("Die Temp (C)", color=C_OUR)
    ax.tick_params(axis="y", labelcolor=C_OUR)
    ax.set_title("Thermal & 2.4 GHz RF Interference", fontsize=9.8)
    if "fcs_pct" in df.columns:
        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.fill_between(t_s, 0, df["fcs_pct"], color=C_GOLD, alpha=0.25, label="FCS Fail (%)")
        ax_r.set_ylabel("FCS Error Rate (%)", color=C_GOLD)
        ax_r.tick_params(axis="y", labelcolor=C_GOLD)

    fig.tight_layout(pad=0.9)
    fig.savefig(out_dir / "hil_telemetry_profile.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "hil_telemetry_profile.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[HIL] Rendered {out_dir / 'hil_telemetry_profile.png'} & .pdf")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="ESP32-S3 live-RF hardware telemetry profiler.")
    parser.add_argument("--port", type=str, default=None, help="Serial port (or set EWIDS_PORT).")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate.")
    parser.add_argument("--duration-s", type=float, default=120.0, help="Capture duration in seconds.")
    parser.add_argument("--cooldown-s", type=float, default=300.0, help="Pre-measurement observation in seconds (0–900).")
    parser.add_argument("--reset-cool-s", type=float, default=0.0,
                        help="Hold an RTS-to-EN board in reset before capture from boot (0–900 seconds).")
    parser.add_argument("--label", type=str, default="live_rf_profile", help="Run label for logs and plots.")
    parser.add_argument("--channel", type=int, default=None, help="Lock to a specific 2.4 GHz Wi-Fi channel (1..13).")
    parser.add_argument("--hop", choices=["on", "off"], default=None, help="Enable or disable channel hopping.")
    parser.add_argument("--dwell-wins", type=int, default=None, help="Dwell windows per channel (1..40; 4 = 1.0 s).")
    parser.add_argument("--calibrate-wins", type=int, default=None, help="Trigger CAL:N clean calibration before logging.")
    parser.add_argument("--from-jsonl", type=Path, default=None, help="Offline mode: summarize & plot an existing telemetry.jsonl.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for CSV, JSONL, summary, and plots.")
    args = parser.parse_args(argv)
    if not np.isfinite(args.duration_s) or args.duration_s <= 0 or not 0 <= args.cooldown_s <= 900:
        parser.error("Expected positive --duration-s and --cooldown-s between 0 and 900.")
    if not 0 <= args.reset_cool_s <= 900:
        parser.error("Expected --reset-cool-s between 0 and 900.")
    if args.reset_cool_s and (
        args.cooldown_s or args.channel is not None or args.hop is not None
        or args.dwell_wins is not None or args.calibrate_wins is not None
        or args.from_jsonl is not None
    ):
        parser.error("Reset-cooled boot capture uses firmware defaults. Pass --cooldown-s 0 without radio or replay overrides.")

    repo_root = Path(__file__).resolve().parents[1]
    if args.from_jsonl is not None:
        jsonl_path = args.from_jsonl.resolve()
        out_dir = args.out_dir.resolve() if args.out_dir else jsonl_path.parent
        summary = summarize_and_plot(jsonl_path, out_dir, args.label)
        print(json.dumps(summary, indent=2))
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        args.out_dir.resolve()
        if args.out_dir
        else (repo_root / "results" / "hil_runs" / f"{args.label}_{stamp}").resolve()
    )
    port = resolve_serial_port(args.port)
    hop_flag = None if args.hop is None else (args.hop == "on")
    jsonl_path = capture_live_telemetry(
        port=port,
        baud=args.baud,
        duration_s=args.duration_s,
        channel=args.channel,
        hop=hop_flag,
        dwell_wins=args.dwell_wins,
        calibrate_wins=args.calibrate_wins,
        out_dir=out_dir,
        cooldown_s=args.cooldown_s,
        reset_cool_s=args.reset_cool_s,
    )
    summary = summarize_and_plot(jsonl_path, out_dir, args.label)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
