#!/usr/bin/env python3
"""EWIDS-16 Blind Feature-Only 1x Real-Time Hardware Replay Verifier.

Streams strictly raw 16-feature float vectors from AWID3 Parquet traces to a flashed
ESP32-S3 via UART (`RWIN`), with ZERO attack labels transmitted to the device.
Compares on-chip EWIDS-16 predictions against ground truth offline and logs
confusion matrix, F1, MCC, per-attack recall, and on-chip latency.

Examples:
    python tools/replay_dataset.py --port COM5 --data-dir /path/to/derived --profile showcase
    python tools/replay_dataset.py --port /dev/ttyACM0 --profile cal_attack
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score

try:
    import serial
except ImportError:
    serial = None

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from ewids.config import EXPECTED_VAULT_SHA256, EwidsPaths
from ewids.features import AWID3_SCENARIOS, EWIDS_16_FEATURES, load_window_parquet


def build_replay_trace(df: pd.DataFrame, profile: str) -> pd.DataFrame:
    """Assemble chronological windows for replay without revealing labels to the MCU."""
    if profile == "full":
        return df.sort_values(["Scenario", "seq_idx"]).reset_index(drop=True)

    parts: list[pd.DataFrame] = []
    if profile == "cal_attack":
        norm_df = df[df["is_attack"] == 0].sort_values("seq_idx").head(16)
        atk_df = df[(df["Scenario"] == "Deauth") & (df["is_attack"] == 1)].sort_values("seq_idx").head(36)
        return pd.concat([norm_df, atk_df], ignore_index=True)

    n_each = 10 if profile == "short" else 16
    for scen in AWID3_SCENARIOS:
        sub = df[df["Scenario"] == scen].sort_values("seq_idx")
        norm = sub[sub["is_attack"] == 0].head(n_each)
        atk = sub[sub["is_attack"] == 1].head(n_each)
        parts.extend([norm, atk])
    return pd.concat(parts, ignore_index=True)


def run_replay(
    port: str,
    baud: int,
    data_dir: Path,
    split: str,
    profile: str,
    pace_ms: float,
    out_dir: Path,
) -> dict[str, object]:
    if serial is None:
        raise RuntimeError("pyserial is required (`pip install pyserial`).")

    split_file = (
        "awid3_sandbox_dev_32f.parquet"
        if split == "dev"
        else "awid3_quarantined_vault_UNTOUCHED.parquet"
    )
    if split == "vault" and hashlib.sha256((data_dir / split_file).read_bytes()).hexdigest().upper() != EXPECTED_VAULT_SHA256:
        raise ValueError("Unexpected vault SHA-256")
    if split == "calibration":
        from ewids.robustness import chronological_split
        _, df_all = chronological_split(load_window_parquet(data_dir / "awid3_train_normal_32f.parquet"))
        if df_all.is_attack.any():
            raise ValueError("Expected only normal calibration windows")
    elif split in ("dev", "vault"):
        df_all = load_window_parquet(data_dir / split_file)
    else:
        raise ValueError("Unknown replay split")
    df_trace = build_replay_trace(df_all, profile)

    out_dir.mkdir(parents=True, exist_ok=True)
    if df_trace.empty or not np.isfinite(df_trace[list(EWIDS_16_FEATURES)].to_numpy()).all():
        raise ValueError("Replay requires nonempty finite features")
    if not np.isfinite(pace_ms) or not 0 <= pace_ms < 30000:
        raise ValueError("Pacing must be below the replay watchdog timeout")
    ser = serial.Serial(baudrate=baud, timeout=0.3, write_timeout=2)
    ser.port = port
    ser.dtr = ser.rts = False
    ser.open()
    time.sleep(0.35)

    def send_and_wait_evt(cmd: str, expected_event: str) -> None:
        ser.write((cmd + "\n").encode("utf-8"))
        ser.flush()
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            raw = ser.readline().decode("utf-8", errors="replace").strip()
            if raw.startswith("@EWIDS_EVT:"):
                event = json.loads(raw[len("@EWIDS_EVT:") :])
                if event.get("evt") == expected_event:
                    return
        raise TimeoutError(f"No {expected_event} acknowledgement for {cmd}")

    rows: list[dict[str, object]] = []
    try:
        send_and_wait_evt("MODE:REPLAY", "MODE_REPLAY")
        send_and_wait_evt("RRESET", "REPLAY_RESET")
        if profile == "cal_attack":
            send_and_wait_evt("RCAL:24", "RCAL_STARTED")

        prev_scen = prev_seq = None
        for idx, row in df_trace.iterrows():
            scen = str(row["Scenario"])
            seq = int(row["seq_idx"])
            if prev_scen is not None and profile != "cal_attack" and (
                scen != prev_scen or seq != prev_seq + 1
            ):
                send_and_wait_evt("RRESET", "REPLAY_RESET")
            prev_scen, prev_seq = scen, seq

            feats = [float(row[col]) for col in EWIDS_16_FEATURES]
            cmd = f"RWIN,{idx}," + ",".join(f"{v:.9g}" for v in feats)
            t0 = time.monotonic()
            ser.write((cmd + "\n").encode("utf-8"))
            ser.flush()

            resp: dict[str, object] | None = None
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if line.startswith("@EWIDS_REPLAY:"):
                    candidate = json.loads(line[len("@EWIDS_REPLAY:") :])
                    if candidate.get("win") != idx or candidate.get("alert") not in (0, 1):
                        raise RuntimeError(f"Invalid acknowledgement at window {idx}: {candidate}")
                    resp = candidate
                    break
                elif line.startswith("@EWIDS_EVT:"):
                    event = json.loads(line[len("@EWIDS_EVT:") :])
                    raise RuntimeError(f"Unexpected event at window {idx}: {event}")
            if resp is None:
                raise TimeoutError(f"ESP32-S3 did not acknowledge RWIN at window index {idx}")

            resp["gt_scenario"] = scen
            resp["gt_is_attack"] = int(row["is_attack"])
            rows.append(resp)

            if pace_ms > 0.0:
                rem = (pace_ms / 1000.0) - (time.monotonic() - t0)
                if rem > 0.0:
                    time.sleep(rem)

    finally:
        replay_failed = sys.exc_info()[0] is not None
        try:
            send_and_wait_evt("MODE:LIVE", "MODE_LIVE")
        except Exception as exc:
            if not replay_failed:
                raise
            print(f"Could not confirm return to LIVE: {exc}", file=sys.stderr)
        finally:
            ser.close()

    df_res = pd.DataFrame(rows)
    df_res.to_csv(out_dir / f"replay_{profile}.csv", index=False)

    y_true = df_res["gt_is_attack"].to_numpy(dtype=int)
    y_pred = df_res["alert"].to_numpy(dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    summary: dict[str, object] = {
        "profile": profile,
        "split": split,
        "windows": len(df_res),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(float(fp / max(1, fp + tn)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "mean_c_fp32_cycles": round(float(df_res["c_fp32"].mean()), 1) if "c_fp32" in df_res.columns else None,
        "mean_fp32_us": round(float(df_res["c_fp32"].mean() / 240.0), 2) if "c_fp32" in df_res.columns else None,
        "cal_rejected_triggered": bool((df_res.get("cal", pd.Series(dtype=str)) == "REJECTED_CONTAM").any()),
    }
    (out_dir / f"replay_{profile}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Blind feature-only UART replay against ESP32-S3.")
    parser.add_argument("--port", type=str, default=os.environ.get("EWIDS_PORT"), required=False)
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--data-dir", type=Path, default=None, help="Derived Parquet directory (or set EWIDS_DATA_DIR).")
    parser.add_argument("--split", choices=["dev", "vault", "calibration"], default="dev")
    parser.add_argument("--profile", choices=["showcase", "short", "full", "cal_attack"], default="showcase")
    parser.add_argument("--pace-ms", type=float, default=250.0, help="Inter-window pacing in ms (250 = 1x real time; 0 = max speed).")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if not args.port:
        raise RuntimeError("Specify --port or set EWIDS_PORT.")
    paths = EwidsPaths.resolve(data_dir=args.data_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = (
        args.out_dir.resolve()
        if args.out_dir
        else (paths.results_dir / "hil_runs" / f"replay_{args.profile}_{stamp}").resolve()
    )
    summary = run_replay(args.port, args.baud, paths.data_dir, args.split, args.profile, args.pace_ms, out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
