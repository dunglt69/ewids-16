"""Exercise firmware via feature-only UART. Never send labels to the board."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ewids.config import EXPECTED_VAULT_SHA256
from ewids.features import load_window_parquet
from ewids.model import causal_spike_filter
from export_fp32 import COLS, OUT, fit_fp32
from replay_dataset import build_replay_trace, run_replay


def verify(folder, logs, port):
    model, cal, record = fit_fp32(folder)
    files = {
        "dev": "awid3_sandbox_dev_32f.parquet",
        "vault": "awid3_quarantined_vault_UNTOUCHED.parquet",
    }
    baseline = pd.read_csv(OUT.parent / "robustness/normal_only/summary.csv")
    baseline = baseline[
        (baseline.protocol == "seed42") & (baseline.model == "EWIDS-16 original rule")
    ].set_index("split")
    result = {}
    for split in ["calibration", "dev", "vault"]:
        if (
            split == "vault"
            and hashlib.sha256((folder / files[split]).read_bytes()).hexdigest().upper()
            != EXPECTED_VAULT_SHA256
        ):
            raise ValueError("Test hash mismatch")
        frame = (
            cal
            if split == "calibration"
            else build_replay_trace(load_window_parquet(folder / files[split]), "full")
        )
        raw = model.raw_window_score(
            model.scaler.transform(frame[COLS].to_numpy()), "fp32"
        )
        smooth = causal_spike_filter(frame, raw)
        path = logs / split
        print("Checking", split, len(frame), flush=True)
        if port:
            run_replay(port, 115200, folder, split, "full", 0, path)
        data = pd.read_csv(path / "replay_full.csv")
        np.testing.assert_array_equal(data.win, np.arange(len(frame)))
        np.testing.assert_array_equal(data.gt_is_attack, frame.is_attack.astype(int))
        if (
            not data.model.eq("EWIDS-16 FP32").all()
            or not data.tau.astype("float32").eq(record["tau_fp32"]).all()
        ):
            raise ValueError("Unexpected model or threshold")
        if (
            not data.alert.isin([0, 1]).all()
            or not data.c_fp32.between(1, np.iinfo(np.uint32).max).all()
            or not data.c_fp32.mod(1).eq(0).all()
            or not np.isfinite(data[["s_fp32", "smooth", "c_fp32"]].to_numpy()).all()
        ):
            raise ValueError("Invalid telemetry")
        pred = data.alert.to_numpy() == 1
        truth = frame.is_attack.to_numpy(dtype=bool)
        ref = smooth >= record["tau"]
        np.testing.assert_allclose(
            data.s_fp32, raw, rtol=1e-4, atol=2e-4, equal_nan=False
        )
        np.testing.assert_allclose(
            data.smooth, smooth, rtol=1e-4, atol=2e-4, equal_nan=False
        )
        np.testing.assert_array_equal(
            data.smooth.to_numpy(dtype="float32") >= record["tau_fp32"], pred
        )
        mismatches = int((pred != ref).sum())
        if split == "calibration":
            if pred.sum() != record["cal_fp"]:
                raise ValueError("Device calibration budget exceeded")
        if mismatches:
            raise ValueError(f"{split}: {mismatches} mismatches")
        tp = int((truth & pred).sum())
        fp = int((~truth & pred).sum())
        fn = int((truth & ~pred).sum())
        result[split] = {
            "n": len(data),
            "tp": tp,
            "tn": int((~truth & ~pred).sum()),
            "fp": fp,
            "fn": fn,
            "f1": 2 * tp / (2 * tp + fp + fn) if truth.any() else None,
            "mismatches": mismatches,
            "max_abs_error": float(abs(data.smooth - smooth).max()),
            "median_infer_us": float(data.c_fp32.median() / 240),
            "p95_infer_us": float(data.c_fp32.quantile(0.95) / 240),
        }
        if split != "calibration":
            old = baseline.loc["Dev" if split == "dev" else "Test"]
            if fp > old.fp or result[split]["f1"] + 1e-12 < old.f1:
                raise ValueError(f"{split}: regression versus original INT16")
        print(result[split], flush=True)
    # A new replay must not overwrite the published hardware measurements.
    (logs / "parity.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("logs", type=Path)
    p.add_argument("--port", help="Omit to verify previously captured CSV files")
    args = p.parse_args()
    verify(args.folder, args.logs, args.port)
