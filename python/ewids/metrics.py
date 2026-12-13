"""Comprehensive detection performance and quantization fidelity metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from ewids.features import WINDOW_SEC


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> float:
    """Return maximum achievable recall (TPR) subject to FPR <= max_fpr."""
    fpr, tpr, _ = roc_curve(y_true, scores)
    valid = np.where(fpr <= max_fpr + 1e-12)[0]
    return float(np.max(tpr[valid])) if len(valid) > 0 else 0.0


def compute_sqnr_db(ref: np.ndarray, approx: np.ndarray) -> float:
    """Signal-to-Quantization-Noise Ratio (dB) of quantized anomaly scores vs FP32."""
    err = ref - approx
    err_power = float(np.sum(err * err))
    if err_power <= 1e-30:
        return float("inf")
    sig_power = float(np.sum(ref * ref))
    return float(10.0 * np.log10(sig_power / err_power))


def compute_detection_latency_ms(
    df_eval: pd.DataFrame,
    y_hat: np.ndarray,
) -> dict[str, float]:
    """Compute onset-to-first-alert latency (in ms) across contiguous attack episodes."""
    df_eval = df_eval.reset_index(drop=True)
    y_hat = np.asarray(y_hat)
    if y_hat.shape != (len(df_eval),):
        raise ValueError("Expected one prediction per row")
    latencies_wins: list[int] = []
    detected_episodes = 0
    total_episodes = 0

    for _, grp in df_eval.groupby("Scenario", sort=False):
        sub = grp.sort_values("seq_idx")
        idx = sub.index.to_numpy()
        y_true = sub["is_attack"].to_numpy(dtype=int)
        seq = sub["seq_idx"].to_numpy(dtype=int)
        pred = y_hat[idx]

        i = 0
        n = len(y_true)
        while i < n:
            if y_true[i] == 1:
                total_episodes += 1
                ep_start = i
                j = i + 1
                while j < n and y_true[j] == 1 and seq[j] == seq[j - 1] + 1:
                    j += 1
                hits = np.flatnonzero(pred[ep_start:j] == 1)
                if len(hits) > 0:
                    detected_episodes += 1
                    latencies_wins.append(int(hits[0]))
                i = j
            else:
                i += 1

    if not latencies_wins:
        return {
            "episodes_detected": 0.0,
            "episodes_total": float(total_episodes),
            "mean_detect_latency_ms": float("nan"),
            "median_detect_latency_ms": float("nan"),
            "p95_detect_latency_ms": float("nan"),
        }

    # +1 window accounts for causal 250 ms aggregation boundary of the first triggering window
    lat_ms = (np.asarray(latencies_wins, dtype=np.float64) + 1.0) * (WINDOW_SEC * 1000.0)
    return {
        "episodes_detected": float(detected_episodes),
        "episodes_total": float(total_episodes),
        "mean_detect_latency_ms": float(np.mean(lat_ms)),
        "median_detect_latency_ms": float(np.median(lat_ms)),
        "p95_detect_latency_ms": float(np.percentile(lat_ms, 95)),
    }


def evaluate_predictions(
    df_eval: pd.DataFrame,
    scores: np.ndarray,
    tau: float,
    boundary_keys: set[tuple[str, int]],
) -> dict[str, float]:
    """Evaluate raw unmodified AWID3 labels alongside boundary-audited & latency metrics."""
    df_eval = df_eval.reset_index(drop=True)
    scores = np.asarray(scores)
    if scores.shape != (len(df_eval),) or not np.isfinite(scores).all() or not np.isfinite(tau):
        raise ValueError("Expected a finite threshold and one finite score per row")
    y_raw = df_eval["is_attack"].to_numpy(dtype=int)
    y_hat = (scores >= tau).astype(int)

    per_scen_rec: dict[str, float] = {}
    per_scen_f1: dict[str, float] = {}
    for scen, grp in df_eval.groupby("Scenario", sort=False):
        idx = grp.index.to_numpy()
        per_scen_rec[str(scen)] = float(recall_score(y_raw[idx], y_hat[idx], zero_division=0))
        per_scen_f1[str(scen)] = float(f1_score(y_raw[idx], y_hat[idx], zero_division=0))

    is_boundary = np.array(
        [(str(row.Scenario), int(row.seq_idx)) in boundary_keys for row in df_eval.itertuples()],
        dtype=bool,
    )
    y_audited = np.where(is_boundary, 1, y_raw)

    n_pos = int(np.sum(y_raw == 1))
    n_neg = int(np.sum(y_raw == 0))
    tp_raw = int(np.sum((y_hat == 1) & (y_raw == 1)))
    tn_raw = int(np.sum((y_hat == 0) & (y_raw == 0)))
    fp_raw = int(np.sum((y_hat == 1) & (y_raw == 0)))
    fn_raw = int(np.sum((y_hat == 0) & (y_raw == 1)))
    acc_raw = float((tp_raw + tn_raw) / max(1, n_pos + n_neg))
    tpr_raw = float(tp_raw / max(1, n_pos))
    tnr_raw = float(tn_raw / max(1, n_neg))
    fpr_raw = float(fp_raw / max(1, n_neg))
    fnr_raw = float(fn_raw / max(1, n_pos))
    bal_acc_raw = 0.5 * (tpr_raw + tnr_raw)
    # 14,400 non-overlapping 250 ms windows per hour
    est_fa_per_hour = fpr_raw * (3600.0 / WINDOW_SEC)

    lat = compute_detection_latency_ms(df_eval, y_hat)

    return {
        "roc_auc_raw": float(roc_auc_score(y_raw, scores)),
        "pr_auc_raw": float(average_precision_score(y_raw, scores)),
        "recall_at_1pct_fpr": recall_at_fpr(y_raw, scores, 0.01),
        "accuracy_raw": acc_raw,
        "balanced_accuracy_raw": bal_acc_raw,
        "specificity_raw": tnr_raw,
        "f1_raw": float(f1_score(y_raw, y_hat, zero_division=0)),
        "macro_scenario_f1_raw": float(np.mean(list(per_scen_f1.values()))),
        "precision_raw": float(precision_score(y_raw, y_hat, zero_division=0)),
        "recall_raw": tpr_raw,
        "mcc_raw": float(matthews_corrcoef(y_raw, y_hat)),
        "fpr_raw": fpr_raw,
        "fnr_raw": fnr_raw,
        "tp_raw": tp_raw,
        "tn_raw": tn_raw,
        "fp_count_raw": fp_raw,
        "fn_raw": fn_raw,
        "est_fa_per_hour_raw": est_fa_per_hour,
        "f1_boundary_audited": float(f1_score(y_audited, y_hat, zero_division=0)),
        "fpr_outside_boundary": float(np.mean(y_hat[(y_raw == 0) & (~is_boundary)])),
        "fp_outside_boundary": int(np.sum((y_hat == 1) & (y_raw == 0) & (~is_boundary))),
        "mean_detect_latency_ms": lat["mean_detect_latency_ms"],
        "median_detect_latency_ms": lat["median_detect_latency_ms"],
        "p95_detect_latency_ms": lat["p95_detect_latency_ms"],
        "episodes_detected": lat["episodes_detected"],
        "episodes_total": lat["episodes_total"],
        "rec_Deauth": per_scen_rec.get("Deauth", 0.0),
        "rec_Disas": per_scen_rec.get("Disas", 0.0),
        "rec_ReAssoc": per_scen_rec.get("(Re)Assoc", 0.0),
        "rec_Rogue_AP": per_scen_rec.get("Rogue_AP", 0.0),
        "rec_Evil_Twin": per_scen_rec.get("Evil_Twin", 0.0),
    }
