"""Multi-seed and purged blocked k-fold robustness evaluation for EWIDS-16.

Protocol (see results/robustness/PROTOCOL.md, locked before execution):
  A. 20 seeds on the fixed chronological Fit/Val split: EWIDS-16 (FP32, PTQ/QAT INT16, INT8),
     component ablation, DSP/feature-plane ablation, seeded and deterministic baselines,
     supervised models (seen attacks and family-held-out LOASO).
  B. Purged blocked 5-fold CV over normal training traces x 4 seeds: EWIDS-16, DSP/plane
     ablation, and four reference baselines.

Dev is the selection set; the held-out test set is the confirmation set.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.svm import OneClassSVM

from ewids.baselines import (
    copod_score,
    deep_svdd_fit_and_score,
    ecod_score,
    hbos_score,
    kitnet_fit_and_score,
    mcm_fit_and_score,
    vime_fit_and_score,
)
from ewids.benchmark import compute_sha256
from ewids.config import (
    EXPECTED_VAULT_SHA256,
    PURGE_GAP_WINDOWS,
    EwidsPaths,
    new_results_dir,
)
from ewids.features import EWIDS_16_FEATURES, load_window_parquet
from ewids.metrics import evaluate_predictions
from ewids.model import (
    EWIDSDetector,
    causal_median3_filter,
    causal_spike_filter,
    train_denoising_autoencoder,
)

METRIC_KEYS = (
    "roc_auc_raw",
    "pr_auc_raw",
    "recall_at_1pct_fpr",
    "accuracy_raw",
    "balanced_accuracy_raw",
    "specificity_raw",
    "precision_raw",
    "recall_raw",
    "f1_raw",
    "mcc_raw",
    "fpr_raw",
    "fnr_raw",
    "fp_count_raw",
    "fn_raw",
    "rec_Deauth",
    "rec_Disas",
    "rec_ReAssoc",
    "rec_Rogue_AP",
    "rec_Evil_Twin",
)

DSP_ABLATION_SPECS: list[tuple[str, list[str]]] = [
    ("Full EWIDS-16", list(EWIDS_16_FEATURES)),
    ("w/o Dual-IIR RSSI", [c for c in EWIDS_16_FEATURES if c != "rssi_dual_iir_res"]),
    ("w/o Hann-FFT 64", [c for c in EWIDS_16_FEATURES if c != "beacon_fft_comb_ratio"]),
    ("w/o Haar DWT L2", [c for c in EWIDS_16_FEATURES if c != "haar_dwt_burst_ratio"]),
    ("w/o Wiener SFM", [c for c in EWIDS_16_FEATURES if c != "psd_spectral_flatness"]),
    ("w/o Plane 1 (Mgmt)", [c for c in EWIDS_16_FEATURES if c not in EWIDS_16_FEATURES[0:4]]),
    ("w/o Plane 2 (BSSID/RSN/TSF)", [c for c in EWIDS_16_FEATURES if c not in EWIDS_16_FEATURES[4:8]]),
    ("w/o Plane 3 (All DSP)", [c for c in EWIDS_16_FEATURES if c not in EWIDS_16_FEATURES[8:12]]),
    ("w/o Plane 4 (PHY/NAV/EAPOL)", [c for c in EWIDS_16_FEATURES if c not in EWIDS_16_FEATURES[12:16]]),
]

FAMILY_HOLDOUT: dict[tuple[str, ...], list[str]] = {
    ("Deauth", "Disas"): ["Deauth", "Disas"],
    ("(Re)Assoc",): ["(Re)Assoc"],
    ("Rogue_AP", "Evil_Twin"): ["Rogue_AP", "Evil_Twin"],
}


# ---------------------------------------------------------------------------
# Data loading and splits
# ---------------------------------------------------------------------------


def load_frames(paths: EwidsPaths) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, set[tuple[str, int]]]:
    test_path = paths.data_dir / "awid3_quarantined_vault_UNTOUCHED.parquet"
    if compute_sha256(test_path) != EXPECTED_VAULT_SHA256:
        raise RuntimeError("Held-out test file SHA-256 mismatch.")
    df_tn = load_window_parquet(paths.data_dir / "awid3_train_normal_32f.parquet")
    df_dev = load_window_parquet(paths.data_dir / "awid3_sandbox_dev_32f.parquet")
    df_test = load_window_parquet(test_path)
    boundary: set[tuple[str, int]] = set()
    audit = paths.data_dir / "awid3_boundary_transition_audit.csv"
    if audit.exists():
        for row in pd.read_csv(audit).itertuples():
            boundary.add((str(row.Scenario), int(row.seq_idx)))
    return df_tn, df_dev, df_test, boundary


def chronological_split(df_tn: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identical to the main benchmark: first 75% fit, 60-window purge, remainder validation."""
    fit_parts, val_parts = [], []
    for _, grp in df_tn.sort_values("seq_idx").groupby("Scenario", sort=False):
        n_fit = int(0.75 * len(grp))
        fit_parts.append(grp.iloc[:n_fit])
        val_parts.append(grp.iloc[n_fit + PURGE_GAP_WINDOWS :])
    return pd.concat(fit_parts, ignore_index=True), pd.concat(val_parts, ignore_index=True)


def purged_block_folds(df_tn: pd.DataFrame, k: int = 5) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Blocked k-fold per trace with a 60-window purge on both sides of the validation block."""
    folds: list[tuple[list[pd.DataFrame], list[pd.DataFrame]]] = [([], []) for _ in range(k)]
    for _, grp in df_tn.sort_values("seq_idx").groupby("Scenario", sort=False):
        grp = grp.reset_index(drop=True)
        edges = np.linspace(0, len(grp), k + 1).astype(int)
        for f in range(k):
            lo, hi = edges[f], edges[f + 1]
            val = grp.iloc[lo:hi]
            keep = np.ones(len(grp), dtype=bool)
            keep[max(0, lo - PURGE_GAP_WINDOWS) : min(len(grp), hi + PURGE_GAP_WINDOWS)] = False
            folds[f][0].append(grp.iloc[np.flatnonzero(keep)])
            folds[f][1].append(val)
    out = []
    for fit_parts, val_parts in folds:
        out.append((pd.concat(fit_parts, ignore_index=True), pd.concat(val_parts, ignore_index=True)))
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def tau_rule(val_scores: np.ndarray) -> float:
    return float(np.quantile(val_scores, 0.995) + 0.75 * np.std(val_scores))


def metrics_row(
    run: dict[str, object],
    family: str,
    config: str,
    split: str,
    m: dict[str, float],
) -> dict[str, object]:
    row: dict[str, object] = dict(run)
    row.update({"family": family, "config": config, "split": split})
    for key in METRIC_KEYS:
        row[key] = m.get(key, np.nan)
    return row


class RunRecorder:
    def __init__(self, df_dev: pd.DataFrame, df_test: pd.DataFrame, boundary: set[tuple[str, int]]) -> None:
        self.df_dev = df_dev
        self.df_test = df_test
        self.boundary = boundary
        self.rows: list[dict[str, object]] = []
        self.test_scores: dict[tuple[str, str, int], np.ndarray] = {}

    def add_unsupervised(
        self,
        run: dict[str, object],
        family: str,
        config: str,
        df_val: pd.DataFrame,
        s_val: np.ndarray,
        s_dev: np.ndarray,
        s_test: np.ndarray,
        filt: str = "asym",
        tau: float | None = None,
        keep_scores: bool = False,
    ) -> None:
        if filt == "asym":
            s_val = causal_spike_filter(df_val, s_val)
            s_dev = causal_spike_filter(self.df_dev, s_dev)
            s_test = causal_spike_filter(self.df_test, s_test)
        elif filt == "median3":
            s_val = causal_median3_filter(df_val, s_val)
            s_dev = causal_median3_filter(self.df_dev, s_dev)
            s_test = causal_median3_filter(self.df_test, s_test)
        thr = tau_rule(s_val) if tau is None else tau
        self.rows.append(metrics_row(run, family, config, "dev", evaluate_predictions(self.df_dev, s_dev, thr, self.boundary)))
        self.rows.append(metrics_row(run, family, config, "test", evaluate_predictions(self.df_test, s_test, thr, self.boundary)))
        if keep_scores:
            self.test_scores[(str(run["protocol"]), config, int(run["run_id"]))] = s_test.astype(np.float32)

    def add_supervised(self, run: dict[str, object], family: str, config: str, prob_test: np.ndarray) -> None:
        self.rows.append(metrics_row(run, family, config, "test", evaluate_predictions(self.df_test, prob_test, 0.5, self.boundary)))


# ---------------------------------------------------------------------------
# Experiment blocks
# ---------------------------------------------------------------------------


def run_ewids_block(
    rec: RunRecorder,
    run: dict[str, object],
    df_fit: pd.DataFrame,
    df_val: pd.DataFrame,
    seed: int,
    with_components: bool,
) -> tuple[EWIDSDetector, np.ndarray, np.ndarray, np.ndarray]:
    cols = list(EWIDS_16_FEATURES)
    qat = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=seed, qat_int16=True).fit(df_fit[cols].to_numpy(), df_val, cols)
    z_val = qat.scaler.transform(df_val[cols].to_numpy())
    z_dev = qat.scaler.transform(rec.df_dev[cols].to_numpy())
    z_test = qat.scaler.transform(rec.df_test[cols].to_numpy())

    for mode, label in (("fp32", "EWIDS-16 FP32 (QAT-trained)"), ("int16", "EWIDS-16 QAT INT16"), ("int8", "EWIDS-16 INT8 per-tensor"), ("int8_per_channel", "EWIDS-16 INT8 per-channel")):
        rec.add_unsupervised(
            run,
            "EWIDS-16",
            label,
            df_val,
            qat.raw_window_score(z_val, mode),
            qat.raw_window_score(z_dev, mode),
            qat.raw_window_score(z_test, mode),
            tau=float(getattr(qat, f"tau_{mode}_")),
            keep_scores=(mode == "int16"),
        )

    if with_components:
        ptq = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=seed, qat_int16=False).fit(df_fit[cols].to_numpy(), df_val, cols)
        rec.add_unsupervised(
            run, "EWIDS-16", "EWIDS-16 PTQ INT16", df_val,
            ptq.raw_window_score(z_val, "int16"), ptq.raw_window_score(z_dev, "int16"), ptq.raw_window_score(z_test, "int16"),
            tau=float(ptq.tau_int16_),
        )

        # Component ablation (same structure as the main benchmark)
        ef_v, rf_v = qat._branches_fp32(z_val)
        ef_d, rf_d = qat._branches_fp32(z_dev)
        ef_t, rf_t = qat._branches_fp32(z_test)
        z_fit = qat.scaler.transform(df_fit[cols].to_numpy())
        dae_mse = train_denoising_autoencoder(z_fit, d_hidden=16, d_bottleneck=8, epochs=180, lr=4e-3, seed=seed + 1000, qat_int16=False)

        def mse_score(z_in: np.ndarray) -> np.ndarray:
            h1 = np.maximum(0.0, z_in @ dae_mse["W1"] + dae_mse["b1"])
            h2 = np.maximum(0.0, h1 @ dae_mse["W2"] + dae_mse["b2"])
            h3 = np.maximum(0.0, h2 @ dae_mse["W3"] + dae_mse["b3"])
            out = h3 @ dae_mse["W4"] + dae_mse["b4"]
            return np.log1p(np.mean((out - z_in) ** 2, axis=1))

        lw = LedoitWolf().fit(z_fit)

        def maha(z_in: np.ndarray) -> np.ndarray:
            diff = z_in - lw.location_
            return np.log1p(np.maximum(0.0, np.sum((diff @ lw.precision_) * diff, axis=1)))

        dual_v, dual_d, dual_t = (qat.raw_window_score(z, "int16") for z in (z_val, z_dev, z_test))
        stages = [
            ("1. Plain MSE-DAE", mse_score(z_val), mse_score(z_dev), mse_score(z_test), "none"),
            ("2. Huber/Student-t DAE only", rf_v, rf_d, rf_t, "none"),
            ("3. Gaussian Mahalanobis", maha(z_val), maha(z_dev), maha(z_test), "none"),
            ("4. Student-t energy only", ef_v, ef_d, ef_t, "none"),
            ("5. Dual-view, no filter", dual_v, dual_d, dual_t, "none"),
            ("6a. Dual-view + median-3", dual_v, dual_d, dual_t, "median3"),
            ("6b. Full EWIDS-16 (asym filter)", dual_v, dual_d, dual_t, "asym"),
        ]
        for name, sv, sd, st, filt in stages:
            rec.add_unsupervised(run, "Component ablation", name, df_val, sv, sd, st, filt=filt)

    return qat, z_val, z_dev, z_test


def run_dsp_ablation_block(rec: RunRecorder, run: dict[str, object], df_fit: pd.DataFrame, df_val: pd.DataFrame, seed: int) -> None:
    for name, cols in DSP_ABLATION_SPECS:
        m = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=seed, qat_int16=False).fit(df_fit[cols].to_numpy(), df_val, cols)
        rec.add_unsupervised(
            run,
            "DSP ablation",
            name,
            df_val,
            m.raw_window_score(m.scaler.transform(df_val[cols].to_numpy()), "fp32"),
            m.raw_window_score(m.scaler.transform(rec.df_dev[cols].to_numpy()), "fp32"),
            m.raw_window_score(m.scaler.transform(rec.df_test[cols].to_numpy()), "fp32"),
            tau=float(m.tau_fp32_),
            keep_scores=True,
        )


def run_seeded_baselines(
    rec: RunRecorder,
    run: dict[str, object],
    df_val: pd.DataFrame,
    z_fit: np.ndarray,
    z_val: np.ndarray,
    z_dev: np.ndarray,
    z_test: np.ndarray,
    seed: int,
    full: bool,
) -> None:
    kv, kd, kt = kitnet_fit_and_score(z_fit, [z_val, z_dev, z_test], seed=seed)
    rec.add_unsupervised(run, "Baseline", "KitNET", df_val, np.log1p(kv), np.log1p(kd), np.log1p(kt))
    ifo = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(z_fit)
    rec.add_unsupervised(run, "Baseline", "Isolation Forest", df_val, -ifo.score_samples(z_val), -ifo.score_samples(z_dev), -ifo.score_samples(z_test))
    if not full:
        return
    vv, vd, vt = vime_fit_and_score(z_fit, [z_val, z_dev, z_test], seed=seed)
    rec.add_unsupervised(run, "Baseline", "VIME", df_val, np.log1p(vv), np.log1p(vd), np.log1p(vt))
    mv, md, mt = mcm_fit_and_score(z_fit, [z_val, z_dev, z_test], seed=seed)
    rec.add_unsupervised(run, "Baseline", "MCM", df_val, mv, md, mt)
    sv, sd, st = deep_svdd_fit_and_score(z_fit, [z_val, z_dev, z_test], seed=seed)
    rec.add_unsupervised(run, "Baseline", "Deep SVDD", df_val, np.log1p(sv), np.log1p(sd), np.log1p(st))
    gmm = GaussianMixture(n_components=4, covariance_type="full", reg_covar=1e-2, random_state=seed).fit(z_fit)
    rec.add_unsupervised(run, "Baseline", "GMM (K=4)", df_val, -gmm.score_samples(z_val), -gmm.score_samples(z_dev), -gmm.score_samples(z_test))


def run_deterministic_baselines(
    rec: RunRecorder,
    run: dict[str, object],
    df_val: pd.DataFrame,
    z_fit: np.ndarray,
    z_val: np.ndarray,
    z_dev: np.ndarray,
    z_test: np.ndarray,
    full: bool,
) -> None:
    lw = LedoitWolf().fit(z_fit)

    def maha(z_in: np.ndarray) -> np.ndarray:
        diff = z_in - lw.location_
        return np.log1p(np.maximum(0.0, np.sum((diff @ lw.precision_) * diff, axis=1)))

    rec.add_unsupervised(run, "Baseline", "Gaussian Mahalanobis", df_val, maha(z_val), maha(z_dev), maha(z_test))
    oc = OneClassSVM(kernel="rbf", nu=0.02, gamma="scale").fit(z_fit)
    rec.add_unsupervised(run, "Baseline", "One-Class SVM", df_val, -oc.score_samples(z_val), -oc.score_samples(z_dev), -oc.score_samples(z_test))
    if not full:
        return
    pca = PCA(n_components=8).fit(z_fit)

    def pca_score(z_in: np.ndarray) -> np.ndarray:
        proj = pca.transform(z_in)
        recon = pca.inverse_transform(proj)
        t2 = np.sum((proj**2) / np.maximum(pca.explained_variance_, 1e-3), axis=1)
        return np.log1p(t2) + np.log1p(np.sum((z_in - recon) ** 2, axis=1))

    rec.add_unsupervised(run, "Baseline", "PCA (T2 + SPE)", df_val, pca_score(z_val), pca_score(z_dev), pca_score(z_test))
    lof = LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=-1).fit(z_fit)
    rec.add_unsupervised(run, "Baseline", "LOF", df_val, -lof.score_samples(z_val), -lof.score_samples(z_dev), -lof.score_samples(z_test))
    for name, fn in (("ECOD", ecod_score), ("COPOD", copod_score), ("HBOS", hbos_score)):
        rec.add_unsupervised(run, "Baseline", name, df_val, fn(z_fit, z_val), fn(z_fit, z_dev), fn(z_fit, z_test))
    nn = NearestNeighbors(n_neighbors=15, n_jobs=-1).fit(z_fit)

    def knn(z_in: np.ndarray) -> np.ndarray:
        d, _ = nn.kneighbors(z_in)
        return np.log1p(np.mean(d**2, axis=1))

    rec.add_unsupervised(run, "Baseline", "kNN distance (DTE-NP)", df_val, knn(z_val), knn(z_dev), knn(z_test))


def run_supervised_block(rec: RunRecorder, run: dict[str, object], z_dev: np.ndarray, z_test: np.ndarray, seed: int) -> None:
    y_dev = rec.df_dev["is_attack"].to_numpy(dtype=int)
    builders: list[tuple[str, Callable[[], object]]] = [
        ("LightGBM", lambda: lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1)),
        ("XGBoost", lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, eval_metric="logloss", random_state=seed, n_jobs=-1)),
        ("Random Forest", lambda: RandomForestClassifier(n_estimators=200, max_depth=14, random_state=seed, n_jobs=-1)),
        ("MLP (64-32)", lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250, random_state=seed)),
    ]
    scen_dev = rec.df_dev["Scenario"].to_numpy()
    scen_test = rec.df_test["Scenario"].to_numpy()
    for name, build in builders:
        clf = build()
        clf.fit(z_dev, y_dev)
        rec.add_supervised(run, "Supervised", f"{name} [seen attacks]", clf.predict_proba(z_test)[:, 1])
        probs = np.zeros(len(z_test))
        for targets, excluded in FAMILY_HOLDOUT.items():
            tr = ~np.isin(scen_dev, excluded)
            clf_z = build()
            clf_z.fit(z_dev[tr], y_dev[tr])
            te = np.isin(scen_test, list(targets))
            probs[te] = clf_z.predict_proba(z_test[te])[:, 1]
        rec.add_supervised(run, "Supervised", f"{name} [family LOASO]", probs)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def t_interval(x: np.ndarray) -> tuple[float, float, float, float]:
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 and sd > 0 else 0.0
    return mean, sd, mean - half, mean + half


def summarize(df_long: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["protocol", "family", "config", "split"]
    for key_vals, grp in df_long.groupby(keys, sort=False):
        row = dict(zip(keys, key_vals))
        row["n_runs"] = len(grp)
        for metric in METRIC_KEYS:
            mean, sd, lo, hi = t_interval(grp[metric].to_numpy(dtype=float))
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = sd
            row[f"{metric}_ci_lo"] = lo
            row[f"{metric}_ci_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def holm(pvals: Sequence[float]) -> list[float]:
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def paired_ablation_tests(df_long: pd.DataFrame) -> pd.DataFrame:
    out = []
    abl = df_long[df_long["family"] == "DSP ablation"]
    for protocol, gp in abl.groupby("protocol", sort=False):
        rows_proto = []
        for split in ("dev", "test"):
            gs = gp[gp["split"] == split]
            full = gs[gs["config"] == "Full EWIDS-16"].set_index("run_id")
            for cfg, gc in gs.groupby("config", sort=False):
                if cfg == "Full EWIDS-16":
                    continue
                gc = gc.set_index("run_id").loc[full.index]
                row: dict[str, object] = {"protocol": protocol, "split": split, "config": cfg, "n_runs": len(gc)}
                for metric in ("pr_auc_raw", "roc_auc_raw", "f1_raw", "recall_raw", "fpr_raw"):
                    delta = full[metric].to_numpy(dtype=float) - gc[metric].to_numpy(dtype=float)
                    mean, sd, lo, hi = t_interval(delta)
                    tag = metric.replace("_raw", "")
                    row[f"delta_{tag}_mean"] = mean
                    row[f"delta_{tag}_std"] = sd
                    row[f"delta_{tag}_ci_lo"] = lo
                    row[f"delta_{tag}_ci_hi"] = hi
                    row[f"delta_{tag}_n_full_better"] = int(np.sum(delta > 1e-12))
                    row[f"delta_{tag}_n_ablated_better"] = int(np.sum(delta < -1e-12))
                    if metric == "pr_auc_raw":
                        nonzero = delta[np.abs(delta) > 1e-12]
                        row["wilcoxon_p_pr_auc"] = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) >= 5 else 1.0
                rows_proto.append(row)
        for split in ("dev", "test"):
            sel = [r for r in rows_proto if r["split"] == split]
            for r, adj in zip(sel, holm([r["wilcoxon_p_pr_auc"] for r in sel])):
                r["holm_p_pr_auc"] = adj
        out.extend(rows_proto)
    df = pd.DataFrame(out)

    verdicts = []
    for (protocol, cfg), g in df.groupby(["protocol", "config"], sort=False):
        dev = g[g["split"] == "dev"].iloc[0]
        tst = g[g["split"] == "test"].iloc[0]
        if dev["delta_pr_auc_ci_lo"] > 0 and dev["holm_p_pr_auc"] < 0.05 and tst["delta_pr_auc_mean"] > 0:
            v = "contributes"
        elif dev["delta_pr_auc_ci_hi"] < 0 and dev["holm_p_pr_auc"] < 0.05 and tst["delta_pr_auc_mean"] < 0:
            v = "hurts"
        elif abs(dev["delta_pr_auc_mean"]) < 0.002 and abs(tst["delta_pr_auc_mean"]) < 0.002:
            v = "practically redundant"
        else:
            v = "no detectable effect"
        verdicts.append({"protocol": protocol, "config": cfg, "verdict": v})
    return df.merge(pd.DataFrame(verdicts), on=["protocol", "config"], how="left")


def contiguous_spans(frame: pd.DataFrame) -> list[tuple[int, int]]:
    """Find positional spans of one scenario with consecutive window IDs."""
    if frame.empty:
        return []
    scenario = frame["Scenario"].to_numpy()
    seq_idx = frame["seq_idx"].to_numpy(dtype=np.int64)
    ends = np.flatnonzero((scenario[1:] != scenario[:-1]) | (np.diff(seq_idx) != 1)) + 1
    boundaries = [0, *ends.tolist(), len(frame)]
    return list(pairwise(boundaries))


def moving_block_indices(
    rng: np.random.Generator, spans: list[tuple[int, int]], block: int
) -> np.ndarray:
    samples = []
    for lo, hi in spans:
        length = hi - lo
        width = min(block, length)
        starts = rng.integers(lo, hi - width + 1, size=(length + width - 1) // width)
        samples.append((starts[:, None] + np.arange(width)).ravel()[:length])
    return np.concatenate(samples)


def block_bootstrap_test(
    rec: RunRecorder, protocol: str, n_boot: int = 2000, block: int = 40, seed: int = 2026
) -> pd.DataFrame:
    """Moving-block bootstrap of delta PR-AUC / ROC-AUC on seed-averaged test scores."""
    if block <= 0 or n_boot <= 0:
        raise ValueError("Bootstrap requires positive block and replicate counts")
    sorted_test = rec.df_test.reset_index(drop=True).sort_values(["Scenario", "seq_idx"])
    order = sorted_test.index.to_numpy()
    y = sorted_test["is_attack"].to_numpy(dtype=int)
    n = len(order)
    spans = contiguous_spans(sorted_test)
    if not spans or not 0 < y.sum() < n:
        raise ValueError("Bootstrap requires both target classes")
    rng = np.random.default_rng(seed)
    idx_sets = []
    for _ in range(n_boot):
        idx = moving_block_indices(rng, spans, block)
        if 0 < y[idx].sum() < n:
            idx_sets.append(idx)
    if not idx_sets:
        raise ValueError("No bootstrap replicate contains both target classes")

    def mean_scores(cfg: str) -> np.ndarray:
        arrs = [v for (p, c, _), v in rec.test_scores.items() if p == protocol and c == cfg]
        # rank-normalise per run so seeds with different score scales average fairly
        ranked = [stats.rankdata(a) / len(a) for a in arrs]
        return np.mean(ranked, axis=0)[order]

    full = mean_scores("Full EWIDS-16")
    rows = []
    for cfg, _ in DSP_ABLATION_SPECS[1:]:
        abl = mean_scores(cfg)
        d_pr, d_roc = [], []
        for idx in idx_sets:
            d_pr.append(average_precision_score(y[idx], full[idx]) - average_precision_score(y[idx], abl[idx]))
            d_roc.append(roc_auc_score(y[idx], full[idx]) - roc_auc_score(y[idx], abl[idx]))
        rows.append(
            {
                "protocol": protocol,
                "config": cfg,
                "point_delta_pr_auc": average_precision_score(y, full) - average_precision_score(y, abl),
                "boot_delta_pr_auc_lo": float(np.percentile(d_pr, 2.5)),
                "boot_delta_pr_auc_hi": float(np.percentile(d_pr, 97.5)),
                "point_delta_roc_auc": roc_auc_score(y, full) - roc_auc_score(y, abl),
                "boot_delta_roc_auc_lo": float(np.percentile(d_roc, 2.5)),
                "boot_delta_roc_auc_hi": float(np.percentile(d_roc, 97.5)),
                "n_boot": len(idx_sets),
                "block_windows": block,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="EWIDS-16 multi-seed and purged k-fold robustness evaluation.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--cv-seeds", type=int, default=4)
    parser.add_argument("--skip-cv", action="store_true")
    args = parser.parse_args(argv)

    paths = EwidsPaths.resolve(data_dir=args.data_dir,
                              results_dir=args.results_dir or new_results_dir("robustness"))
    out_dir = paths.results_dir / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)

    log = logging.getLogger("ewids.robustness")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(out_dir / "robustness.log", mode="w", encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)

    t_start = time.perf_counter()
    df_tn, df_dev, df_test, boundary = load_frames(paths)
    rec = RunRecorder(df_dev, df_test, boundary)
    cols = list(EWIDS_16_FEATURES)

    # Protocol A: fixed chronological split, 20 seeds
    df_fit, df_val = chronological_split(df_tn)
    log.info("Protocol A | Fit=%d Val=%d Dev=%d Test=%d | seeds=%d", len(df_fit), len(df_val), len(df_dev), len(df_test), args.n_seeds)
    for seed in range(args.n_seeds):
        t0 = time.perf_counter()
        run = {"protocol": "A_seeds", "run_id": seed, "seed": seed, "fold": -1}
        qat, z_val, z_dev, z_test = run_ewids_block(rec, run, df_fit, df_val, seed, with_components=True)
        z_fit = qat.scaler.transform(df_fit[cols].to_numpy())
        run_dsp_ablation_block(rec, run, df_fit, df_val, seed)
        run_seeded_baselines(rec, run, df_val, z_fit, z_val, z_dev, z_test, seed, full=True)
        if seed == 0:
            # Scaler is deterministic, so deterministic baselines are identical across seeds.
            run_deterministic_baselines(rec, run, df_val, z_fit, z_val, z_dev, z_test, full=True)
        run_supervised_block(rec, run, z_dev, z_test, seed)
        last = [r for r in rec.rows if r["run_id"] == seed and r["protocol"] == "A_seeds" and r["config"] == "EWIDS-16 QAT INT16" and r["split"] == "test"][-1]
        log.info("A seed=%02d | INT16 test PR-AUC=%.4f F1=%.4f | %.1fs", seed, last["pr_auc_raw"], last["f1_raw"], time.perf_counter() - t0)

    # Protocol B: purged blocked k-fold x seeds
    if not args.skip_cv:
        folds = purged_block_folds(df_tn, args.k_folds)
        run_id = 0
        for f, (fit_f, val_f) in enumerate(folds):
            for s in range(args.cv_seeds):
                t0 = time.perf_counter()
                run = {"protocol": "B_purged_kfold", "run_id": run_id, "seed": s, "fold": f}
                qat, z_val, z_dev, z_test = run_ewids_block(rec, run, fit_f, val_f, s, with_components=True)
                z_fit = qat.scaler.transform(fit_f[cols].to_numpy())
                run_dsp_ablation_block(rec, run, fit_f, val_f, s)
                run_seeded_baselines(rec, run, val_f, z_fit, z_val, z_dev, z_test, s, full=True)
                if s == 0:
                    run_deterministic_baselines(rec, run, val_f, z_fit, z_val, z_dev, z_test, full=True)
                last = [r for r in rec.rows if r["run_id"] == run_id and r["protocol"] == "B_purged_kfold" and r["config"] == "EWIDS-16 QAT INT16" and r["split"] == "test"][-1]
                log.info(
                    "B fold=%d seed=%d | Fit=%d Val=%d | INT16 test PR-AUC=%.4f F1=%.4f | %.1fs",
                    f, s, len(fit_f), len(val_f), last["pr_auc_raw"], last["f1_raw"], time.perf_counter() - t0,
                )
                run_id += 1

    if compute_sha256(paths.data_dir / "awid3_quarantined_vault_UNTOUCHED.parquet") != EXPECTED_VAULT_SHA256:
        raise RuntimeError("Held-out test file changed during execution.")

    df_long = pd.DataFrame(rec.rows)
    df_long.to_csv(out_dir / "runs_long.csv", index=False)
    df_sum = summarize(df_long)
    df_sum.to_csv(out_dir / "summary_mean_std_ci.csv", index=False)
    df_abl = paired_ablation_tests(df_long)
    df_abl.to_csv(out_dir / "dsp_ablation_paired_tests.csv", index=False)
    boots = [block_bootstrap_test(rec, p) for p in df_long["protocol"].unique() if any(k[0] == p for k in rec.test_scores)]
    df_boot = pd.concat(boots, ignore_index=True)
    df_boot.to_csv(out_dir / "dsp_ablation_block_bootstrap.csv", index=False)

    meta = {
        "n_rows": len(df_long),
        "protocols": df_long["protocol"].unique().tolist(),
        "n_seeds_A": args.n_seeds,
        "k_folds_B": args.k_folds,
        "cv_seeds_B": args.cv_seeds,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Done | %s", json.dumps(meta))


if __name__ == "__main__":
    main()
