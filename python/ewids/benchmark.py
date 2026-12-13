"""EWIDS-16 benchmark, ablations, quantisation study, and model export (single training run).

The primary EWIDS-16 run uses the frozen chronological splits.
  1. Five attack scenarios: Deauth, Disas, (Re)Assoc, Rogue_AP, Evil_Twin.
  2. No attack labels are used for fitting (Fit_Normal) or threshold calibration (Val_Normal);
     the two are separated by a 60-window (15 s) chronological purge gap per trace.
  3. The report includes explicitly labelled supervised, random-split, and boundary-audited references.
  4. SHA-256 of the chronological test input is checked before and after the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.svm import OneClassSVM
from sklearn.tree import DecisionTreeClassifier

from ewids.baselines import (
    copod_score,
    deep_svdd_fit_and_score,
    ecod_score,
    hbos_score,
    kitnet_fit_and_score,
    mcm_fit_and_score,
    run_dsp_frontend_benchmark,
    vime_fit_and_score,
)
from ewids.config import (
    EXPECTED_VAULT_SHA256,
    PURGE_GAP_WINDOWS,
    EwidsPaths,
    new_results_dir,
)
from ewids.export_c import export_c_headers, export_portable_model_bundle
from ewids.features import (
    AWID3_SCENARIOS,
    EWIDS_16_FEATURES,
    FEATURE_POOL_32,
    WINDOW_SEC,
    load_window_parquet,
)
from ewids.metrics import compute_sqnr_db, evaluate_predictions, recall_at_fpr
from ewids.model import (
    EWIDSDetector,
    causal_median3_filter,
    causal_spike_filter,
    sym_log1p,
    train_denoising_autoencoder,
)


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("ewids.benchmark")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def load_verified_qemu_cycles(logs_dir: Path) -> dict[str, int | None]:
    """Read QEMU counter samples for diagnostics only, never hardware time."""
    summary_path = logs_dir / "verification_summary.json"
    empty: dict[str, int | None] = {
        "micro_fp32": None,
        "micro_s16_scal": None,
        "micro_s16_simd": None,
        "micro_s8_scal": None,
        "micro_s8_simd": None,
        "live_fp32": None,
        "live_s16_scal": None,
        "live_s16_simd": None,
        "live_s8_scal": None,
        "live_s8_simd": None,
    }
    if not summary_path.exists():
        return empty
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    qemu = data.get("qemu", {})
    micro = qemu.get("microkernel_cycles", {})
    live = qemu.get("dualcore_avg_cycles", {})
    return {
        "micro_fp32": micro.get("fp32"),
        "micro_s16_scal": micro.get("s16_scalar"),
        "micro_s16_simd": micro.get("s16_simd"),
        "micro_s8_scal": micro.get("s8_scalar"),
        "micro_s8_simd": micro.get("s8_simd"),
        "live_fp32": live.get("fp32"),
        "live_s16_scal": live.get("s16_scalar"),
        "live_s16_simd": live.get("s16_simd"),
        "live_s8_scal": live.get("s8_scalar"),
        "live_s8_simd": live.get("s8_simd"),
    }


def refresh_optimization_cycles(paths: EwidsPaths) -> pd.DataFrame:
    """Refresh emulator counters only. Wall-clock QEMU does not measure hardware latency."""
    qc = load_verified_qemu_cycles(
        paths.results_dir / "device" if (paths.results_dir / "device/verification_summary.json").is_file()
        else paths.logs_dir
    )
    if qc["micro_fp32"] is None or qc["live_fp32"] is None:
        raise RuntimeError(
            f"Verified QEMU cycles not found in {paths.logs_dir / 'verification_summary.json'}. "
            "Run tools/run_qemu_verify.py first."
        )

    key_map = {
        "EWIDS-16 FP32": ("micro_fp32", "live_fp32"),
        "EWIDS-16 QAT INT16 Scalar": ("micro_s16_scal", "live_s16_scal"),
        "EWIDS-16 QAT INT16 PIE SIMD": ("micro_s16_simd", "live_s16_simd"),
        "EWIDS-16 INT8 Per-Tensor Scalar": ("micro_s8_scal", "live_s8_scal"),
        "EWIDS-16 INT8 Per-Tensor PIE SIMD": ("micro_s8_simd", "live_s8_simd"),
    }


    updated_df: pd.DataFrame | None = None
    for csv_name in ("ewids_optimization_sweep.csv", "ewids_quantization_study.csv"):
        csv_path = paths.results_dir / csv_name
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
        df = df.drop(columns=["qemu_microkernel_us", "qemu_dualcore_us", "speedup_micro_vs_fp32",
                              "speedup_dualcore_vs_fp32", "throughput_wins_per_sec"], errors="ignore")
        ptq = df.variant.eq("EWIDS-16 PTQ INT16 PIE SIMD")
        df.loc[ptq, "variant"] = "EWIDS-16 PTQ INT16"
        df.loc[ptq, "execution_backend"] = "Python reference"
        df["qemu_microkernel_cycles"] = np.nan
        df["qemu_dualcore_cycles"] = np.nan
        for idx, row in df.iterrows():
            vname = str(row["variant"])
            if vname not in key_map:
                continue
            mk, lk = key_map[vname]
            mc, lc = qc[mk], qc[lk]
            if mc is None or lc is None:
                continue
            df.loc[idx, "qemu_microkernel_cycles"] = int(mc)
            df.loc[idx, "qemu_dualcore_cycles"] = int(lc)
        df.to_csv(csv_path, index=False)
        if csv_name == "ewids_optimization_sweep.csv":
            updated_df = df
    if updated_df is None:
        raise FileNotFoundError("ewids_optimization_sweep.csv not found.")
    return updated_df


def run_benchmark(paths: EwidsPaths, export_c: bool = False) -> None:
    deployed_models = (paths.repo_root / "artifacts" / "models").resolve()
    if paths.artifacts_dir.resolve() == deployed_models:
        raise ValueError("Choose a run-specific artifact directory. The deployed model directory is reserved.")
    paths.ensure_output_dirs()
    log = setup_logger(paths.logs_dir / "benchmark.log")

    vault_path = paths.data_dir / "awid3_quarantined_vault_UNTOUCHED.parquet"
    dev_path = paths.data_dir / "awid3_sandbox_dev_32f.parquet"
    tn_path = paths.data_dir / "awid3_train_normal_32f.parquet"
    audit_path = paths.data_dir / "awid3_boundary_transition_audit.csv"

    sha_before = compute_sha256(vault_path)
    if sha_before != EXPECTED_VAULT_SHA256:
        raise RuntimeError(f"Test split SHA-256 mismatch before run: {sha_before}")

    df_tn = load_window_parquet(tn_path)
    df_dev = load_window_parquet(dev_path)
    df_vault = load_window_parquet(vault_path)

    boundary_keys: set[tuple[str, int]] = set()
    if audit_path.exists():
        bdf = pd.read_csv(audit_path)
        for row in bdf.itertuples():
            boundary_keys.add((str(row.Scenario), int(row.seq_idx)))

    # Strict chronological split of Train_Normal with 60-window (15.0 s) purge embargo
    fit_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    purged_total = 0
    for scen, grp in df_tn.sort_values("seq_idx").groupby("Scenario", sort=False):
        n_total = len(grp)
        n_fit = int(0.75 * n_total)
        if n_fit + PURGE_GAP_WINDOWS >= n_total:
            raise RuntimeError(f"Insufficient windows for 60-window purge gap in {scen}")
        fit_slice = grp.iloc[:n_fit]
        val_slice = grp.iloc[n_fit + PURGE_GAP_WINDOWS :]
        purged_total += PURGE_GAP_WINDOWS
        if int(val_slice["seq_idx"].min()) - int(fit_slice["seq_idx"].max()) <= PURGE_GAP_WINDOWS:
            raise RuntimeError(f"Purge gap violation in {scen}")
        fit_parts.append(fit_slice)
        val_parts.append(val_slice)

    df_fit = pd.concat(fit_parts, ignore_index=True)
    df_val = pd.concat(val_parts, ignore_index=True)

    # Split-leakage assertions
    if int(df_fit["is_attack"].sum()) != 0 or not (df_fit["Label"] == "Normal").all():
        raise RuntimeError("Fit_Normal contains non-Normal windows!")
    if int(df_val["is_attack"].sum()) != 0 or not (df_val["Label"] == "Normal").all():
        raise RuntimeError("Purged Val_Normal contains non-Normal windows!")

    split_keys = [
        {(str(r.Scenario), int(r.seq_idx)) for r in split.itertuples()}
        for split in (df_fit, df_val, df_dev, df_vault)
    ]
    for i in range(len(split_keys)):
        for j in range(i + 1, len(split_keys)):
            if split_keys[i] & split_keys[j]:
                raise RuntimeError(f"Chronological overlap detected between splits {i} and {j}")

    log.info(
        "SPLIT | Fit_Normal=%d | Purge=%d/trace (%d total, %.1fs) | Val_Normal=%d | Dev=%d | Test=%d",
        len(df_fit),
        PURGE_GAP_WINDOWS,
        purged_total,
        PURGE_GAP_WINDOWS * WINDOW_SEC,
        len(df_val),
        len(df_dev),
        len(df_vault),
    )

    # 1. Fit EWIDS-16 (QAT INT16) and PTQ reference (no QAT) on normal windows
    t0 = time.perf_counter()
    ewids = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=42, qat_int16=True).fit(
        df_fit[EWIDS_16_FEATURES].to_numpy(), df_val, EWIDS_16_FEATURES
    )
    ewids_fit_s = time.perf_counter() - t0

    ewids_ptq = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=42, qat_int16=False).fit(
        df_fit[EWIDS_16_FEATURES].to_numpy(), df_val, EWIDS_16_FEATURES
    )

    manifest = export_portable_model_bundle(ewids, paths.artifacts_dir, stem="ewids16_v1")
    if export_c:
        candidate_dir = paths.artifacts_dir / "firmware_candidate"
        export_c_headers(ewids, df_dev, candidate_dir / "ewids_model_weights.h",
                         candidate_dir / "test_vectors.h")
        log.info("Exported candidate C17 headers to %s", candidate_dir)
    log.info(
        "Exported portable model bundle -> ewids16_v1.ewids (%d B, CRC32=%s)",
        manifest["artifacts"]["ewids_binary"]["size_bytes"],
        manifest["artifacts"]["ewids_binary"]["crc32_hex"],
    )

    # 2. Evaluate 30 model configurations across 4 paradigms
    scaler = ewids.scaler
    z_fit = scaler.transform(df_fit[EWIDS_16_FEATURES].to_numpy())
    z_val = scaler.transform(df_val[EWIDS_16_FEATURES].to_numpy())
    z_dev = scaler.transform(df_dev[EWIDS_16_FEATURES].to_numpy())
    z_vault = scaler.transform(df_vault[EWIDS_16_FEATURES].to_numpy())

    leaderboard_rows: list[dict[str, object]] = []

    def register_unsupervised(
        name: str,
        paradigm: str,
        s_val_raw: np.ndarray,
        s_dev_raw: np.ndarray,
        s_vlt_raw: np.ndarray,
        flash_kb: float,
    ) -> None:
        sv = causal_spike_filter(df_val, s_val_raw)
        sd = causal_spike_filter(df_dev, s_dev_raw)
        sq = causal_spike_filter(df_vault, s_vlt_raw)
        tau = float(np.quantile(sv, 0.995))
        m_dev = evaluate_predictions(df_dev, sd, tau, boundary_keys)
        m_vlt = evaluate_predictions(df_vault, sq, tau, boundary_keys)
        leaderboard_rows.append(
            {
                "model": name,
                "paradigm": paradigm,
                "attack_labels_used": "0% (Normal-Only)",
                "flash_kb_est": flash_kb,
                "dev_roc_auc": m_dev["roc_auc_raw"],
                "dev_pr_auc": m_dev["pr_auc_raw"],
                "dev_f1_raw": m_dev["f1_raw"],
                "dev_mcc_raw": m_dev["mcc_raw"],
                "dev_f1_boundary_audited": m_dev["f1_boundary_audited"],
                "dev_fp_outside_boundary": m_dev["fp_outside_boundary"],
                "dev_recall_raw": m_dev["recall_raw"],
                "dev_fpr_raw": m_dev["fpr_raw"],
                "vault_roc_auc": m_vlt["roc_auc_raw"],
                "vault_pr_auc": m_vlt["pr_auc_raw"],
                "vault_recall_at_1pct_fpr": m_vlt["recall_at_1pct_fpr"],
                "vault_accuracy_raw": m_vlt["accuracy_raw"],
                "vault_balanced_accuracy_raw": m_vlt["balanced_accuracy_raw"],
                "vault_specificity_raw": m_vlt["specificity_raw"],
                "vault_f1_raw": m_vlt["f1_raw"],
                "vault_macro_f1_raw": m_vlt["macro_scenario_f1_raw"],
                "vault_precision_raw": m_vlt["precision_raw"],
                "vault_recall_raw": m_vlt["recall_raw"],
                "vault_mcc_raw": m_vlt["mcc_raw"],
                "vault_fpr_raw": m_vlt["fpr_raw"],
                "vault_fnr_raw": m_vlt["fnr_raw"],
                "vault_tp_raw": m_vlt["tp_raw"],
                "vault_tn_raw": m_vlt["tn_raw"],
                "vault_fp_raw": m_vlt["fp_count_raw"],
                "vault_fn_raw": m_vlt["fn_raw"],
                "vault_est_fa_per_hour": m_vlt["est_fa_per_hour_raw"],
                "vault_mean_detect_latency_ms": m_vlt["mean_detect_latency_ms"],
                "vault_episodes_detected": m_vlt["episodes_detected"],
                "vault_episodes_total": m_vlt["episodes_total"],
                "vault_f1_boundary_audited": m_vlt["f1_boundary_audited"],
                "vault_fpr_outside_boundary": m_vlt["fpr_outside_boundary"],
                "vault_rec_Deauth": m_vlt["rec_Deauth"],
                "vault_rec_Disas": m_vlt["rec_Disas"],
                "vault_rec_ReAssoc": m_vlt["rec_ReAssoc"],
                "vault_rec_Rogue_AP": m_vlt["rec_Rogue_AP"],
                "vault_rec_Evil_Twin": m_vlt["rec_Evil_Twin"],
            }
        )

    pca = PCA(n_components=8, random_state=42).fit(z_fit)

    def pca_score(z_in: np.ndarray) -> np.ndarray:
        proj = pca.transform(z_in)
        rec = pca.inverse_transform(proj)
        t2 = np.sum((proj**2) / np.maximum(pca.explained_variance_, 1e-3), axis=1)
        spe = np.sum((z_in - rec) ** 2, axis=1)
        return np.log1p(t2) + np.log1p(spe)

    register_unsupervised("PCA (Hotelling T2 + SPE)", "Unsupervised", pca_score(z_val), pca_score(z_dev), pca_score(z_vault), 1.2)

    lw_gauss = LedoitWolf().fit(z_fit)
    prec_gauss = lw_gauss.precision_
    mu_gauss = lw_gauss.location_

    def maha_gauss(z_in: np.ndarray) -> np.ndarray:
        diff = z_in - mu_gauss
        return np.log1p(np.maximum(0.0, np.sum((diff @ prec_gauss) * diff, axis=1)))

    register_unsupervised("Shrinkage Mahalanobis (Gaussian)", "Unsupervised", maha_gauss(z_val), maha_gauss(z_dev), maha_gauss(z_vault), 1.3)

    iforest = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(z_fit)
    register_unsupervised("Isolation Forest (200 trees)", "Unsupervised", -iforest.score_samples(z_val), -iforest.score_samples(z_dev), -iforest.score_samples(z_vault), 68.0)

    register_unsupervised("HBOS (Histogram Outlier)", "Unsupervised", hbos_score(z_fit, z_val), hbos_score(z_fit, z_dev), hbos_score(z_fit, z_vault), 1.8)

    lof = LocalOutlierFactor(n_neighbors=35, novelty=True, n_jobs=-1).fit(z_fit)
    register_unsupervised("Local Outlier Factor (LOF)", "Unsupervised", -lof.score_samples(z_val), -lof.score_samples(z_dev), -lof.score_samples(z_vault), 192.0)

    ocsvm = OneClassSVM(kernel="rbf", nu=0.02, gamma="scale").fit(z_fit)
    register_unsupervised("One-Class SVM (RBF)", "Unsupervised", -ocsvm.score_samples(z_val), -ocsvm.score_samples(z_dev), -ocsvm.score_samples(z_vault), 34.0)

    register_unsupervised("ECOD (Li et al., TKDE 2023)", "Unsupervised", ecod_score(z_fit, z_val), ecod_score(z_fit, z_dev), ecod_score(z_fit, z_vault), 48.0)
    register_unsupervised("COPOD (Li et al., ICDM 2020)", "Unsupervised", copod_score(z_fit, z_val), copod_score(z_fit, z_dev), copod_score(z_fit, z_vault), 48.0)

    svdd_v, svdd_d, svdd_q = deep_svdd_fit_and_score(z_fit, [z_val, z_dev, z_vault])
    register_unsupervised("Deep SVDD", "Unsupervised", np.log1p(svdd_v), np.log1p(svdd_d), np.log1p(svdd_q), 1.8)

    dae_mse = train_denoising_autoencoder(z_fit, d_hidden=16, d_bottleneck=8, epochs=180, lr=4e-3, seed=7, qat_int16=False)

    def mse_dae_score(z_in: np.ndarray) -> np.ndarray:
        h1 = np.maximum(0.0, z_in @ dae_mse["W1"] + dae_mse["b1"])
        h2 = np.maximum(0.0, h1 @ dae_mse["W2"] + dae_mse["b2"])
        h3 = np.maximum(0.0, h2 @ dae_mse["W3"] + dae_mse["b3"])
        out = h3 @ dae_mse["W4"] + dae_mse["b4"]
        return np.log1p(np.mean((out - z_in) ** 2, axis=1))

    register_unsupervised("Plain Denoising AE (MSE-DAE)", "Unsupervised", mse_dae_score(z_val), mse_dae_score(z_dev), mse_dae_score(z_vault), 3.2)

    kit_v, kit_d, kit_q = kitnet_fit_and_score(z_fit, [z_val, z_dev, z_vault])
    register_unsupervised("KitNET (Mirsky et al., NDSS)", "Unsupervised", np.log1p(kit_v), np.log1p(kit_d), np.log1p(kit_q), 6.4)

    gmm = GaussianMixture(n_components=4, covariance_type="full", reg_covar=1e-2, random_state=42).fit(z_fit)
    register_unsupervised("Gaussian Mixture (GMM, K=4)", "Unsupervised", -gmm.score_samples(z_val), -gmm.score_samples(z_dev), -gmm.score_samples(z_vault), 5.6)

    nn_dte = NearestNeighbors(n_neighbors=15, n_jobs=-1).fit(z_fit)

    def dte_np_score(z_in: np.ndarray) -> np.ndarray:
        dists, _ = nn_dte.kneighbors(z_in)
        return np.log1p(np.mean(dists**2, axis=1))

    register_unsupervised("DTE-NP (Diffusion AD, ICLR'24)", "Unsupervised", dte_np_score(z_val), dte_np_score(z_dev), dte_np_score(z_vault), 192.0)

    vime_v, vime_d, vime_q = vime_fit_and_score(z_fit, [z_val, z_dev, z_vault])
    register_unsupervised("VIME (Self-Supervised)", "Self-Supervised", np.log1p(vime_v), np.log1p(vime_d), np.log1p(vime_q), 4.8)

    mcm_v, mcm_d, mcm_q = mcm_fit_and_score(z_fit, [z_val, z_dev, z_vault])
    register_unsupervised("MCM (Masked Cell Modeling, ICLR'24)", "Self-Supervised", mcm_v, mcm_d, mcm_q, 9.6)

    curve_scores_vault: dict[str, np.ndarray] = {
        "PCA": causal_spike_filter(df_vault, pca_score(z_vault)),
        "OC_SVM": causal_spike_filter(df_vault, -ocsvm.score_samples(z_vault)),
        "IForest": causal_spike_filter(df_vault, -iforest.score_samples(z_vault)),
        "ECOD": causal_spike_filter(df_vault, ecod_score(z_fit, z_vault)),
        "KitNET": causal_spike_filter(df_vault, np.log1p(kit_q)),
        "MCM": causal_spike_filter(df_vault, mcm_q),
        "DTE_NP": causal_spike_filter(df_vault, dte_np_score(z_vault)),
    }

    for mode, m_label, kb in [
        ("fp32", "EWIDS-16 (Proposed FP32)", 4.44),
        ("int16", "EWIDS-16 (Proposed QAT INT16 PIE SIMD)", 2.44),
        ("int8", "EWIDS-16 (Proposed INT8 Per-Tensor PIE SIMD)", 1.59),
    ]:
        sd = ewids.score_dataframe(df_dev, EWIDS_16_FEATURES, mode=mode, causal=True)
        sq = ewids.score_dataframe(df_vault, EWIDS_16_FEATURES, mode=mode, causal=True)
        if mode == "int16":
            curve_scores_vault["EWIDS_INT16"] = sq
        tau = float(getattr(ewids, f"tau_{mode}_"))
        m_dev = evaluate_predictions(df_dev, sd, tau, boundary_keys)
        m_vlt = evaluate_predictions(df_vault, sq, tau, boundary_keys)
        leaderboard_rows.append(
            {
                "model": m_label,
                "paradigm": "Proposed Unsupervised Edge",
                "attack_labels_used": "0% (Normal-Only)",
                "flash_kb_est": kb,
                "dev_roc_auc": m_dev["roc_auc_raw"],
                "dev_pr_auc": m_dev["pr_auc_raw"],
                "dev_f1_raw": m_dev["f1_raw"],
                "dev_mcc_raw": m_dev["mcc_raw"],
                "dev_f1_boundary_audited": m_dev["f1_boundary_audited"],
                "dev_fp_outside_boundary": m_dev["fp_outside_boundary"],
                "dev_recall_raw": m_dev["recall_raw"],
                "dev_fpr_raw": m_dev["fpr_raw"],
                "vault_roc_auc": m_vlt["roc_auc_raw"],
                "vault_pr_auc": m_vlt["pr_auc_raw"],
                "vault_recall_at_1pct_fpr": m_vlt["recall_at_1pct_fpr"],
                "vault_accuracy_raw": m_vlt["accuracy_raw"],
                "vault_balanced_accuracy_raw": m_vlt["balanced_accuracy_raw"],
                "vault_specificity_raw": m_vlt["specificity_raw"],
                "vault_f1_raw": m_vlt["f1_raw"],
                "vault_macro_f1_raw": m_vlt["macro_scenario_f1_raw"],
                "vault_precision_raw": m_vlt["precision_raw"],
                "vault_recall_raw": m_vlt["recall_raw"],
                "vault_mcc_raw": m_vlt["mcc_raw"],
                "vault_fpr_raw": m_vlt["fpr_raw"],
                "vault_fnr_raw": m_vlt["fnr_raw"],
                "vault_tp_raw": m_vlt["tp_raw"],
                "vault_tn_raw": m_vlt["tn_raw"],
                "vault_fp_raw": m_vlt["fp_count_raw"],
                "vault_fn_raw": m_vlt["fn_raw"],
                "vault_est_fa_per_hour": m_vlt["est_fa_per_hour_raw"],
                "vault_mean_detect_latency_ms": m_vlt["mean_detect_latency_ms"],
                "vault_episodes_detected": m_vlt["episodes_detected"],
                "vault_episodes_total": m_vlt["episodes_total"],
                "vault_f1_boundary_audited": m_vlt["f1_boundary_audited"],
                "vault_fpr_outside_boundary": m_vlt["fpr_outside_boundary"],
                "vault_rec_Deauth": m_vlt["rec_Deauth"],
                "vault_rec_Disas": m_vlt["rec_Disas"],
                "vault_rec_ReAssoc": m_vlt["rec_ReAssoc"],
                "vault_rec_Rogue_AP": m_vlt["rec_Rogue_AP"],
                "vault_rec_Evil_Twin": m_vlt["rec_Evil_Twin"],
            }
        )

    # 3. Supervised Classifiers: Seen Attacks vs Zero-Day LOASO
    sup_specs: list[tuple[str, Callable[[], object], float]] = [
        ("Decision Tree (CART, d=10)", lambda: DecisionTreeClassifier(max_depth=10, random_state=42), 4.5),
        ("Random Forest (200 trees)", lambda: RandomForestClassifier(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1), 96.0),
        ("ExtraTrees (200 trees)", lambda: ExtraTreesClassifier(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1), 104.0),
        ("LightGBM (200 trees)", lambda: lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1), 78.0),
        ("XGBoost (200 trees)", lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, eval_metric="logloss", random_state=42, n_jobs=-1), 84.0),
        ("Residual MLP / 1D-Net (64-32)", lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250, random_state=42), 14.5),
    ]

    loaso_rows: list[dict[str, object]] = []
    y_dev_sup = df_dev["is_attack"].to_numpy(dtype=int)
    family_holdout: dict[str, list[str]] = {
        "Deauth": ["Deauth", "Disas"],
        "Disas": ["Deauth", "Disas"],
        "(Re)Assoc": ["(Re)Assoc"],
        "Rogue_AP": ["Rogue_AP", "Evil_Twin"],
        "Evil_Twin": ["Rogue_AP", "Evil_Twin"],
    }

    for s_name, s_builder, s_kb in sup_specs:
        clf_seen = s_builder()
        clf_seen.fit(z_dev, y_dev_sup)
        prob_vlt = clf_seen.predict_proba(z_vault)[:, 1]
        m_vlt = evaluate_predictions(df_vault, prob_vlt, 0.5, boundary_keys)
        leaderboard_rows.append(
            {
                "model": f"{s_name} [Seen Attacks]",
                "paradigm": "Supervised (Seen Attacks)",
                "attack_labels_used": "100% (5/5 AWID3 Attacks)",
                "flash_kb_est": s_kb,
                "dev_roc_auc": np.nan,
                "dev_pr_auc": np.nan,
                "dev_f1_raw": np.nan,
                "dev_mcc_raw": np.nan,
                "dev_f1_boundary_audited": np.nan,
                "dev_fp_outside_boundary": np.nan,
                "dev_recall_raw": np.nan,
                "dev_fpr_raw": np.nan,
                "vault_roc_auc": m_vlt["roc_auc_raw"],
                "vault_pr_auc": m_vlt["pr_auc_raw"],
                "vault_recall_at_1pct_fpr": m_vlt["recall_at_1pct_fpr"],
                "vault_accuracy_raw": m_vlt["accuracy_raw"],
                "vault_balanced_accuracy_raw": m_vlt["balanced_accuracy_raw"],
                "vault_specificity_raw": m_vlt["specificity_raw"],
                "vault_f1_raw": m_vlt["f1_raw"],
                "vault_macro_f1_raw": m_vlt["macro_scenario_f1_raw"],
                "vault_precision_raw": m_vlt["precision_raw"],
                "vault_recall_raw": m_vlt["recall_raw"],
                "vault_mcc_raw": m_vlt["mcc_raw"],
                "vault_fpr_raw": m_vlt["fpr_raw"],
                "vault_fnr_raw": m_vlt["fnr_raw"],
                "vault_tp_raw": m_vlt["tp_raw"],
                "vault_tn_raw": m_vlt["tn_raw"],
                "vault_fp_raw": m_vlt["fp_count_raw"],
                "vault_fn_raw": m_vlt["fn_raw"],
                "vault_est_fa_per_hour": m_vlt["est_fa_per_hour_raw"],
                "vault_mean_detect_latency_ms": m_vlt["mean_detect_latency_ms"],
                "vault_episodes_detected": m_vlt["episodes_detected"],
                "vault_episodes_total": m_vlt["episodes_total"],
                "vault_f1_boundary_audited": m_vlt["f1_boundary_audited"],
                "vault_fpr_outside_boundary": m_vlt["fpr_outside_boundary"],
                "vault_rec_Deauth": m_vlt["rec_Deauth"],
                "vault_rec_Disas": m_vlt["rec_Disas"],
                "vault_rec_ReAssoc": m_vlt["rec_ReAssoc"],
                "vault_rec_Rogue_AP": m_vlt["rec_Rogue_AP"],
                "vault_rec_Evil_Twin": m_vlt["rec_Evil_Twin"],
            }
        )

        loaso_probs = np.zeros(len(df_vault), dtype=np.float64)
        per_holdout_rec: dict[str, float] = {}
        for sc_target, excluded_list in family_holdout.items():
            tr_mask = ~df_dev["Scenario"].isin(excluded_list).to_numpy()
            clf_z = s_builder()
            clf_z.fit(z_dev[tr_mask], y_dev_sup[tr_mask])
            te_mask = (df_vault["Scenario"] == sc_target).to_numpy()
            p_te = clf_z.predict_proba(z_vault[te_mask])[:, 1]
            loaso_probs[te_mask] = p_te
            yt_sc = df_vault.loc[te_mask, "is_attack"].to_numpy(dtype=int)
            per_holdout_rec[sc_target] = float(
                recall_score(yt_sc, (p_te >= 0.5).astype(int), zero_division=0)
            )

        m_loaso = evaluate_predictions(df_vault, loaso_probs, 0.5, boundary_keys)
        if "LightGBM" in s_name:
            curve_scores_vault["LightGBM_LOASO"] = loaso_probs

        single_loaso_probs = np.zeros(len(df_vault), dtype=np.float64)
        for sc_target in AWID3_SCENARIOS:
            tr_m1 = (df_dev["Scenario"] != sc_target).to_numpy()
            clf_s1 = s_builder()
            clf_s1.fit(z_dev[tr_m1], y_dev_sup[tr_m1])
            te_m1 = (df_vault["Scenario"] == sc_target).to_numpy()
            single_loaso_probs[te_m1] = clf_s1.predict_proba(z_vault[te_m1])[:, 1]
        m_single_loaso = evaluate_predictions(df_vault, single_loaso_probs, 0.5, boundary_keys)

        loaso_rows.append(
            {
                "model": s_name,
                "seen_f1_raw": m_vlt["f1_raw"],
                "single_scenario_loaso_f1_raw": m_single_loaso["f1_raw"],
                "single_scenario_loaso_roc_auc": m_single_loaso["roc_auc_raw"],
                "family_loaso_f1_raw": m_loaso["f1_raw"],
                "family_loaso_roc_auc": m_loaso["roc_auc_raw"],
                "family_loaso_recall_raw": m_loaso["recall_raw"],
                "rec_Deauth": per_holdout_rec["Deauth"],
                "rec_Disas": per_holdout_rec["Disas"],
                "rec_ReAssoc": per_holdout_rec["(Re)Assoc"],
                "rec_Rogue_AP": per_holdout_rec["Rogue_AP"],
                "rec_Evil_Twin": per_holdout_rec["Evil_Twin"],
            }
        )
        leaderboard_rows.append(
            {
                "model": f"{s_name} [Zero-Day Family LOASO]",
                "paradigm": "Supervised (Zero-Day LOASO)",
                "attack_labels_used": "Unseen Attack Family Held Out",
                "flash_kb_est": s_kb,
                "dev_roc_auc": np.nan,
                "dev_pr_auc": np.nan,
                "dev_f1_raw": np.nan,
                "dev_mcc_raw": np.nan,
                "dev_f1_boundary_audited": np.nan,
                "dev_fp_outside_boundary": np.nan,
                "dev_recall_raw": np.nan,
                "dev_fpr_raw": np.nan,
                "vault_roc_auc": m_loaso["roc_auc_raw"],
                "vault_pr_auc": m_loaso["pr_auc_raw"],
                "vault_recall_at_1pct_fpr": m_loaso["recall_at_1pct_fpr"],
                "vault_accuracy_raw": m_loaso["accuracy_raw"],
                "vault_balanced_accuracy_raw": m_loaso["balanced_accuracy_raw"],
                "vault_specificity_raw": m_loaso["specificity_raw"],
                "vault_f1_raw": m_loaso["f1_raw"],
                "vault_macro_f1_raw": m_loaso["macro_scenario_f1_raw"],
                "vault_precision_raw": m_loaso["precision_raw"],
                "vault_recall_raw": m_loaso["recall_raw"],
                "vault_mcc_raw": m_loaso["mcc_raw"],
                "vault_fpr_raw": m_loaso["fpr_raw"],
                "vault_fnr_raw": m_loaso["fnr_raw"],
                "vault_tp_raw": m_loaso["tp_raw"],
                "vault_tn_raw": m_loaso["tn_raw"],
                "vault_fp_raw": m_loaso["fp_count_raw"],
                "vault_fn_raw": m_loaso["fn_raw"],
                "vault_est_fa_per_hour": m_loaso["est_fa_per_hour_raw"],
                "vault_mean_detect_latency_ms": m_loaso["mean_detect_latency_ms"],
                "vault_episodes_detected": m_loaso["episodes_detected"],
                "vault_episodes_total": m_loaso["episodes_total"],
                "vault_f1_boundary_audited": m_loaso["f1_boundary_audited"],
                "vault_fpr_outside_boundary": m_loaso["fpr_outside_boundary"],
                "vault_rec_Deauth": per_holdout_rec["Deauth"],
                "vault_rec_Disas": per_holdout_rec["Disas"],
                "vault_rec_ReAssoc": per_holdout_rec["(Re)Assoc"],
                "vault_rec_Rogue_AP": per_holdout_rec["Rogue_AP"],
                "vault_rec_Evil_Twin": per_holdout_rec["Evil_Twin"],
            }
        )

    df_lb = pd.DataFrame(leaderboard_rows)
    df_lb.to_csv(paths.results_dir / "ewids_master_leaderboard.csv", index=False)
    pd.DataFrame(loaso_rows).to_csv(paths.results_dir / "ewids_supervised_loaso_detail.csv", index=False)

    y_vault_raw = df_vault["is_attack"].to_numpy(dtype=int)
    npz_payload: dict[str, np.ndarray] = {"y_vault_raw": y_vault_raw}
    for k_name, s_arr in curve_scores_vault.items():
        fpr_c, tpr_c, _ = roc_curve(y_vault_raw, s_arr)
        prec_c, rec_c, _ = precision_recall_curve(y_vault_raw, s_arr)
        npz_payload[f"{k_name}_fpr"] = fpr_c
        npz_payload[f"{k_name}_tpr"] = tpr_c
        npz_payload[f"{k_name}_prec"] = prec_c
        npz_payload[f"{k_name}_rec"] = rec_c
    np.savez_compressed(paths.results_dir / "ewids_curves_data.npz", **npz_payload)

    # 4. Seven-Stage Component Ablation Study
    ef_val, rf_val = ewids._branches_fp32(z_val)
    ef_dev, rf_dev = ewids._branches_fp32(z_dev)
    ef_vlt, rf_vlt = ewids._branches_fp32(z_vault)

    ablation_rows: list[dict[str, object]] = []
    ablation_configs = [
        ("1. Plain MSE-DAE (Single-Window)", mse_dae_score(z_val), mse_dae_score(z_dev), mse_dae_score(z_vault), "none"),
        ("2. Student-t Huber-DAE Only (Single-Window)", rf_val, rf_dev, rf_vlt, "none"),
        ("3. Gaussian Shrinkage Mahalanobis (Single-Window)", maha_gauss(z_val), maha_gauss(z_dev), maha_gauss(z_vault), "none"),
        ("4. Whitened Student-t Subspace Energy Only (Single-Window)", ef_val, ef_dev, ef_vlt, "none"),
        ("5. Dual-View Energy + Huber-DAE (Single-Window)", ewids.raw_window_score(z_val, "int16"), ewids.raw_window_score(z_dev, "int16"), ewids.raw_window_score(z_vault, "int16"), "none"),
        ("6a. + Causal 3-Window Median (Trailing-Edge Lag)", ewids.raw_window_score(z_val, "int16"), ewids.raw_window_score(z_dev, "int16"), ewids.raw_window_score(z_vault, "int16"), "median3"),
        ("6b. Full EWIDS-16 QAT INT16 (+ Causal Asymmetric Spike Filter)", ewids.raw_window_score(z_val, "int16"), ewids.raw_window_score(z_dev, "int16"), ewids.raw_window_score(z_vault, "int16"), "asym"),
    ]
    for stage_name, sv_r, sd_r, sq_r, filt_mode in ablation_configs:
        if filt_mode == "median3":
            sv_c, sd_c, sq_c = causal_median3_filter(df_val, sv_r), causal_median3_filter(df_dev, sd_r), causal_median3_filter(df_vault, sq_r)
        elif filt_mode == "asym":
            sv_c, sd_c, sq_c = causal_spike_filter(df_val, sv_r), causal_spike_filter(df_dev, sd_r), causal_spike_filter(df_vault, sq_r)
        else:
            sv_c, sd_c, sq_c = sv_r, sd_r, sq_r
        tau_c = float(np.quantile(sv_c, 0.995) + 0.75 * np.std(sv_c))
        tau_q995 = float(np.quantile(sv_c, 0.995))
        md = evaluate_predictions(df_dev, sd_c, tau_c, boundary_keys)
        mv = evaluate_predictions(df_vault, sq_c, tau_c, boundary_keys)
        mv_q = evaluate_predictions(df_vault, sq_c, tau_q995, boundary_keys)
        ablation_rows.append(
            {
                "stage": stage_name,
                "dev_roc_auc": md["roc_auc_raw"],
                "dev_f1_raw": md["f1_raw"],
                "dev_f1_boundary_audited": md["f1_boundary_audited"],
                "dev_fp_outside_boundary": md["fp_outside_boundary"],
                "vault_roc_auc": mv["roc_auc_raw"],
                "vault_pr_auc": mv["pr_auc_raw"],
                "vault_accuracy_raw": mv["accuracy_raw"],
                "vault_specificity_raw": mv["specificity_raw"],
                "vault_balanced_accuracy_raw": mv["balanced_accuracy_raw"],
                "vault_f1_raw": mv["f1_raw"],
                "vault_f1_at_q995": mv_q["f1_raw"],
                "vault_recall_at_q995": mv_q["recall_raw"],
                "vault_mcc_raw": mv["mcc_raw"],
                "vault_precision_raw": mv["precision_raw"],
                "vault_recall_raw": mv["recall_raw"],
                "vault_fpr_raw": mv["fpr_raw"],
                "vault_fnr_raw": mv["fnr_raw"],
                "vault_tp_raw": mv["tp_raw"],
                "vault_tn_raw": mv["tn_raw"],
                "vault_fp_raw": mv["fp_count_raw"],
                "vault_fn_raw": mv["fn_raw"],
            }
        )
    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(paths.results_dir / "ewids_component_ablation.csv", index=False)

    # 4b. DSP & Feature-Plane Ablation Study (Dual-IIR, Hann-FFT 64, Haar DWT L2, Wiener SFM, Planes 1-4)
    dsp_abl_specs: list[tuple[str, str, list[str]]] = [
        ("Full EWIDS-16 (All 4 Planes)", "Baseline", list(EWIDS_16_FEATURES)),
        (
            "w/o Dual-IIR RSSI (rssi_dual_iir_res)",
            "Leave-One-DSP-Feature-Out",
            [c for c in EWIDS_16_FEATURES if c != "rssi_dual_iir_res"],
        ),
        (
            "w/o Hann-FFT 64 (beacon_fft_comb_ratio)",
            "Leave-One-DSP-Feature-Out",
            [c for c in EWIDS_16_FEATURES if c != "beacon_fft_comb_ratio"],
        ),
        (
            "w/o Haar DWT L2 (haar_dwt_burst_ratio)",
            "Leave-One-DSP-Feature-Out",
            [c for c in EWIDS_16_FEATURES if c != "haar_dwt_burst_ratio"],
        ),
        (
            "w/o Wiener SFM (psd_spectral_flatness)",
            "Leave-One-DSP-Feature-Out",
            [c for c in EWIDS_16_FEATURES if c != "psd_spectral_flatness"],
        ),
        (
            "w/o Plane 1 (Mgmt & Broadcast Dynamics)",
            "Leave-One-Plane-Out",
            [c for c in EWIDS_16_FEATURES if c not in EWIDS_16_FEATURES[0:4]],
        ),
        (
            "w/o Plane 2 (Per-BSSID Seq, RSN/IE, TSF)",
            "Leave-One-Plane-Out",
            [c for c in EWIDS_16_FEATURES if c not in EWIDS_16_FEATURES[4:8]],
        ),
        (
            "w/o Plane 3 (All 4 Time-Frequency DSP Features)",
            "Leave-One-Plane-Out",
            [c for c in EWIDS_16_FEATURES if c not in EWIDS_16_FEATURES[8:12]],
        ),
        (
            "w/o Plane 4 (PHY Airtime, NAV, EAPOL)",
            "Leave-One-Plane-Out",
            [c for c in EWIDS_16_FEATURES if c not in EWIDS_16_FEATURES[12:16]],
        ),
    ]
    dsp_abl_rows: list[dict[str, object]] = []
    for cfg_name, group_name, sub_cols in dsp_abl_specs:
        m_sub = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=42, qat_int16=False).fit(
            df_fit[sub_cols].to_numpy(), df_val, sub_cols
        )
        sq_sub = m_sub.score_dataframe(df_vault, sub_cols, mode="fp32", causal=True)
        mv_sub = evaluate_predictions(df_vault, sq_sub, m_sub.tau_fp32_, boundary_keys)
        dsp_abl_rows.append(
            {
                "config": cfg_name,
                "ablation_group": group_name,
                "n_features": len(sub_cols),
                "vault_roc_auc": mv_sub["roc_auc_raw"],
                "vault_pr_auc": mv_sub["pr_auc_raw"],
                "vault_accuracy_raw": mv_sub["accuracy_raw"],
                "vault_balanced_accuracy_raw": mv_sub["balanced_accuracy_raw"],
                "vault_specificity_raw": mv_sub["specificity_raw"],
                "vault_f1_raw": mv_sub["f1_raw"],
                "vault_precision_raw": mv_sub["precision_raw"],
                "vault_recall_raw": mv_sub["recall_raw"],
                "vault_mcc_raw": mv_sub["mcc_raw"],
                "vault_fpr_raw": mv_sub["fpr_raw"],
                "vault_fnr_raw": mv_sub["fnr_raw"],
                "rec_Deauth": mv_sub["rec_Deauth"],
                "rec_Disas": mv_sub["rec_Disas"],
                "rec_ReAssoc": mv_sub["rec_ReAssoc"],
                "rec_Rogue_AP": mv_sub["rec_Rogue_AP"],
                "rec_Evil_Twin": mv_sub["rec_Evil_Twin"],
            }
        )
    df_dsp_abl = pd.DataFrame(dsp_abl_rows)
    df_dsp_abl.to_csv(paths.results_dir / "ewids_dsp_feature_ablation.csv", index=False)

    # 5. Feature Dimension Sweep: D in {8, 12, 16, 24, 30}
    cols_8 = [EWIDS_16_FEATURES[i] for i in [0, 1, 4, 5, 8, 9, 12, 15]]
    cols_12 = [EWIDS_16_FEATURES[i] for i in [0, 1, 3, 4, 5, 6, 8, 9, 10, 12, 13, 15]]
    cols_30 = [c for c in FEATURE_POOL_32 if c not in ("fcs_error_ratio", "cck_lowrate_ratio")]
    extra_for_24 = [c for c in cols_30 if c not in EWIDS_16_FEATURES and c != "psd_spectral_entropy"][:8]
    cols_24 = EWIDS_16_FEATURES + extra_for_24

    dim_rows: list[dict[str, object]] = []
    for d_cols in [cols_8, cols_12, EWIDS_16_FEATURES, cols_24, cols_30]:
        d_len = len(d_cols)
        m_d = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=42).fit(df_fit[d_cols].to_numpy(), df_val, d_cols)
        sq_d = m_d.score_dataframe(df_vault, d_cols, mode="fp32", causal=True)
        mv_d = evaluate_predictions(df_vault, sq_d, m_d.tau_fp32_, boundary_keys)
        s16_bytes = (
            (d_len * d_len + d_len * 16 + 16 * 8 + 8 * 16 + 16 * d_len) * 2
            + (16 + 8 + 16 + d_len + 3 * d_len + 9) * 4
        )
        dim_rows.append(
            {
                "num_features": d_len,
                "int16_flash_kb": round(s16_bytes / 1024.0, 2),
                "vault_roc_auc": mv_d["roc_auc_raw"],
                "vault_f1_raw": mv_d["f1_raw"],
                "vault_mcc_raw": mv_d["mcc_raw"],
                "vault_recall_raw": mv_d["recall_raw"],
                "vault_fpr_raw": mv_d["fpr_raw"],
            }
        )
    df_dim = pd.DataFrame(dim_rows)
    df_dim.to_csv(paths.results_dir / "ewids_dimension_sweep.csv", index=False)

    # 6. Contamination-Resilient Local Calibration Experiment
    cal_rows: list[dict[str, object]] = []
    atk_cal_sample = df_dev[df_dev["is_attack"] == 1].head(40)[EWIDS_16_FEATURES].to_numpy()
    clean_cal_sample = df_val.head(40)[EWIDS_16_FEATURES].to_numpy().copy()
    clean_cal_sample[:, 7] += 1.2

    for case_name, cal_buf in [
        ("Clean Ambient Multi-AP Calibration (40 wins = 10s)", clean_cal_sample),
        ("Contaminated Calibration During Active Attack (40 wins = 10s)", atk_cal_sample),
    ]:
        xl_c = sym_log1p(cal_buf)
        naive_med = np.median(xl_c, axis=0)
        naive_sc = np.maximum(1.4826 * np.median(np.abs(xl_c - naive_med), axis=0), ewids.scaler.scale_)
        z_vlt_naive = np.clip((sym_log1p(df_vault[EWIDS_16_FEATURES].to_numpy()) - naive_med) / naive_sc, -32.0, 32.0)
        s_vlt_naive = causal_spike_filter(df_vault, ewids.raw_window_score(z_vlt_naive, "int16"))
        mv_naive = evaluate_predictions(df_vault, s_vlt_naive, ewids.tau_int16_, boundary_keys)

        z_check = ewids.scaler.transform(cal_buf)
        raw_check = ewids.raw_window_score(z_check, "int16")
        contam_frac = float(np.mean(raw_check >= ewids.cal_gate_int16_))
        rejected = contam_frac > 0.10
        if rejected:
            z_vlt_gated = ewids.scaler.transform(df_vault[EWIDS_16_FEATURES].to_numpy())
        else:
            z_vlt_gated = np.clip((sym_log1p(df_vault[EWIDS_16_FEATURES].to_numpy()) - naive_med) / ewids.scaler.scale_, -32.0, 32.0)
        s_vlt_gated = causal_spike_filter(df_vault, ewids.raw_window_score(z_vlt_gated, "int16"))
        mv_gated = evaluate_predictions(df_vault, s_vlt_gated, ewids.tau_int16_, boundary_keys)

        cal_rows.append(
            {
                "scenario": case_name,
                "contaminated_win_frac": contam_frac,
                "risk_gate_decision": "REJECTED_ROLLBACK_NVS" if rejected else "ACCEPTED_SAVE_NVS_CRC32",
                "naive_ungated_f1": mv_naive["f1_raw"],
                "naive_ungated_recall": mv_naive["recall_raw"],
                "risk_gated_f1": mv_gated["f1_raw"],
                "risk_gated_recall": mv_gated["recall_raw"],
            }
        )
    df_cal = pd.DataFrame(cal_rows)
    df_cal.to_csv(paths.results_dir / "ewids_calibration_resilience.csv", index=False)

    # 7. Five-Method Causal DSP Front-End Benchmark
    df_dsp = run_dsp_frontend_benchmark()
    df_dsp.to_csv(paths.results_dir / "ewids_dsp_frontend_benchmark.csv", index=False)

    # 8. 5-Baseline (+ XGBoost) x 3-Protocol Comparison
    proto_rows: list[dict[str, object]] = []

    def append_proto_row(
        protocol: str,
        leaky_ref: bool,
        model_name: str,
        paradigm: str,
        flash_kb: float,
        tau_rule: str,
        y_true: np.ndarray,
        scores: np.ndarray,
        tau: float,
    ) -> None:
        y_hat = (scores >= tau).astype(int)
        tp = int(np.sum((y_hat == 1) & (y_true == 1)))
        tn = int(np.sum((y_hat == 0) & (y_true == 0)))
        fp = int(np.sum((y_hat == 1) & (y_true == 0)))
        fn = int(np.sum((y_hat == 0) & (y_true == 1)))
        n_pos = max(1, tp + fn)
        n_neg = max(1, tn + fp)
        tpr = float(tp / n_pos)
        tnr = float(tn / n_neg)
        proto_rows.append(
            {
                "protocol": protocol,
                "leaky_reference": leaky_ref,
                "model": model_name,
                "paradigm": paradigm,
                "flash_kb": flash_kb,
                "threshold_rule": tau_rule,
                "n_test": len(y_true),
                "roc_auc": float(roc_auc_score(y_true, scores)),
                "pr_auc": float(average_precision_score(y_true, scores)),
                "recall_at_1pct_fpr": recall_at_fpr(y_true, scores, 0.01),
                "accuracy": float((tp + tn) / max(1, len(y_true))),
                "balanced_accuracy": 0.5 * (tpr + tnr),
                "specificity": tnr,
                "f1_raw": float(f1_score(y_true, y_hat, zero_division=0)),
                "mcc_raw": float(matthews_corrcoef(y_true, y_hat)),
                "precision_raw": float(precision_score(y_true, y_hat, zero_division=0)),
                "recall_raw": tpr,
                "fpr_raw": float(fp / n_neg),
                "fnr_raw": float(fn / n_pos),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }
        )

    df_pool = pd.concat([df_tn, df_dev], ignore_index=True)
    strat_key = df_pool["Scenario"].astype(str) + "_" + df_pool["is_attack"].astype(str)
    idx_all = np.arange(len(df_pool))
    idx_tr_r, idx_te_r = train_test_split(idx_all, test_size=0.20, stratify=strat_key, random_state=42)
    df_tr_r = df_pool.iloc[idx_tr_r].reset_index(drop=True)
    df_te_r = df_pool.iloc[idx_te_r].reset_index(drop=True)
    df_tr_r_norm = df_tr_r[df_tr_r["is_attack"] == 0].reset_index(drop=True)
    n_r_fit = int(0.85 * len(df_tr_r_norm))
    df_r_fit = df_tr_r_norm.iloc[:n_r_fit].reset_index(drop=True)
    df_r_val = df_tr_r_norm.iloc[n_r_fit:].reset_index(drop=True)

    ewids_r = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=42).fit(df_r_fit[EWIDS_16_FEATURES].to_numpy(), df_r_val, EWIDS_16_FEATURES)
    z_r_fit = ewids_r.scaler.transform(df_r_fit[EWIDS_16_FEATURES].to_numpy())
    z_r_val = ewids_r.scaler.transform(df_r_val[EWIDS_16_FEATURES].to_numpy())
    z_r_tr_all = ewids_r.scaler.transform(df_tr_r[EWIDS_16_FEATURES].to_numpy())
    z_r_te = ewids_r.scaler.transform(df_te_r[EWIDS_16_FEATURES].to_numpy())
    y_r_tr = df_tr_r["is_attack"].to_numpy(dtype=int)
    y_r_te = df_te_r["is_attack"].to_numpy(dtype=int)

    sv_er = ewids_r.raw_window_score(z_r_val, "int16")
    st_er = ewids_r.raw_window_score(z_r_te, "int16")
    append_proto_row("Random_80_20_Leaky_Ref", True, "EWIDS-16 (QAT INT16 PIE SIMD)", "Proposed Edge AD", 2.44, "Val_Normal q99.5", y_r_te, st_er, float(np.quantile(sv_er, 0.995)))

    ifo_r = IsolationForest(n_estimators=200, random_state=42, n_jobs=-1).fit(z_r_fit)
    append_proto_row("Random_80_20_Leaky_Ref", True, "Isolation Forest (200 trees)", "Unsupervised Tree", 68.0, "Val_Normal q99.5", y_r_te, -ifo_r.score_samples(z_r_te), float(np.quantile(-ifo_r.score_samples(z_r_val), 0.995)))
    oc_r = OneClassSVM(kernel="rbf", nu=0.02, gamma="scale").fit(z_r_fit)
    append_proto_row("Random_80_20_Leaky_Ref", True, "One-Class SVM (RBF)", "Unsupervised Kernel", 34.0, "Val_Normal q99.5", y_r_te, -oc_r.score_samples(z_r_te), float(np.quantile(-oc_r.score_samples(z_r_val), 0.995)))
    append_proto_row("Random_80_20_Leaky_Ref", True, "ECOD (Li et al., TKDE 2023)", "Unsupervised Tail", 48.0, "Val_Normal q99.5", y_r_te, ecod_score(z_r_fit, z_r_te), float(np.quantile(ecod_score(z_r_fit, z_r_val), 0.995)))
    kr_v, kr_t = kitnet_fit_and_score(z_r_fit, [z_r_val, z_r_te])
    append_proto_row("Random_80_20_Leaky_Ref", True, "KitNET (Mirsky et al., NDSS)", "Unsupervised AE", 6.4, "Val_Normal q99.5", y_r_te, np.log1p(kr_t), float(np.quantile(np.log1p(kr_v), 0.995)))

    for sup_nm, sup_clf, sup_kb in [
        ("LightGBM (200 trees)", lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1), 78.0),
        ("XGBoost (200 trees)", xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, eval_metric="logloss", random_state=42, n_jobs=-1), 84.0),
    ]:
        sup_clf.fit(z_r_tr_all, y_r_tr)
        append_proto_row("Random_80_20_Leaky_Ref", True, sup_nm, "Supervised Reference", sup_kb, "p >= 0.50", y_r_te, sup_clf.predict_proba(z_r_te)[:, 1], 0.50)

    unsup_5_specs = [
        ("EWIDS-16 (QAT INT16 PIE SIMD)", "Proposed Edge AD", 2.44, f"Deployed tau_int16 ({ewids.tau_int16_:.3f})", causal_spike_filter(df_val, ewids.raw_window_score(z_val, "int16")), causal_spike_filter(df_vault, ewids.raw_window_score(z_vault, "int16")), float(ewids.tau_int16_)),
        ("Isolation Forest (200 trees)", "Unsupervised Tree", 68.0, "Val_Normal q99.5", causal_spike_filter(df_val, -iforest.score_samples(z_val)), causal_spike_filter(df_vault, -iforest.score_samples(z_vault)), None),
        ("One-Class SVM (RBF)", "Unsupervised Kernel", 34.0, "Val_Normal q99.5", causal_spike_filter(df_val, -ocsvm.score_samples(z_val)), causal_spike_filter(df_vault, -ocsvm.score_samples(z_vault)), None),
        ("ECOD (Li et al., TKDE 2023)", "Unsupervised Tail", 48.0, "Val_Normal q99.5", causal_spike_filter(df_val, ecod_score(z_fit, z_val)), causal_spike_filter(df_vault, ecod_score(z_fit, z_vault)), None),
        ("KitNET (Mirsky et al., NDSS)", "Unsupervised AE", 6.4, "Val_Normal q99.5", causal_spike_filter(df_val, np.log1p(kit_v)), causal_spike_filter(df_vault, np.log1p(kit_q)), None),
    ]
    for nm, pdg, kb, trule, sv_u, sq_u, fixed_tau in unsup_5_specs:
        t_use = fixed_tau if fixed_tau is not None else float(np.quantile(sv_u, 0.995))
        append_proto_row("Chronological_15s_Purge", False, nm, pdg, kb, trule, y_vault_raw, sq_u, t_use)
        append_proto_row("Zero_Day_Family_LOASO", False, nm, pdg, kb, trule, y_vault_raw, sq_u, t_use)

    tr_early_dev_idx: list[int] = []
    te_future_vlt_idx: list[int] = []
    for sc in AWID3_SCENARIOS:
        sd_sc = df_dev[df_dev["Scenario"] == sc]
        sv_sc = df_vault[df_vault["Scenario"] == sc]
        ad_sc = sd_sc[sd_sc["is_attack"] == 1]
        cut_early = int(ad_sc["seq_idx"].min() + 0.45 * (ad_sc["seq_idx"].max() - ad_sc["seq_idx"].min()))
        tr_early_dev_idx.extend(ad_sc[ad_sc["seq_idx"] <= cut_early].index.tolist())
        te_future_vlt_idx.extend(sv_sc[(sv_sc["is_attack"] == 0) | (sv_sc["seq_idx"] > cut_early + PURGE_GAP_WINDOWS)].index.tolist())
    z_tr_chrono = np.vstack([z_fit, z_dev[tr_early_dev_idx]])
    y_tr_chrono = np.concatenate([np.zeros(len(z_fit), dtype=int), np.ones(len(tr_early_dev_idx), dtype=int)])
    z_te_chrono = z_vault[te_future_vlt_idx]
    y_te_chrono = df_vault.loc[te_future_vlt_idx, "is_attack"].to_numpy(dtype=int)

    for sup_nm, sup_builder, sup_kb in [
        ("LightGBM (200 trees)", lambda: lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=42, verbose=-1), 78.0),
        ("XGBoost (200 trees)", lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, eval_metric="logloss", random_state=42, n_jobs=-1), 84.0),
    ]:
        clf_ch = sup_builder()
        clf_ch.fit(z_tr_chrono, y_tr_chrono)
        p_ch = clf_ch.predict_proba(z_te_chrono)[:, 1]
        append_proto_row("Chronological_15s_Purge", False, sup_nm, "Supervised Reference", sup_kb, "p >= 0.50", y_te_chrono, p_ch, 0.50)

        loaso_p = np.zeros(len(df_vault), dtype=np.float64)
        for sc_target, excluded_list in family_holdout.items():
            tr_m = ~df_dev["Scenario"].isin(excluded_list).to_numpy()
            clf_lz = sup_builder()
            clf_lz.fit(z_dev[tr_m], y_dev_sup[tr_m])
            te_m = (df_vault["Scenario"] == sc_target).to_numpy()
            loaso_p[te_m] = clf_lz.predict_proba(z_vault[te_m])[:, 1]
        append_proto_row("Zero_Day_Family_LOASO", False, sup_nm, "Supervised Reference", sup_kb, "p >= 0.50", y_vault_raw, loaso_p, 0.50)

    df_proto = pd.DataFrame(proto_rows)
    df_proto.to_csv(paths.results_dir / "ewids_protocol_comparison_5baselines.csv", index=False)

    # 9. Comprehensive 6-Tier Quantization & Execution Backend Study
    qc = load_verified_qemu_cycles(
        paths.results_dir / "device" if (paths.results_dir / "device/verification_summary.json").is_file()
        else paths.logs_dir
    )
    raw_fp32_vlt = ewids.raw_window_score(z_vault, "fp32")
    raw_ptq_s16_vlt = ewids_ptq.raw_window_score(z_vault, "int16")
    raw_ptq_fp32_vlt = ewids_ptq.raw_window_score(z_vault, "fp32")
    raw_s16_vlt = ewids.raw_window_score(z_vault, "int16")
    raw_s8_vlt = ewids.raw_window_score(z_vault, "int8")
    raw_s8_pc_vlt = ewids.raw_window_score(z_vault, "int8_per_channel")

    sm_fp32_vlt = causal_spike_filter(df_vault, raw_fp32_vlt)
    sm_ptq_s16_vlt = causal_spike_filter(df_vault, raw_ptq_s16_vlt)
    sm_s16_vlt = causal_spike_filter(df_vault, raw_s16_vlt)
    sm_s8_vlt = causal_spike_filter(df_vault, raw_s8_vlt)
    sm_s8_pc_vlt = causal_spike_filter(df_vault, raw_s8_pc_vlt)

    quant_specs = [
        ("EWIDS-16 FP32", "FP32 (IEEE-754)", "Xtensa FPU Scalar", 4548, 4.44, raw_fp32_vlt, raw_fp32_vlt, sm_fp32_vlt, ewids.tau_fp32_, qc["micro_fp32"], qc["live_fp32"]),
        ("EWIDS-16 PTQ INT16", "PTQ INT16 (No QAT)", "Python reference", 2500, 2.44, raw_ptq_fp32_vlt, raw_ptq_s16_vlt, sm_ptq_s16_vlt, ewids_ptq.tau_int16_, None, None),
        ("EWIDS-16 QAT INT16 Scalar", "QAT INT16 (Q6.9xQ4.11)", "C17 int64_t Scalar", 2500, 2.44, raw_fp32_vlt, raw_s16_vlt, sm_s16_vlt, ewids.tau_int16_, qc["micro_s16_scal"], qc["live_s16_scal"]),
        ("EWIDS-16 QAT INT16 PIE SIMD", "QAT INT16 (Q6.9xQ4.11)", "Xtensa PIE 128-bit SIMD", 2500, 2.44, raw_fp32_vlt, raw_s16_vlt, sm_s16_vlt, ewids.tau_int16_, qc["micro_s16_simd"], qc["live_s16_simd"]),
        ("EWIDS-16 INT8 Per-Tensor Scalar", "INT8 Per-Tensor", "C17 int32_t Scalar", 1624, 1.59, raw_fp32_vlt, raw_s8_vlt, sm_s8_vlt, ewids.tau_int8_, qc["micro_s8_scal"], qc["live_s8_scal"]),
        ("EWIDS-16 INT8 Per-Tensor PIE SIMD", "INT8 Per-Tensor", "Xtensa PIE 128-bit SIMD", 1624, 1.59, raw_fp32_vlt, raw_s8_vlt, sm_s8_vlt, ewids.tau_int8_, qc["micro_s8_simd"], qc["live_s8_simd"]),
        ("EWIDS-16 INT8 Per-Channel (Ablation)", "INT8 Per-Channel", "Python Reference (Row Scales)", 1892, 1.85, raw_fp32_vlt, raw_s8_pc_vlt, sm_s8_pc_vlt, ewids.tau_int8_per_channel_, None, None),
    ]

    quant_rows: list[dict[str, object]] = []
    for var_name, prec, backend, w_bytes, w_kb, ref_arr, r_sc, sm_sc, tau_v, mc, lc in quant_specs:
        mv_o = evaluate_predictions(df_vault, sm_sc, float(tau_v), boundary_keys)
        sqnr = compute_sqnr_db(ref_arr, r_sc)
        r_corr = float(np.corrcoef(ref_arr, r_sc)[0, 1])
        quant_rows.append(
            {
                "variant": var_name,
                "precision_mode": prec,
                "execution_backend": backend,
                "weight_bytes": w_bytes,
                "weight_flash_kb": w_kb,
                "sqnr_db_vs_fp32": round(sqnr, 2) if np.isfinite(sqnr) else "inf",
                "pearson_r_vs_fp32": round(r_corr, 6),
                "max_abs_diff_vs_fp32": round(float(np.max(np.abs(ref_arr - r_sc))), 6),
                "vault_roc_auc": mv_o["roc_auc_raw"],
                "vault_pr_auc": mv_o["pr_auc_raw"],
                "vault_accuracy_raw": mv_o["accuracy_raw"],
                "vault_specificity_raw": mv_o["specificity_raw"],
                "vault_balanced_accuracy_raw": mv_o["balanced_accuracy_raw"],
                "vault_f1_raw": mv_o["f1_raw"],
                "vault_mcc_raw": mv_o["mcc_raw"],
                "vault_precision_raw": mv_o["precision_raw"],
                "vault_recall_raw": mv_o["recall_raw"],
                "vault_fpr_raw": mv_o["fpr_raw"],
                "vault_fnr_raw": mv_o["fnr_raw"],
                "qemu_microkernel_cycles": mc if mc is not None else np.nan,
                "qemu_dualcore_cycles": lc if lc is not None else np.nan,
            }
        )

    df_quant = pd.DataFrame(quant_rows)
    df_quant.to_csv(paths.results_dir / "ewids_quantization_study.csv", index=False)
    df_opt = df_quant[
        df_quant["variant"].isin(
            [
                "EWIDS-16 FP32",
                "EWIDS-16 QAT INT16 Scalar",
                "EWIDS-16 QAT INT16 PIE SIMD",
                "EWIDS-16 INT8 Per-Tensor PIE SIMD",
            ]
        )
    ].copy()
    df_opt.to_csv(paths.results_dir / "ewids_optimization_sweep.csv", index=False)

    sha_after = compute_sha256(vault_path)
    if sha_after != EXPECTED_VAULT_SHA256:
        raise RuntimeError(f"Test split SHA-256 changed during run: {sha_after}")

    summary = {
        "vault_sha256_before": sha_before,
        "vault_sha256_after": sha_after,
        "vault_integrity_verified": (sha_before == sha_after == EXPECTED_VAULT_SHA256),
        "awid3_scenarios": list(AWID3_SCENARIOS),
        "window_sec": WINDOW_SEC,
        "purge_gap_windows_per_scenario": PURGE_GAP_WINDOWS,
        "purge_gap_seconds_per_scenario": PURGE_GAP_WINDOWS * WINDOW_SEC,
        "total_purged_windows": purged_total,
        "n_fit_normal": len(df_fit),
        "n_val_normal": len(df_val),
        "n_sandbox_dev": len(df_dev),
        "n_blind_vault": len(df_vault),
        "ewids_16_features": EWIDS_16_FEATURES,
        "ewids_fit_time_s": round(ewids_fit_s, 4),
        "weight_bytes_exact": {"fp32": 4548, "int16": 2500, "int8_per_tensor": 1624, "int8_per_channel": 1892},
        "weight_flash_kb_exact": {"fp32": 4.44, "int16": 2.44, "int8_per_tensor": 1.59, "int8_per_channel": 1.85},
        "tau_fp32": ewids.tau_fp32_,
        "tau_int16": ewids.tau_int16_,
        "tau_int8": ewids.tau_int8_,
        "tau_int8_per_channel": ewids.tau_int8_per_channel_,
        "cal_gate_int16": ewids.cal_gate_int16_,
        "model_manifest": manifest,
    }
    (paths.results_dir / "ewids_benchmark_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    ewids_row = df_lb[df_lb["model"] == "EWIDS-16 (Proposed QAT INT16 PIE SIMD)"].iloc[0]
    log.info(
        "EWIDS-16 QAT INT16 Test | ROC-AUC=%.4f | PR-AUC=%.4f | F1=%.4f | MCC=%.4f | Recall=%.4f | FPR=%.4f | Latency=%.1f ms",
        ewids_row["vault_roc_auc"],
        ewids_row["vault_pr_auc"],
        ewids_row["vault_f1_raw"],
        ewids_row["vault_mcc_raw"],
        ewids_row["vault_recall_raw"],
        ewids_row["vault_fpr_raw"],
        ewids_row["vault_mean_detect_latency_ms"],
    )
    log.info("Quantization Study Summary:\n%s", df_quant[["variant", "weight_flash_kb", "sqnr_db_vs_fp32", "pearson_r_vs_fp32", "vault_f1_raw", "vault_fpr_raw"]].to_string(index=False))
    log.info("Test split SHA-256 unchanged: %s", sha_after)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the frozen EWIDS-16 benchmark and export candidate artifacts.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Derived AWID3 Parquet directory (or set EWIDS_DATA_DIR).")
    parser.add_argument("--results-dir", type=Path, default=None, help="Output results directory.")
    parser.add_argument("--artifacts-dir", type=Path, default=None, help="Output portable model artifacts directory.")
    export = parser.add_mutually_exclusive_group()
    export.add_argument("--export-c", action="store_true", help="Export candidate C headers inside the run artifacts.")
    export.add_argument("--skip-c-export", action="store_false", dest="export_c", help=argparse.SUPPRESS)
    parser.set_defaults(export_c=False)
    parser.add_argument("--refresh-cycles-only", action="store_true", help="Refresh QEMU cycles in CSVs from verification_summary.json.")
    args = parser.parse_args(argv)

    results_dir = args.results_dir
    artifacts_dir = args.artifacts_dir
    if not args.refresh_cycles_only:
        if results_dir is None:
            results_dir = new_results_dir("benchmark")
        if artifacts_dir is None:
            artifacts_dir = results_dir / "artifacts"
    paths = EwidsPaths.resolve(
        data_dir=args.data_dir,
        results_dir=results_dir,
        artifacts_dir=artifacts_dir,
    )
    if args.refresh_cycles_only:
        df = refresh_optimization_cycles(paths)
        print(df[["variant", "weight_flash_kb", "sqnr_db_vs_fp32", "qemu_microkernel_cycles", "qemu_dualcore_cycles"]].to_string(index=False))
        return
    run_benchmark(paths, export_c=args.export_c)


if __name__ == "__main__":
    main()
