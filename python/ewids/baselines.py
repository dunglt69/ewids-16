"""Baseline anomaly detectors and 5-method causal RSSI DSP front-end benchmark."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from ewids.model import train_denoising_autoencoder


def ecod_score(z_fit: np.ndarray, z_eval: np.ndarray, pseudo: float=1.) -> np.ndarray:
    """Empirical CDF Outlier Detection (Li et al., IEEE TKDE 2023)."""
    n_fit, d_dim = z_fit.shape
    sorted_cols = np.sort(z_fit, axis=0)
    scores = np.zeros(len(z_eval), dtype=np.float64)
    for j in range(d_dim):
        col = sorted_cols[:, j]
        p_left = (np.searchsorted(col, z_eval[:, j], side="right") + pseudo) / (n_fit + 2*pseudo)
        p_right = (n_fit - np.searchsorted(col, z_eval[:, j], side="left") + pseudo) / (n_fit + 2*pseudo)
        skew = float(np.mean((col - np.mean(col)) ** 3) / (np.std(col) ** 3 + 1e-8))
        tail = -np.log(p_left) if skew < 0.0 else -np.log(p_right)
        both = np.maximum(-np.log(p_left), -np.log(p_right))
        scores += 0.5 * (tail + both)
    return scores


def copod_score(z_fit: np.ndarray, z_eval: np.ndarray, pseudo: float=1.) -> np.ndarray:
    """Copula-Based Outlier Detection (Li et al., IEEE ICDM 2020)."""
    n_fit, d_dim = z_fit.shape
    sorted_cols = np.sort(z_fit, axis=0)
    scores = np.zeros(len(z_eval), dtype=np.float64)
    for j in range(d_dim):
        col = sorted_cols[:, j]
        u_left = (np.searchsorted(col, z_eval[:, j], side="right") + pseudo) / (n_fit + 2*pseudo)
        u_right = (n_fit - np.searchsorted(col, z_eval[:, j], side="left") + pseudo) / (n_fit + 2*pseudo)
        scores += -np.log(np.minimum(u_left, u_right))
    return scores


def hbos_score(z_fit: np.ndarray, z_eval: np.ndarray, bins: int = 24) -> np.ndarray:
    """Histogram-Based Outlier Score (Goldstein & Dengel, 2012)."""
    scores = np.zeros(len(z_eval), dtype=np.float64)
    for j in range(z_fit.shape[1]):
        lo = float(np.min(z_fit[:, j]) - 1e-4)
        hi = float(np.max(z_fit[:, j]) + 1e-4)
        hist, edges = np.histogram(z_fit[:, j], bins=bins, range=(lo, hi), density=False)
        probs = (hist + 1.0) / (len(z_fit) + bins)
        idx = np.searchsorted(edges[1:-1], z_eval[:, j])
        outside = (z_eval[:, j] < lo) | (z_eval[:, j] > hi)
        density = np.where(outside, 0.25 / (len(z_fit) + bins), probs[idx])
        scores += -np.log(density)
    return scores


def kitnet_fit_and_score(
    z_fit: np.ndarray,
    z_list: list[np.ndarray],
    seed: int = 42,
    epochs: int = 120,
) -> list[np.ndarray]:
    score = fit_kitnet(z_fit, seed, epochs=epochs)
    return [score(arr) for arr in z_list]


def fit_kitnet(z_fit: np.ndarray, seed: int = 42, xp=np, epochs: int=120):
    """KitNET ensemble of 4 plane autoencoders + combiner AE (Mirsky et al., NDSS 2018)."""
    groups = [list(range(4)), list(range(4, 8)), list(range(8, 12)), list(range(12, 16))]
    sub_models = []
    rmses_fit = []
    for gi, gcols in enumerate(groups):
        sub_ae = train_denoising_autoencoder(
            z_fit[:, gcols],
            d_hidden=8,
            d_bottleneck=4,
            epochs=epochs,
            lr=4e-3,
            seed=seed + gi,
            qat_int16=False,
        )
        sub_models.append((gcols, sub_ae))
        zg = z_fit[:, gcols]
        h1 = np.maximum(0.0, zg @ sub_ae["W1"] + sub_ae["b1"])
        h2 = np.maximum(0.0, h1 @ sub_ae["W2"] + sub_ae["b2"])
        h3 = np.maximum(0.0, h2 @ sub_ae["W3"] + sub_ae["b3"])
        out = h3 @ sub_ae["W4"] + sub_ae["b4"]
        rmses_fit.append(np.sqrt(np.mean((out - zg) ** 2, axis=1) + 1e-8))

    phi_fit = np.column_stack(rmses_fit)
    combiner = train_denoising_autoencoder(
        phi_fit, d_hidden=6, d_bottleneck=2, epochs=epochs, lr=4e-3, seed=seed + 99, qat_int16=False
    )

    sub_models = [(cols, {k: xp.asarray(v) for k, v in ae.items()}) for cols, ae in sub_models]
    combiner = {k: xp.asarray(v) for k, v in combiner.items()}

    def eval_kit(z_in: np.ndarray) -> np.ndarray:
        rmses = []
        for gcols, sub_ae in sub_models:
            zg = z_in[:, gcols]
            h1 = xp.maximum(0.0, zg @ sub_ae["W1"] + sub_ae["b1"])
            h2 = xp.maximum(0.0, h1 @ sub_ae["W2"] + sub_ae["b2"])
            h3 = xp.maximum(0.0, h2 @ sub_ae["W3"] + sub_ae["b3"])
            out = h3 @ sub_ae["W4"] + sub_ae["b4"]
            rmses.append(xp.sqrt(xp.mean((out - zg) ** 2, axis=1) + 1e-8))
        phi = xp.column_stack(rmses)
        h1 = xp.maximum(0.0, phi @ combiner["W1"] + combiner["b1"])
        h2 = xp.maximum(0.0, h1 @ combiner["W2"] + combiner["b2"])
        h3 = xp.maximum(0.0, h2 @ combiner["W3"] + combiner["b3"])
        out = h3 @ combiner["W4"] + combiner["b4"]
        return xp.sqrt(xp.mean((out - phi) ** 2, axis=1) + 1e-8)

    return eval_kit


def mcm_fit_and_score(
    z_fit: np.ndarray,
    z_list: list[np.ndarray],
    seed: int = 42,
    epochs: int = 160,
) -> list[np.ndarray]:
    score = fit_mcm(z_fit, seed, epochs=epochs)
    return [score(arr) for arr in z_list]


def fit_mcm(z_fit: np.ndarray, seed: int = 42, xp=np, epochs: int=160):
    """Masked Cell Modeling self-supervised tabular AD (Yin et al., ICLR 2024)."""
    dae = train_denoising_autoencoder(
        z_fit, d_hidden=24, d_bottleneck=12, epochs=epochs, lr=4e-3, seed=seed, qat_int16=False
    )
    masks = np.ones((4, z_fit.shape[1]), dtype=np.float64)
    for k in range(4):
        masks[k, k::4] = 0.0

    masks = xp.asarray(masks)
    dae = {k: xp.asarray(v) for k, v in dae.items()}

    def score_batch(z_in: np.ndarray) -> np.ndarray:
        err = xp.zeros(len(z_in), dtype=xp.float64)
        for k in range(4):
            masked = z_in * masks[k]
            inv_m = 1.0 - masks[k]
            h1 = xp.maximum(0.0, masked @ dae["W1"] + dae["b1"])
            h2 = xp.maximum(0.0, h1 @ dae["W2"] + dae["b2"])
            h3 = xp.maximum(0.0, h2 @ dae["W3"] + dae["b3"])
            out = h3 @ dae["W4"] + dae["b4"]
            err += xp.sum(xp.log1p(((out - z_in) * inv_m) ** 2 / 3.0), axis=1)
        return err

    return score_batch


def vime_fit_and_score(
    z_fit: np.ndarray,
    z_list: list[np.ndarray],
    seed: int = 42,
    epochs: int = 150,
) -> list[np.ndarray]:
    score = fit_vime(z_fit, seed, epochs=epochs)
    return [score(arr) for arr in z_list]


def fit_vime(z_fit: np.ndarray, seed: int = 42, xp=np, epochs: int=150):
    """VIME self-supervised feature and mask estimator (Yoon et al., NeurIPS 2020)."""
    rng = np.random.default_rng(seed)
    n_samples, d_dim = z_fit.shape
    w_enc = rng.normal(0.0, np.sqrt(2.0 / d_dim), (d_dim, 16))
    b_enc = np.zeros(16)
    w_rec = rng.normal(0.0, np.sqrt(1.0 / 16), (16, d_dim))
    b_rec = np.zeros(d_dim)
    w_msk = rng.normal(0.0, np.sqrt(1.0 / 16), (16, d_dim))
    b_msk = np.zeros(d_dim)
    params = [w_enc, b_enc, w_rec, b_rec, w_msk, b_msk]
    mom_1 = [np.zeros_like(p) for p in params]
    mom_2 = [np.zeros_like(p) for p in params]
    step = 0

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, 128):
            xb = z_fit[perm[start : start + 128]]
            nb = len(xb)
            mask = (rng.random(xb.shape) < 0.30).astype(np.float64)
            shuffled = xb[rng.permutation(nb)]
            corrupted = (1.0 - mask) * xb + mask * shuffled
            pre = corrupted @ w_enc + b_enc
            hidden = np.maximum(0.0, pre)
            x_hat = hidden @ w_rec + b_rec
            m_logit = np.clip(hidden @ w_msk + b_msk, -15.0, 15.0)
            m_prob = 1.0 / (1.0 + np.exp(-m_logit))

            g_x = (2.0 / (nb * d_dim)) * (x_hat - xb)
            g_m = (1.0 / (nb * d_dim)) * (m_prob - mask)
            gw_rec = hidden.T @ g_x + 1e-4 * w_rec
            gb_rec = np.sum(g_x, axis=0)
            gw_msk = hidden.T @ g_m + 1e-4 * w_msk
            gb_msk = np.sum(g_m, axis=0)
            g_hid = (g_x @ w_rec.T + g_m @ w_msk.T) * (pre > 0.0)
            gw_enc = corrupted.T @ g_hid + 1e-4 * w_enc
            gb_enc = np.sum(g_hid, axis=0)
            step += 1
            for idx, (param, grad) in enumerate(
                zip(params, [gw_enc, gb_enc, gw_rec, gb_rec, gw_msk, gb_msk])
            ):
                mom_1[idx] = 0.9 * mom_1[idx] + 0.1 * grad
                mom_2[idx] = 0.999 * mom_2[idx] + 0.001 * (grad * grad)
                param -= (
                    4e-3
                    * (mom_1[idx] / (1.0 - 0.9**step))
                    / (np.sqrt(mom_2[idx] / (1.0 - 0.999**step)) + 1e-8)
                )

    w_enc, b_enc, w_rec, b_rec, w_msk, b_msk = map(xp.asarray, (w_enc, b_enc, w_rec, b_rec, w_msk, b_msk))

    def score_batch(z_in: np.ndarray) -> np.ndarray:
        hidden = xp.maximum(0.0, z_in @ w_enc + b_enc)
        x_hat = hidden @ w_rec + b_rec
        m_prob = 1.0 / (1.0 + xp.exp(-xp.clip(hidden @ w_msk + b_msk, -15.0, 15.0)))
        return xp.mean((x_hat - z_in) ** 2, axis=1) + 0.5 * xp.mean(m_prob, axis=1)

    return score_batch


def deep_svdd_fit_and_score(
    z_fit: np.ndarray,
    z_list: list[np.ndarray],
    seed: int = 42,
    epochs: int = 120,
) -> list[np.ndarray]:
    score = fit_deep_svdd(z_fit, seed, epochs=epochs)
    return [score(arr) for arr in z_list]


def fit_deep_svdd(z_fit: np.ndarray, seed: int = 42, xp=np, epochs: int=120):
    """Deep SVDD bias-free hypersphere encoder (Ruff et al., ICML 2018)."""
    rng = np.random.default_rng(seed)
    n_samples, d_dim = z_fit.shape
    w1 = rng.normal(0.0, np.sqrt(2.0 / d_dim), (d_dim, 16))
    w2 = rng.normal(0.0, np.sqrt(2.0 / 16), (16, 8))
    h_init = np.maximum(0.0, z_fit @ w1) @ w2
    center = np.mean(h_init, axis=0)
    center[np.abs(center) < 0.05] = 0.05
    mom_1 = [np.zeros_like(w1), np.zeros_like(w2)]
    mom_2 = [np.zeros_like(w1), np.zeros_like(w2)]
    step = 0

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, 128):
            xb = z_fit[perm[start : start + 128]]
            nb = len(xb)
            pre_1 = xb @ w1
            act_1 = np.maximum(0.0, pre_1)
            out = act_1 @ w2
            diff = out - center
            g_out = (2.0 / (nb * 8)) * diff
            gw2 = act_1.T @ g_out + 1e-3 * w2
            gh1 = (g_out @ w2.T) * (pre_1 > 0.0)
            gw1 = xb.T @ gh1 + 1e-3 * w1
            step += 1
            for idx, (param, grad) in enumerate(zip([w1, w2], [gw1, gw2])):
                mom_1[idx] = 0.9 * mom_1[idx] + 0.1 * grad
                mom_2[idx] = 0.999 * mom_2[idx] + 0.001 * (grad * grad)
                param -= (
                    2e-3
                    * (mom_1[idx] / (1.0 - 0.9**step))
                    / (np.sqrt(mom_2[idx] / (1.0 - 0.999**step)) + 1e-8)
                )

    w1, w2, center = map(xp.asarray, (w1, w2, center))

    def score_batch(z_in: np.ndarray) -> np.ndarray:
        out = xp.maximum(0.0, z_in @ w1) @ w2
        return xp.sum((out - center) ** 2, axis=1)

    return score_batch


def run_dsp_frontend_benchmark() -> pd.DataFrame:
    """Benchmark 5 causal RSSI DSP front-ends under multipath spikes and Evil-Twin step jumps."""
    rng = np.random.default_rng(2026)
    n_trials = 50
    n_len = 512

    rows = []
    methods = [
        ("Raw Unfiltered", "raw"),
        ("1st-Order IIR (EMA)", "iir"),
        ("1D Kalman Filter", "kalman"),
        ("2-Level Haar DWT", "haar"),
        ("3-pt Median + Gated Dual-IIR (Proposed)", "proposed"),
    ]

    for method_name, method_code in methods:
        atten_dbs: list[float] = []
        step_snrs: list[float] = []
        false_spikes: list[float] = []
        t0 = time.perf_counter()

        for _ in range(n_trials):
            clean = np.full(n_len, -56.0)
            clean[256:384] = -41.0  # +15 dB Evil-Twin AP proximity step
            multipath = rng.normal(0.0, 2.5, n_len)
            impulses = (rng.random(n_len) < 0.08) * rng.choice([-18.0, 18.0], n_len)
            x_in = clean + multipath + impulses
            raw_var = float(np.var(x_in[:240] - (-56.0)))

            if method_code == "raw":
                y_out = x_in.copy()
                det_sig = np.abs(y_out - float(np.mean(y_out[:120])))
            elif method_code == "iir":
                y_out = np.empty_like(x_in)
                y_out[0] = x_in[0]
                for i in range(1, n_len):
                    y_out[i] = 0.25 * x_in[i] + 0.75 * y_out[i - 1]
                det_sig = np.abs(y_out - float(np.mean(y_out[:120])))
            elif method_code == "kalman":
                y_out = np.empty_like(x_in)
                kx, kp = x_in[0], 4.0
                for i in range(n_len):
                    kp_pred = kp + 0.08
                    kg = kp_pred / (kp_pred + 3.2)
                    kx = kx + kg * (x_in[i] - kx)
                    kp = (1.0 - kg) * kp_pred
                    y_out[i] = kx
                det_sig = np.abs(y_out - float(np.mean(y_out[:120])))
            elif method_code == "haar":
                y_out = np.empty_like(x_in)
                for i in range(n_len):
                    seg = x_in[max(0, i - 3) : i + 1]
                    if len(seg) < 4:
                        y_out[i] = float(np.mean(seg))
                    else:
                        a1 = 0.5 * (seg[0] + seg[1])
                        a2 = 0.5 * (seg[2] + seg[3])
                        d2 = 0.5 * (seg[2] - seg[3])
                        d2_th = np.sign(d2) * max(0.0, abs(d2) - 4.5)
                        y_out[i] = 0.5 * (a1 + a2) + 0.5 * d2_th
                det_sig = np.abs(y_out - float(np.mean(y_out[:120])))
            else:
                y_out = np.empty_like(x_in)
                det_sig = np.empty_like(x_in)
                fast, slow = float(x_in[0]), float(x_in[0])
                for i in range(n_len):
                    x0 = x_in[i - 2] if i >= 2 else x_in[0]
                    x1 = x_in[i - 1] if i >= 1 else x_in[0]
                    x2 = x_in[i]
                    if x0 > x1:
                        x0, x1 = x1, x0
                    if x1 > x2:
                        x1, x2 = x2, x1
                    if x0 > x1:
                        x0, x1 = x1, x0
                    med3 = x1
                    fast = 0.20 * med3 + 0.80 * fast
                    if abs(med3 - slow) < 8.0:
                        slow = 0.02 * med3 + 0.98 * slow
                    y_out[i] = fast
                    det_sig[i] = abs(fast - slow)

            filt_var = max(float(np.var(y_out[16:240] - (-56.0))), 1e-6)
            atten_dbs.append(10.0 * np.log10(raw_var / filt_var))
            noise_std = max(float(np.std(det_sig[16:240])), 1e-4)
            step_peak = float(np.median(det_sig[264:380]))
            step_snrs.append(20.0 * np.log10(max(step_peak, 1e-4) / noise_std))
            thr = float(np.mean(det_sig[16:240])) + 3.5 * noise_std
            false_spikes.append(float(np.mean(det_sig[16:240] > thr)) * 100.0)

        elapsed_us = (time.perf_counter() - t0) * 1e6 / (n_trials * n_len)
        rows.append(
            {
                "dsp_method": method_name,
                "noise_var_attenuation_db": float(np.mean(atten_dbs)),
                "step_jump_snr_db": float(np.mean(step_snrs)),
                "multipath_false_spike_pct": float(np.mean(false_spikes)),
                "host_us_per_sample": float(elapsed_us),
            }
        )
    return pd.DataFrame(rows)
