"""EWIDS-16 dual-branch unsupervised anomaly detector and multi-precision quantization kernels.

Architecture:
  - Branch 1: Ledoit-Wolf shrinkage-whitened Student-t subspace energy.
  - Branch 2: Quantization-aware 16-16-8-16-16 denoising autoencoder with a logarithmic residual loss.
  - Post-filter: Causal O(1) asymmetric spike suppressor s[t] = 0.75*a[t] + 0.25*min(a[t], a[t-1]).

Supported evaluation precisions:
  - fp32             : IEEE-754 single-precision reference.
  - ptq_int16        : Post-training quantized Q6.9 x Q4.11 -> Q10.20 (no QAT).
  - int16            : Quantization-aware Q6.9 x Q4.11 -> Q10.20 (bit-exact to ESP32-S3 PIE SIMD).
  - int8             : Symmetric per-tensor INT8 (bit-exact to ESP32-S3 INT8 PIE SIMD).
  - int8_per_channel : Symmetric per-output-channel INT8 ablation (demonstrates upper-bound INT8 SQNR).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def sym_log1p(x: np.ndarray) -> np.ndarray:
    """Symmetric log1p compression preserving sign across heavy-tailed features."""
    return np.sign(x) * np.log1p(np.abs(x))


def causal_spike_filter(
    df_meta: pd.DataFrame,
    scores: np.ndarray,
    alpha: float = 0.75,
) -> np.ndarray:
    """Strictly causal O(1) asymmetric spike suppression within each chronological trace."""
    df_meta = df_meta.reset_index(drop=True)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(df_meta),) or df_meta["Scenario"].isna().any():
        raise ValueError("Expected one score and scenario per row")
    filtered = np.empty_like(scores)
    for idxs in df_meta.groupby("Scenario", sort=False).groups.values():
        sub = df_meta.loc[idxs].sort_values("seq_idx")
        order = sub.index.to_numpy()
        seq = sub["seq_idx"].to_numpy()
        raw = scores[order]
        out = np.empty_like(raw)
        prev_raw = 0.0
        prev_seq = -999_999
        for i in range(len(raw)):
            cur = float(raw[i])
            if int(seq[i]) != prev_seq + 1:
                out[i] = cur
            else:
                min_pair = min(prev_raw, cur)
                out[i] = alpha * cur + (1.0 - alpha) * min_pair
            prev_raw = cur
            prev_seq = int(seq[i])
        filtered[order] = out
    return filtered


def causal_median3_filter(df_meta: pd.DataFrame, scores: np.ndarray) -> np.ndarray:
    """Causal 3-window median [t-2, t-1, t] for temporal filter ablation."""
    df_meta = df_meta.reset_index(drop=True)
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(df_meta),) or df_meta["Scenario"].isna().any():
        raise ValueError("Expected one score and scenario per row")
    filtered = np.empty_like(scores)
    for idxs in df_meta.groupby("Scenario", sort=False).groups.values():
        sub = df_meta.loc[idxs].sort_values("seq_idx")
        order = sub.index.to_numpy()
        seq = sub["seq_idx"].to_numpy()
        raw = scores[order]
        out = np.empty_like(raw)
        history: list[float] = []
        prev_seq = -999_999
        for i in range(len(raw)):
            if int(seq[i]) != prev_seq + 1:
                history = [float(raw[i])]
            else:
                history.append(float(raw[i]))
                if len(history) > 3:
                    history.pop(0)
            prev_seq = int(seq[i])
            out[i] = float(np.median(history))
        filtered[order] = out
    return filtered


class RobustNormalScaler:
    """Robust log-domain location and scale estimator fitted strictly on Fit_Normal."""

    def __init__(self, scale_floor: float = 0.05) -> None:
        self.scale_floor = scale_floor
        self.med_: np.ndarray = np.array([])
        self.scale_: np.ndarray = np.array([])

    def fit(self, x_raw: np.ndarray) -> RobustNormalScaler:
        x_log = sym_log1p(x_raw.astype(np.float64))
        self.med_ = np.median(x_log, axis=0)
        mad = 1.4826 * np.median(np.abs(x_log - self.med_), axis=0)
        iqr = 0.7413 * (np.percentile(x_log, 75, axis=0) - np.percentile(x_log, 25, axis=0))
        std = np.std(x_log, axis=0)
        p995 = np.percentile(np.abs(x_log - self.med_), 99.5, axis=0)
        self.scale_ = np.maximum.reduce(
            [mad, iqr, std, 0.35 * p995, np.full(x_log.shape[1], self.scale_floor)]
        )
        return self

    def transform(self, x_raw: np.ndarray) -> np.ndarray:
        x_log = sym_log1p(x_raw.astype(np.float64))
        return np.clip((x_log - self.med_) / self.scale_, -32.0, 32.0)


def train_denoising_autoencoder(
    z_fit: np.ndarray,
    d_hidden: int = 16,
    d_bottleneck: int = 8,
    epochs: int = 180,
    lr: float = 4e-3,
    seed: int = 42,
    qat_int16: bool = True,
) -> dict[str, np.ndarray]:
    """Train a 4-layer heavy-tailed denoising autoencoder on normal windows with optional QAT."""
    rng = np.random.default_rng(seed)
    n_samples, d_in = z_fit.shape
    w1 = rng.normal(0.0, np.sqrt(2.0 / d_in), (d_in, d_hidden))
    b1 = np.zeros(d_hidden)
    w2 = rng.normal(0.0, np.sqrt(2.0 / d_hidden), (d_hidden, d_bottleneck))
    b2 = np.zeros(d_bottleneck)
    w3 = rng.normal(0.0, np.sqrt(2.0 / d_bottleneck), (d_bottleneck, d_hidden))
    b3 = np.zeros(d_hidden)
    w4 = rng.normal(0.0, np.sqrt(1.0 / d_hidden), (d_hidden, d_in))
    b4 = np.zeros(d_in)

    params = [w1, b1, w2, b2, w3, b3, w4, b4]
    mom_1 = [np.zeros_like(p) for p in params]
    mom_2 = [np.zeros_like(p) for p in params]
    step = 0
    batch_size = 128

    def fake_quantize_q11(weights: np.ndarray, q_scale: float = 2048.0) -> np.ndarray:
        return np.clip(np.round(weights * q_scale), -32767, 32767) / q_scale

    for epoch in range(epochs):
        perm = rng.permutation(n_samples)
        apply_qat = qat_int16 and (epoch >= epochs // 2)
        for start in range(0, n_samples, batch_size):
            xb = z_fit[perm[start : start + batch_size]]
            nb = len(xb)
            keep_mask = (rng.random(xb.shape) > 0.10).astype(np.float64)
            corrupted = xb * keep_mask + 0.12 * rng.normal(0.0, 1.0, xb.shape)

            qw1 = fake_quantize_q11(w1) if apply_qat else w1
            qw2 = fake_quantize_q11(w2) if apply_qat else w2
            qw3 = fake_quantize_q11(w3) if apply_qat else w3
            qw4 = fake_quantize_q11(w4) if apply_qat else w4

            pre_1 = corrupted @ qw1 + b1
            act_1 = np.maximum(0.0, pre_1)
            pre_2 = act_1 @ qw2 + b2
            act_2 = np.maximum(0.0, pre_2)
            pre_3 = act_2 @ qw3 + b3
            act_3 = np.maximum(0.0, pre_3)
            recon = act_3 @ qw4 + b4

            residual = recon - xb
            grad_out = (1.0 / (nb * d_in)) * (residual / (1.0 + 0.25 * residual * residual))

            gw4 = act_3.T @ grad_out + 1e-4 * w4
            gb4 = np.sum(grad_out, axis=0)
            g_act3 = (grad_out @ qw4.T) * (pre_3 > 0.0)
            gw3 = act_2.T @ g_act3 + 1e-4 * w3
            gb3 = np.sum(g_act3, axis=0)
            g_act2 = (g_act3 @ qw3.T) * (pre_2 > 0.0)
            gw2 = act_1.T @ g_act2 + 1e-4 * w2
            gb2 = np.sum(g_act2, axis=0)
            g_act1 = (g_act2 @ qw2.T) * (pre_1 > 0.0)
            gw1 = corrupted.T @ g_act1 + 1e-4 * w1
            gb1 = np.sum(g_act1, axis=0)

            step += 1
            grads = [gw1, gb1, gw2, gb2, gw3, gb3, gw4, gb4]
            for idx, (param, grad) in enumerate(zip(params, grads)):
                mom_1[idx] = 0.9 * mom_1[idx] + 0.1 * grad
                mom_2[idx] = 0.999 * mom_2[idx] + 0.001 * (grad * grad)
                m_hat = mom_1[idx] / (1.0 - 0.9**step)
                v_hat = mom_2[idx] / (1.0 - 0.999**step)
                param -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    return {"W1": w1, "b1": b1, "W2": w2, "b2": b2, "W3": w3, "b3": b3, "W4": w4, "b4": b4}


def _quantize_symmetric_s8_tensor(mat_out_in: np.ndarray) -> tuple[np.ndarray, float]:
    max_abs = max(float(np.max(np.abs(mat_out_in))), 1e-5)
    scale = 127.0 / max_abs
    return np.clip(np.round(mat_out_in * scale), -127, 127).astype(np.int8), scale


def _quantize_symmetric_s8_per_channel(mat_out_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row_max = np.maximum(np.max(np.abs(mat_out_in), axis=1), 1e-5)
    scales = 127.0 / row_max
    q = np.clip(np.round(mat_out_in * scales[:, None]), -127, 127).astype(np.int8)
    return q, scales.astype(np.float32)


class EWIDSDetector:
    """Dual-branch unsupervised Wi-Fi anomaly detector with exact fixed-point parity."""

    def __init__(
        self,
        nu: float = 3.0,
        eig_floor: float = 0.02,
        seed: int = 42,
        qat_int16: bool = True,
    ) -> None:
        self.nu = nu
        self.eig_floor = eig_floor
        self.seed = seed
        self.qat_int16 = qat_int16
        self.scaler = RobustNormalScaler()

    def fit(self, x_fit_raw: np.ndarray, df_val: pd.DataFrame, cols: list[str]) -> EWIDSDetector:
        z_fit = self.scaler.fit(x_fit_raw).transform(x_fit_raw)
        z_val = self.scaler.transform(df_val[cols].to_numpy())

        lw = LedoitWolf().fit(z_fit)
        eigvals, eigvecs = np.linalg.eigh(lw.covariance_)
        eigvals = np.maximum(eigvals, self.eig_floor)
        self.whiten_mat_ = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
        self.mu_z_ = lw.location_.copy()

        self.dae_ = train_denoising_autoencoder(
            z_fit,
            d_hidden=16,
            d_bottleneck=8,
            epochs=180,
            lr=4e-3,
            seed=self.seed,
            qat_int16=self.qat_int16,
        )

        # INT16 fixed-point tables: activations Q6.9 (x512), weights Q4.11 (x2048) -> Q10.20 acc
        self.whiten_s16_ = np.clip(np.round(self.whiten_mat_ * 2048.0), -32767, 32767).astype(
            np.int16
        )
        self.w1_s16_ = np.clip(np.round(self.dae_["W1"].T * 2048.0), -32767, 32767).astype(
            np.int16
        )
        self.w2_s16_ = np.clip(np.round(self.dae_["W2"].T * 2048.0), -32767, 32767).astype(
            np.int16
        )
        self.w3_s16_ = np.clip(np.round(self.dae_["W3"].T * 2048.0), -32767, 32767).astype(
            np.int16
        )
        self.w4_s16_ = np.clip(np.round(self.dae_["W4"].T * 2048.0), -32767, 32767).astype(
            np.int16
        )

        self.b1_q20_ = np.round(self.dae_["b1"] * (512.0 * 2048.0)).astype(np.int64)
        self.b2_q20_ = np.round(self.dae_["b2"] * (512.0 * 2048.0)).astype(np.int64)
        self.b3_q20_ = np.round(self.dae_["b3"] * (512.0 * 2048.0)).astype(np.int64)
        self.b4_q20_ = np.round(self.dae_["b4"] * (512.0 * 2048.0)).astype(np.int64)

        # Symmetric per-tensor INT8 (matches ESP32-S3 INT8 PIE SIMD)
        self.whiten_s8_, self.whiten_s8_scale_ = _quantize_symmetric_s8_tensor(self.whiten_mat_)
        self.w1_s8_, self.w1_s8_scale_ = _quantize_symmetric_s8_tensor(self.dae_["W1"].T)
        self.w2_s8_, self.w2_s8_scale_ = _quantize_symmetric_s8_tensor(self.dae_["W2"].T)
        w3_padded = np.zeros((16, max(16, len(cols))), dtype=np.float64)
        w3_padded[:, :8] = self.dae_["W3"].T
        self.w3_s8_, self.w3_s8_scale_ = _quantize_symmetric_s8_tensor(w3_padded[:, :16])
        self.w4_s8_, self.w4_s8_scale_ = _quantize_symmetric_s8_tensor(self.dae_["W4"].T)

        # Symmetric per-channel INT8 ablation (row-wise scale factors)
        self.whiten_s8_pc_, self.whiten_s8_pc_scales_ = _quantize_symmetric_s8_per_channel(
            self.whiten_mat_
        )
        self.w1_s8_pc_, self.w1_s8_pc_scales_ = _quantize_symmetric_s8_per_channel(
            self.dae_["W1"].T
        )
        self.w2_s8_pc_, self.w2_s8_pc_scales_ = _quantize_symmetric_s8_per_channel(
            self.dae_["W2"].T
        )
        self.w3_s8_pc_, self.w3_s8_pc_scales_ = _quantize_symmetric_s8_per_channel(
            w3_padded[:, :16]
        )
        self.w4_s8_pc_, self.w4_s8_pc_scales_ = _quantize_symmetric_s8_per_channel(
            self.dae_["W4"].T
        )

        energy_fit, recon_fit = self._branches_fp32(z_fit)
        self.energy_med_ = float(np.median(energy_fit))
        self.energy_scale_ = float(
            max(1.4826 * np.median(np.abs(energy_fit - self.energy_med_)), np.std(energy_fit), 1e-3)
        )
        self.recon_med_ = float(np.median(recon_fit))
        self.recon_scale_ = float(
            max(1.4826 * np.median(np.abs(recon_fit - self.recon_med_)), np.std(recon_fit), 1e-3)
        )

        modes = ("fp32", "int16", "int8", "int8_per_channel") if len(cols) == 16 else ("fp32",)
        for mode in modes:
            val_raw = self.raw_window_score(z_val, mode=mode)
            val_smooth = causal_spike_filter(df_val, val_raw)
            setattr(
                self,
                f"tau_{mode}_",
                float(np.quantile(val_smooth, 0.995) + 0.75 * np.std(val_smooth)),
            )
            setattr(
                self,
                f"cal_gate_{mode}_",
                float(np.quantile(val_raw, 0.998) + 1.0 * np.std(val_raw)),
            )
        return self

    def _branches_fp32(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        whitened = (z - self.mu_z_) @ self.whiten_mat_.T
        energy = np.sum(np.log1p((whitened * whitened) / self.nu), axis=1)
        h1 = np.maximum(0.0, z @ self.dae_["W1"] + self.dae_["b1"])
        h2 = np.maximum(0.0, h1 @ self.dae_["W2"] + self.dae_["b2"])
        h3 = np.maximum(0.0, h2 @ self.dae_["W3"] + self.dae_["b3"])
        z_hat = h3 @ self.dae_["W4"] + self.dae_["b4"]
        recon = np.sum(np.log1p(((z - z_hat) ** 2) / self.nu), axis=1)
        return energy, recon

    def _branches_int16(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bit-exact integer model of the ESP32-S3 Q6.9 x Q4.11 -> Q10.20 PIE SIMD kernel."""
        z_q9 = np.clip(np.round(z * 512.0), -32767, 32767).astype(np.int64)
        zc_q9 = np.clip(np.round((z - self.mu_z_) * 512.0), -32767, 32767).astype(np.int64)

        yw_q20 = zc_q9 @ self.whiten_s16_.astype(np.int64).T
        yw_f = yw_q20.astype(np.float32) * np.float32(1.0 / (512.0 * 2048.0))
        energy = np.sum(np.log1p((yw_f * yw_f) / np.float32(self.nu)), axis=1)

        def dense_s16(
            x_q9: np.ndarray, w_s16: np.ndarray, b_q20: np.ndarray, relu: bool
        ) -> np.ndarray:
            acc_q20 = x_q9 @ w_s16.astype(np.int64).T + b_q20
            out_q9 = (acc_q20 + 1024) >> 11
            if relu:
                out_q9 = np.maximum(0, out_q9)
            return np.clip(out_q9, -32767, 32767)

        h1_q9 = dense_s16(z_q9, self.w1_s16_, self.b1_q20_, relu=True)
        h2_q9 = dense_s16(h1_q9, self.w2_s16_, self.b2_q20_, relu=True)
        h3_q9 = dense_s16(h2_q9, self.w3_s16_, self.b3_q20_, relu=True)
        zhat_q9 = dense_s16(h3_q9, self.w4_s16_, self.b4_q20_, relu=False)

        diff_f = (z_q9 - zhat_q9).astype(np.float32) * np.float32(1.0 / 512.0)
        recon = np.sum(np.log1p((diff_f * diff_f) / np.float32(self.nu)), axis=1)
        return energy.astype(np.float64), recon.astype(np.float64)

    def _branches_int8(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bit-exact integer model of the ESP32-S3 per-tensor INT8 PIE SIMD kernel."""
        in_scale = 4.0
        z_q = np.clip(np.round(z * in_scale), -127, 127).astype(np.int64)
        zc_q = np.clip(np.round((z - self.mu_z_) * in_scale), -127, 127).astype(np.int64)

        yw_acc = zc_q @ self.whiten_s8_.astype(np.int64).T
        yw_f = yw_acc.astype(np.float32) / np.float32(in_scale * self.whiten_s8_scale_)
        energy = np.sum(np.log1p((yw_f * yw_f) / np.float32(self.nu)), axis=1)

        def dense_s8(
            x_s8: np.ndarray,
            x_sc: float,
            w_s8: np.ndarray,
            w_sc: float,
            bias: np.ndarray,
            relu: bool,
            out_sc: float,
        ) -> np.ndarray:
            acc = x_s8 @ w_s8.astype(np.int64).T
            val = acc.astype(np.float32) / np.float32(x_sc * w_sc) + bias.astype(np.float32)
            if relu:
                val = np.maximum(0.0, val)
            if out_sc > 0.0:
                return np.clip(np.round(val * out_sc), -127, 127).astype(np.int64)
            return val

        h1_q = dense_s8(z_q, in_scale, self.w1_s8_, self.w1_s8_scale_, self.dae_["b1"], True, 8.0)
        h2_q = dense_s8(h1_q, 8.0, self.w2_s8_, self.w2_s8_scale_, self.dae_["b2"], True, 8.0)
        h2_pad = np.zeros_like(z, shape=(len(z), 16), dtype=np.int64)
        h2_pad[:, :8] = h2_q
        h3_q = dense_s8(h2_pad, 8.0, self.w3_s8_, self.w3_s8_scale_, self.dae_["b3"], True, 8.0)
        zhat_f = dense_s8(h3_q, 8.0, self.w4_s8_, self.w4_s8_scale_, self.dae_["b4"], False, 0.0)
        diff_f = (z_q.astype(np.float32) / np.float32(in_scale)) - zhat_f
        recon = np.sum(np.log1p((diff_f * diff_f) / np.float32(self.nu)), axis=1)
        return energy.astype(np.float64), recon.astype(np.float64)

    def _branches_int8_per_channel(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per-output-channel INT8 ablation (row-wise scales, fixed activation grids)."""
        in_scale = 4.0
        z_q = np.clip(np.round(z * in_scale), -127, 127).astype(np.int64)
        zc_q = np.clip(np.round((z - self.mu_z_) * in_scale), -127, 127).astype(np.int64)

        yw_acc = zc_q @ self.whiten_s8_pc_.astype(np.int64).T
        yw_f = yw_acc.astype(np.float32) / (np.float32(in_scale) * self.whiten_s8_pc_scales_[None, :])
        energy = np.sum(np.log1p((yw_f * yw_f) / np.float32(self.nu)), axis=1)

        def dense_s8_pc(
            x_s8: np.ndarray,
            x_sc: float,
            w_s8: np.ndarray,
            w_scales: np.ndarray,
            bias: np.ndarray,
            relu: bool,
            out_sc: float,
        ) -> np.ndarray:
            acc = x_s8 @ w_s8.astype(np.int64).T
            val = acc.astype(np.float32) / (np.float32(x_sc) * w_scales[None, :]) + bias.astype(
                np.float32
            )
            if relu:
                val = np.maximum(0.0, val)
            if out_sc > 0.0:
                return np.clip(np.round(val * out_sc), -127, 127).astype(np.int64)
            return val

        h1_q = dense_s8_pc(
            z_q, in_scale, self.w1_s8_pc_, self.w1_s8_pc_scales_, self.dae_["b1"], True, 8.0
        )
        h2_q = dense_s8_pc(
            h1_q, 8.0, self.w2_s8_pc_, self.w2_s8_pc_scales_, self.dae_["b2"], True, 8.0
        )
        h2_pad = np.zeros_like(z, shape=(len(z), 16), dtype=np.int64)
        h2_pad[:, :8] = h2_q
        h3_q = dense_s8_pc(
            h2_pad, 8.0, self.w3_s8_pc_, self.w3_s8_pc_scales_, self.dae_["b3"], True, 8.0
        )
        zhat_f = dense_s8_pc(
            h3_q, 8.0, self.w4_s8_pc_, self.w4_s8_pc_scales_, self.dae_["b4"], False, 0.0
        )
        diff_f = (z_q.astype(np.float32) / np.float32(in_scale)) - zhat_f
        recon = np.sum(np.log1p((diff_f * diff_f) / np.float32(self.nu)), axis=1)
        return energy.astype(np.float64), recon.astype(np.float64)

    def raw_window_score(self, z: np.ndarray, mode: str = "fp32") -> np.ndarray:
        if mode == "fp32":
            energy, recon = self._branches_fp32(z)
        elif mode == "int16":
            energy, recon = self._branches_int16(z)
        elif mode == "int8":
            energy, recon = self._branches_int8(z)
        elif mode == "int8_per_channel":
            energy, recon = self._branches_int8_per_channel(z)
        else:
            raise ValueError(f"Unsupported inference mode: {mode}")
        return (
            0.5 * (energy - self.energy_med_) / self.energy_scale_
            + 0.5 * (recon - self.recon_med_) / self.recon_scale_
        )

    def score_dataframe(
        self,
        df: pd.DataFrame,
        cols: list[str],
        mode: str = "fp32",
        causal: bool = True,
    ) -> np.ndarray:
        z = self.scaler.transform(df[cols].to_numpy())
        raw = self.raw_window_score(z, mode=mode)
        return causal_spike_filter(df, raw) if causal else raw
