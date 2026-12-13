"""IEEE 802.11 passive packet-window DSP and protocol feature extractor.

Extracts non-overlapping 250 ms windows across the five IEEE 802.11 Layer-2
attack scenarios (Deauth, Disas, (Re)Assoc, Rogue_AP, Evil_Twin). Supports both
raw TShark CSV windowing and read-only loading of pre-windowed Parquet splits.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_SEC: float = 0.250

AWID3_SCENARIOS: tuple[str, ...] = (
    "Deauth",
    "Disas",
    "(Re)Assoc",
    "Rogue_AP",
    "Evil_Twin",
)

FEATURE_POOL_32: tuple[str, ...] = (
    "deauth_disas_rate",
    "seq_gap_ratio",
    "rssi_dual_iir_res",
    "beacon_tsf_jitter",
    "beacon_fft_comb_ratio",
    "mgmt_subtype_entropy",
    "fcs_error_ratio",
    "phy_channel_load",
    "nav_airtime_ratio",
    "retry_pwrmgt_score",
    "data_iat_cv",
    "ctrl_to_data_ratio",
    "eapol_frame_rate",
    "rf_airtime_util",
    "ie_rsn_mismatch",
    "unprot_bcast_score",
    "eapol_handshake_asym",
    "kalman_rssi_nis",
    "tsf_clock_skew",
    "psd_spectral_entropy",
    "haar_dwt_burst_ratio",
    "subtype_js_divergence",
    "cck_lowrate_ratio",
    "mpdu_len_deviation",
    "mac_ssid_cardinality",
    "psd_spectral_flatness",
    "iat_fano_factor",
    "ds_direction_asym",
    "frag_moredata_ratio",
    "ewma_rate_burst",
    "mgmt_rssi_spread",
    "unprot_deauth_score",
)

# 16 orthogonal features across 4 physical/protocol planes (2 x 128-bit S16 SIMD registers)
EWIDS_16_FEATURES: list[str] = [
    # Plane 1: Management & Broadcast Frame Dynamics
    "deauth_disas_rate",
    "mgmt_subtype_entropy",
    "subtype_js_divergence",
    "unprot_bcast_score",
    # Plane 2: Per-BSSID Sequence, RSN/IE & TSF Clock Integrity
    "seq_gap_ratio",
    "ie_rsn_mismatch",
    "tsf_clock_skew",
    "mac_ssid_cardinality",
    # Plane 3: Time-Frequency DSP (Median-IIR, 64-pt Hann-FFT, Haar DWT, PSD)
    "rssi_dual_iir_res",
    "beacon_fft_comb_ratio",
    "haar_dwt_burst_ratio",
    "psd_spectral_flatness",
    # Plane 4: PHY Airtime, CSMA/CA NAV & 802.11i EAPOL Handshake Symmetry
    "nav_airtime_ratio",
    "rf_airtime_util",
    "retry_pwrmgt_score",
    "eapol_handshake_asym",
]

METADATA_HEAD_COLS: tuple[str, ...] = (
    "win_id",
    "rel_time_s",
    "n_pkts",
    "is_attack",
    "attack_pkt_frac",
    "Label",
)

RAW_CSV_COLUMNS: list[str] = [
    "frame.len",
    "frame.time_delta",
    "frame.time_epoch",
    "radiotap.channel.flags.cck",
    "radiotap.datarate",
    "radiotap.dbm_antsignal",
    "radiotap.length",
    "wlan.duration",
    "wlan.bssid",
    "wlan.country_info.code",
    "wlan.fc.ds",
    "wlan.fc.frag",
    "wlan.fc.moredata",
    "wlan.fc.protected",
    "wlan.fc.pwrmgt",
    "wlan.fc.type",
    "wlan.fc.retry",
    "wlan.fc.subtype",
    "wlan.fcs.bad_checksum",
    "wlan.fixed.beacon",
    "wlan.fixed.reason_code",
    "wlan.fixed.timestamp",
    "wlan.ra",
    "wlan_radio.duration",
    "wlan.seq",
    "wlan.ssid",
    "wlan.ta",
    "wlan.tag.length",
    "wlan_radio.data_rate",
    "wlan_radio.signal_dbm",
    "wlan.rsn.capabilities.mfpc",
    "wlan_rsna_eapol.keydes.msgnr",
    "eapol.type",
    "Label",
]

_NUMERIC_TOKEN_RE = re.compile(r"[-+]?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?)")
_INDEXED_FEAT_RE = re.compile(r"^[A-Za-z](\d{2})_(.+)$")
_LEGACY_FEATURE_NAMES = (
    "deauth_disas_rate", "seq_gap_anomaly", "rssi_median_iir_res", "beacon_jit_tsf_anom",
    "beacon_ser_fft", "mgmt_subtype_entropy", "fcs_bad_ratio", "noise_or_phy_load",
    "nav_occupancy_ratio", "retry_pwrmgt_score", "data_rate_iat_cv", "ctrl_to_data_ratio",
    "eapol_storm_rate", "rf_airtime_util", "ie_len_mfpc_anom", "unprot_bcast_score",
    "eapol_m1_asymmetry", "kalman_rssi_nis", "tsf_clock_skew", "psd_spectral_entropy",
    "haar_wavelet_burst", "js_subtype_div", "cck_lowrate_ratio", "mpdu_len_cv_dev",
    "mac_ssid_cardinality", "psd_spectral_flatness", "iat_fano_factor", "ds_dir_asymmetry",
    "morefrag_moredata_rat", "ewma_pkt_burstiness", "bssid_rssi_spread", "unprot_mgmt_under_pmf",
)


def load_window_parquet(path: Path) -> pd.DataFrame:
    """Load a pre-windowed Parquet split read-only and standardize column names."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset split not found: {path}. Pass --data-dir or set EWIDS_DATA_DIR."
        )
    df = pd.read_parquet(path).reset_index(drop=True)
    renamed = {}
    for column in df.columns:
        match = _INDEXED_FEAT_RE.fullmatch(column)
        if match is None:
            continue
        index = int(match[1])
        if index >= len(FEATURE_POOL_32) or match[2] not in (FEATURE_POOL_32[index], _LEGACY_FEATURE_NAMES[index]):
            raise ValueError(f"Unexpected indexed feature {column!r} in {path.name}")
        renamed[column] = FEATURE_POOL_32[index]
    if renamed:
        if len(renamed) != len(FEATURE_POOL_32) or len(set(renamed.values())) != len(FEATURE_POOL_32):
            raise ValueError(
                f"Expected {len(FEATURE_POOL_32)} feature columns in {path.name}, "
                f"found {len(set(renamed.values()))} unique indexed features"
            )
        df = df.rename(columns=renamed)
    if not df.columns.is_unique:
        raise ValueError(f"Duplicate columns after feature mapping in {path.name}")

    missing = [c for c in (*METADATA_HEAD_COLS, *FEATURE_POOL_32) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {path.name}: {missing[:5]}")

    if df.empty or not df["is_attack"].isin([0, 1]).all():
        raise ValueError(f"Missing windows or invalid binary labels in {path.name}")
    if not np.isfinite(df[list(FEATURE_POOL_32)].to_numpy(dtype=float)).all():
        raise ValueError(f"Nonfinite feature in {path.name}")
    if "Scenario" in df.columns:
        if df["Scenario"].isna().any() or "seq_idx" not in df or df.seq_idx.isna().any():
            raise ValueError(f"Missing trace or sequence ID in {path.name}")
        if df.duplicated(["Scenario", "seq_idx"]).any():
            raise ValueError(f"Duplicate trace and sequence ID in {path.name}")
        unknown = set(df["Scenario"].unique()) - set(AWID3_SCENARIOS)
        if unknown:
            raise ValueError(f"Out-of-scope scenarios in {path.name}: {sorted(unknown)}")
    return df


def _parse_numeric_series(series: pd.Series, default: float = np.nan) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        arr = series.to_numpy(dtype=np.float64, copy=False)
        return arr if np.isnan(default) else np.where(np.isnan(arr), default, arr)

    parsed = pd.to_numeric(series, errors="coerce")
    unresolved = parsed.isna() & series.notna()
    if unresolved.any():
        repaired: list[float] = []
        for raw_val in series[unresolved].astype(str):
            text = raw_val.strip()
            if not text or text in ("?", "nan", "None", "-"):
                repaired.append(default)
                continue
            match = _NUMERIC_TOKEN_RE.search(text)
            if not match:
                repaired.append(default)
                continue
            token = match.group(0)
            try:
                val = float(int(token, 16)) if token.lower().startswith("0x") else float(token)
                repaired.append(val)
            except ValueError:
                repaired.append(default)
        parsed.loc[unresolved] = repaired

    arr = parsed.to_numpy(dtype=np.float64)
    return arr if np.isnan(default) else np.where(np.isnan(arr), default, arr)


def _sum_ie_tag_lengths(series: pd.Series) -> np.ndarray:
    totals = np.zeros(len(series), dtype=np.float64)
    valid_mask = series.notna()
    if not valid_mask.any():
        return totals
    indices = np.flatnonzero(valid_mask.to_numpy())
    for idx, raw_val in zip(indices, series.iloc[indices].astype(str)):
        text = raw_val.strip()
        if not text or text in ("?", "nan"):
            continue
        totals[idx] = sum(float(part) for part in text.split("-") if part.isdigit())
    return totals


def _normalized_shannon_entropy(counts: np.ndarray, num_bins: int = 16) -> float:
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0
    probs = counts[counts > 0] / total
    entropy = float(-np.sum(probs * np.log2(probs)))
    return entropy / float(np.log2(max(2, num_bins)))


def _jensen_shannon_divergence(hist_p: np.ndarray, hist_q: np.ndarray) -> float:
    p = np.asarray(hist_p, dtype=np.float64)
    q = np.asarray(hist_q, dtype=np.float64)
    sum_p, sum_q = float(p.sum()), float(q.sum())
    if sum_p <= 0.0 or sum_q <= 0.0:
        return 0.0
    p = p / sum_p
    q = q / sum_q
    mid = 0.5 * (p + q)
    mask_p = p > 1e-12
    mask_q = q > 1e-12
    kl_p = float(np.sum(p[mask_p] * np.log2(p[mask_p] / mid[mask_p])))
    kl_q = float(np.sum(q[mask_q] * np.log2(q[mask_q] / mid[mask_q])))
    return float(np.clip(0.5 * (kl_p + kl_q), 0.0, 1.0))


def _haar_dwt_detail_ratio(signal_64: np.ndarray) -> float:
    centered = signal_64.astype(np.float64) - float(np.mean(signal_64))
    total_energy = float(np.dot(centered, centered))
    if total_energy <= 1e-12:
        return 0.0
    inv_sqrt2 = 0.7071067811865475
    approx_1 = (centered[0::2] + centered[1::2]) * inv_sqrt2
    detail_1 = (centered[0::2] - centered[1::2]) * inv_sqrt2
    detail_2 = (approx_1[0::2] - approx_1[1::2]) * inv_sqrt2
    detail_energy = float(np.dot(detail_1, detail_1) + np.dot(detail_2, detail_2))
    return float(np.clip(detail_energy / (total_energy + 1e-9), 0.0, 1.0))


class PacketWindowExtractor:
    """Stateful 250 ms window DSP and IEEE 802.11 header feature extractor."""

    def __init__(self) -> None:
        self.hann_64 = np.hanning(64)
        self.beacon_ring_64 = np.zeros(64, dtype=np.float64)
        self.packet_ring_64 = np.zeros(64, dtype=np.float64)

        self.rssi_hist_3: list[float] = [-50.0, -50.0, -50.0]
        self.iir_fast: float = -50.0
        self.iir_slow: float = -50.0
        self.kalman_x: float = -50.0
        self.kalman_p: float = 4.0
        self.kalman_q: float = 0.08
        self.kalman_r: float = 3.2
        self.rssi_ready: bool = False

        self.last_seq_by_bssid: dict[str, int] = {}
        self.last_tsf_by_bssid: dict[str, tuple[float, float]] = {}
        self.last_pwr_by_ta: dict[str, int] = {}
        self.ewma_pps_slow: float = 40.0

        self.calibrated: bool = False
        self.normal_windows_seen: int = 0
        self.time_origin_s: float | None = None
        self.prev_win_id: int | None = None
        self.calib_ie_lengths: list[float] = []
        self.calib_mpdu_lengths: list[float] = []
        self.calib_subtype_hist = np.full(48, 0.1, dtype=np.float64)
        self.base_ie_len: float = 95.0
        self.base_mpdu_len: float = 450.0
        self.base_pmf_capable: float = 1.0
        self.known_bssids: set[str] = set()

    def process_dataframe(
        self,
        df: pd.DataFrame,
        calibrate_initial_clean_windows: int = 0,
    ) -> pd.DataFrame:
        """Convert a capture into windows. Only opt into prefix calibration for
        an independently trusted training prefix. Labels never gate DSP state.
        """
        if calibrate_initial_clean_windows < 0:
            raise ValueError("Calibration length cannot be negative")
        if df.empty:
            return pd.DataFrame()

        t_epoch = _parse_numeric_series(df["frame.time_epoch"], np.nan)
        valid_time = np.isfinite(t_epoch)
        if not valid_time.all():
            df = df.loc[valid_time].reset_index(drop=True)
            t_epoch = t_epoch[valid_time]
        if len(t_epoch) == 0:
            return pd.DataFrame()

        frame_len = _parse_numeric_series(df["frame.len"], 64.0)
        rtap_len = _parse_numeric_series(df["radiotap.length"], 0.0)
        mpdu_len = np.clip(frame_len - rtap_len, 10.0, 4096.0)

        rssi = _parse_numeric_series(df["radiotap.dbm_antsignal"], np.nan)
        if "wlan_radio.signal_dbm" in df.columns:
            rssi_alt = _parse_numeric_series(df["wlan_radio.signal_dbm"], np.nan)
            rssi = np.where(np.isnan(rssi), rssi_alt, rssi)
        rssi = np.where(np.isnan(rssi), -60.0, np.clip(rssi, -105.0, -5.0))

        fc_type = _parse_numeric_series(df["wlan.fc.type"], -1.0).astype(np.int32)
        fc_sub = _parse_numeric_series(df["wlan.fc.subtype"], 0.0).astype(np.int32)
        fc_retry = (_parse_numeric_series(df["wlan.fc.retry"], 0.0) > 0).astype(np.int32)
        fc_pwrmgt = (_parse_numeric_series(df["wlan.fc.pwrmgt"], 0.0) > 0).astype(np.int32)
        fc_prot = (_parse_numeric_series(df["wlan.fc.protected"], 0.0) > 0).astype(np.int32)
        fc_frag = (_parse_numeric_series(df["wlan.fc.frag"], 0.0) > 0).astype(np.int32)
        fc_mdata = (_parse_numeric_series(df["wlan.fc.moredata"], 0.0) > 0).astype(np.int32)
        fc_ds = _parse_numeric_series(df["wlan.fc.ds"], -1.0).astype(np.int32)
        bad_fcs = (_parse_numeric_series(df["wlan.fcs.bad_checksum"], 0.0) > 0).astype(np.int32)

        nav_dur = np.clip(_parse_numeric_series(df["wlan.duration"], 0.0), 0.0, 32767.0)
        seq_num = _parse_numeric_series(df["wlan.seq"], -1.0).astype(np.int32)

        rate_mbps = _parse_numeric_series(df["wlan_radio.data_rate"], np.nan)
        if "radiotap.datarate" in df.columns:
            rate_alt = _parse_numeric_series(df["radiotap.datarate"], np.nan)
            rate_mbps = np.where(np.isnan(rate_mbps), rate_alt, rate_mbps)
        rate_mbps = np.where(np.isnan(rate_mbps) | (rate_mbps <= 0), 6.0, rate_mbps)

        cck_flag = (_parse_numeric_series(df["radiotap.channel.flags.cck"], 0.0) > 0) | (
            rate_mbps <= 2.5
        )
        air_dur_us = _parse_numeric_series(df["wlan_radio.duration"], np.nan)
        est_air_us = 20.0 + (8.0 * mpdu_len) / np.maximum(rate_mbps, 1.0)
        air_dur_us = np.where(np.isnan(air_dur_us) | (air_dur_us <= 0), est_air_us, air_dur_us)

        tsf_us = _parse_numeric_series(df["wlan.fixed.timestamp"], np.nan)
        beacon_tu = _parse_numeric_series(df["wlan.fixed.beacon"], np.nan)
        reason_code = _parse_numeric_series(df["wlan.fixed.reason_code"], -1.0).astype(np.int32)
        mfpc = _parse_numeric_series(df["wlan.rsn.capabilities.mfpc"], np.nan)
        ie_len_sum = _sum_ie_tag_lengths(df["wlan.tag.length"])

        eapol_present = df["eapol.type"].notna().to_numpy()
        eapol_msg_nr = _parse_numeric_series(df["wlan_rsna_eapol.keydes.msgnr"], 0.0).astype(
            np.int32
        )

        bssid_arr = df["wlan.bssid"].fillna("").astype(str).str.lower().to_numpy()
        ta_arr = df["wlan.ta"].fillna("").astype(str).str.lower().to_numpy()
        ra_arr = df["wlan.ra"].fillna("").astype(str).str.lower().to_numpy()
        ssid_arr = df["wlan.ssid"].fillna("").astype(str).to_numpy()
        labels_arr = df["Label"].fillna("Normal").astype(str).to_numpy()

        if self.time_origin_s is None:
            self.time_origin_s = float(np.min(t_epoch))
        t0 = self.time_origin_s
        win_ids = np.floor((t_epoch - t0) / WINDOW_SEC).astype(np.int64)

        order = np.argsort(t_epoch, kind="mergesort")
        if not np.all(order == np.arange(len(t_epoch))):
            t_epoch = t_epoch[order]
            win_ids = win_ids[order]
            mpdu_len = mpdu_len[order]
            rssi = rssi[order]
            fc_type = fc_type[order]
            fc_sub = fc_sub[order]
            fc_retry = fc_retry[order]
            fc_pwrmgt = fc_pwrmgt[order]
            fc_prot = fc_prot[order]
            fc_frag = fc_frag[order]
            fc_mdata = fc_mdata[order]
            fc_ds = fc_ds[order]
            bad_fcs = bad_fcs[order]
            nav_dur = nav_dur[order]
            seq_num = seq_num[order]
            rate_mbps = rate_mbps[order]
            cck_flag = cck_flag[order]
            air_dur_us = air_dur_us[order]
            tsf_us = tsf_us[order]
            beacon_tu = beacon_tu[order]
            reason_code = reason_code[order]
            mfpc = mfpc[order]
            ie_len_sum = ie_len_sum[order]
            eapol_present = eapol_present[order]
            eapol_msg_nr = eapol_msg_nr[order]
            bssid_arr = bssid_arr[order]
            ta_arr = ta_arr[order]
            ra_arr = ra_arr[order]
            ssid_arr = ssid_arr[order]
            labels_arr = labels_arr[order]

        unique_wins, starts = np.unique(win_ids, return_index=True)
        ends = np.append(starts[1:], len(win_ids))

        rows: list[list[object]] = []
        if self.prev_win_id is None:
            self.prev_win_id = int(unique_wins[0]) - 1

        for raw_win_id, s_idx, e_idx in zip(unique_wins, starts, ends):
            w_id = int(raw_win_id)
            gap_wins = max(0, w_id - self.prev_win_id - 1)
            if gap_wins > 0:
                shift = min(64, gap_wins * 25)
                self.beacon_ring_64 = np.roll(self.beacon_ring_64, -shift)
                self.beacon_ring_64[-shift:] = 0.0
                self.packet_ring_64 = np.roll(self.packet_ring_64, -shift)
                self.packet_ring_64[-shift:] = 0.0
            self.prev_win_id = w_id

            n_pkts = int(e_idx - s_idx)
            if n_pkts <= 0:
                continue

            w_t = t_epoch[s_idx:e_idx]
            w_win_start = t0 + w_id * WINDOW_SEC
            w_type = fc_type[s_idx:e_idx]
            w_sub = fc_sub[s_idx:e_idx]
            w_rssi = rssi[s_idx:e_idx]
            w_mpdu = mpdu_len[s_idx:e_idx]
            w_prot = fc_prot[s_idx:e_idx]
            w_bssid = bssid_arr[s_idx:e_idx]
            w_ta = ta_arr[s_idx:e_idx]
            w_ra = ra_arr[s_idx:e_idx]
            w_ssid = ssid_arr[s_idx:e_idx]
            w_lbl = labels_arr[s_idx:e_idx]

            sub_bins = np.clip(((w_t - w_win_start) * 100.0).astype(np.int32), 0, 24)
            pkt_25 = np.bincount(sub_bins, minlength=25).astype(np.float64)
            is_bcn_or_probe = (w_type == 0) & ((w_sub == 8) | (w_sub == 5))
            bcn_25 = np.bincount(sub_bins[is_bcn_or_probe], minlength=25).astype(np.float64)

            self.beacon_ring_64 = np.roll(self.beacon_ring_64, -25)
            self.beacon_ring_64[-25:] = bcn_25
            self.packet_ring_64 = np.roll(self.packet_ring_64, -25)
            self.packet_ring_64[-25:] = pkt_25

            is_mgmt = w_type == 0
            is_ctrl = w_type == 1
            is_data = w_type == 2
            is_deauth_disas = is_mgmt & ((w_sub == 12) | (w_sub == 10))
            n_dd = int(np.sum(is_deauth_disas))
            deauth_disas_rate = n_dd / WINDOW_SEC

            w_eap = eapol_present[s_idx:e_idx]
            n_eap = int(np.sum(w_eap))
            eapol_frame_rate = n_eap / WINDOW_SEC

            w_msgnr = eapol_msg_nr[s_idx:e_idx]
            n_m1 = int(np.sum(w_eap & (w_msgnr == 1)))
            n_m2 = int(np.sum(w_eap & (w_msgnr == 2)))
            n_assoc_req = int(np.sum(is_mgmt & ((w_sub == 0) | (w_sub == 2))))
            eapol_handshake_asym = float((n_assoc_req + n_m1) / (n_m2 + 1.0))

            if n_dd > 0:
                bcast_dd = float(np.sum(w_ra[is_deauth_disas] == "ff:ff:ff:ff:ff:ff") / n_dd)
                unprot_dd = float(np.sum(w_prot[is_deauth_disas] == 0) / n_dd)
                rc_vals = reason_code[s_idx:e_idx][is_deauth_disas]
                rc_valid = rc_vals[rc_vals >= 0]
                rc_conc = (
                    float(np.max(np.bincount(rc_valid)) / len(rc_valid))
                    if len(rc_valid) > 0
                    else 1.0
                )
            else:
                bcast_dd = 0.0
                unprot_dd = 0.0
                rc_conc = 0.0

            non_eap_data = is_data & (~w_eap)
            n_ned = int(np.sum(non_eap_data))
            unprot_data_ratio = (
                float(np.sum(w_prot[non_eap_data] == 0) / n_ned) if n_ned > 0 else 0.0
            )
            unprot_bcast_score = float(unprot_data_ratio + bcast_dd)
            unprot_deauth_score = float(
                unprot_dd * self.base_pmf_capable + 0.5 * rc_conc * (1.0 if n_dd > 0 else 0.0)
            )

            w_seq = seq_num[s_idx:e_idx]
            seq_jumps = 0
            seq_checked = 0
            max_rssi_res = 0.0
            max_kalman_nis = 0.0

            mgmt_or_seq_idx = np.flatnonzero(is_mgmt | (w_seq >= 0))
            stride = max(1, len(mgmt_or_seq_idx) // 96)
            for k in mgmt_or_seq_idx[::stride]:
                b_id = w_bssid[k]
                sn = int(w_seq[k])
                if b_id and sn >= 0 and w_type[k] == 0 and w_sub[k] != 4:
                    prev_sn = self.last_seq_by_bssid.get(b_id, -1)
                    if prev_sn >= 0:
                        dsn = (sn - prev_sn) & 0x0FFF
                        seq_checked += 1
                        if dsn == 0 or (8 < dsn < 4090):
                            seq_jumps += 1
                    self.last_seq_by_bssid[b_id] = sn

                if w_type[k] == 0:
                    rv = float(w_rssi[k])
                    if not self.rssi_ready:
                        self.rssi_hist_3 = [rv, rv, rv]
                        self.iir_fast = rv
                        self.iir_slow = rv
                        self.kalman_x = rv
                        self.rssi_ready = True
                    self.rssi_hist_3.pop(0)
                    self.rssi_hist_3.append(rv)
                    med_r = float(np.median(self.rssi_hist_3))
                    res_inst = abs(rv - self.iir_slow)
                    self.iir_fast = 0.20 * med_r + 0.80 * self.iir_fast
                    self.iir_slow = 0.02 * med_r + 0.98 * self.iir_slow
                    res_dual = max(res_inst, abs(self.iir_fast - self.iir_slow))
                    max_rssi_res = max(max_rssi_res, res_dual)

                    p_pred = self.kalman_p + self.kalman_q
                    nu_inn = rv - self.kalman_x
                    s_inn = p_pred + self.kalman_r
                    nis = (nu_inn * nu_inn) / max(s_inn, 1e-6)
                    max_kalman_nis = max(max_kalman_nis, nis)
                    k_gain = p_pred / s_inn
                    self.kalman_x += k_gain * float(np.clip(nu_inn, -4.0, 4.0))
                    self.kalman_p = (1.0 - k_gain) * p_pred

            seq_gap_ratio = float(seq_jumps / max(1, seq_checked))
            rssi_dual_iir_res = float(max_rssi_res)
            kalman_rssi_nis = float(np.log1p(max_kalman_nis))

            mgmt_rssi = w_rssi[is_mgmt]
            mgmt_rssi_spread = (
                float(np.percentile(mgmt_rssi, 95) - np.percentile(mgmt_rssi, 5))
                if len(mgmt_rssi) >= 3
                else 0.0
            )

            beacon_mask = is_mgmt & (w_sub == 8)
            tsf_clock_skew = 0.0
            beacon_tsf_jitter = 0.0
            ie_rsn_mismatch = 0.0
            if np.any(beacon_mask):
                b_idxs = np.flatnonzero(beacon_mask)
                w_tsf = tsf_us[s_idx:e_idx]
                w_bint = beacon_tu[s_idx:e_idx]
                w_mfpc = mfpc[s_idx:e_idx]
                w_tagl = ie_len_sum[s_idx:e_idx]

                for bi in b_idxs:
                    b_mac = w_bssid[bi]
                    tsf_val = w_tsf[bi]
                    rx_val = w_t[bi]
                    if b_mac and not np.isnan(tsf_val):
                        if b_mac in self.last_tsf_by_bssid:
                            prev_rx, prev_tsf = self.last_tsf_by_bssid[b_mac]
                            dt_rx_us = (rx_val - prev_rx) * 1_000_000.0
                            dt_tsf_us = tsf_val - prev_tsf
                            if dt_tsf_us < -500.0:
                                tsf_clock_skew = max(
                                    tsf_clock_skew, float(np.log10(1.0 + abs(dt_tsf_us)))
                                )
                                beacon_tsf_jitter = max(
                                    beacon_tsf_jitter, float(np.log10(1.0 + abs(dt_tsf_us)))
                                )
                            elif dt_rx_us > 1000.0:
                                skew_us = abs(dt_tsf_us - dt_rx_us)
                                tsf_clock_skew = max(
                                    tsf_clock_skew, float(np.log10(1.0 + skew_us / 100.0))
                                )
                        self.last_tsf_by_bssid[b_mac] = (rx_val, tsf_val)

                    if not np.isnan(w_bint[bi]):
                        beacon_tsf_jitter = max(
                            beacon_tsf_jitter, abs(float(w_bint[bi]) - 100.0) / 25.0
                        )

                    tag_len = float(w_tagl[bi])
                    if tag_len > 0.0:
                        ie_dev = abs(tag_len - self.base_ie_len) / max(self.base_ie_len, 20.0)
                        ie_rsn_mismatch = max(ie_rsn_mismatch, ie_dev)
                    mf_val = w_mfpc[bi]
                    if self.base_pmf_capable > 0.5 and (np.isnan(mf_val) or mf_val < 0.5):
                        ie_rsn_mismatch += 1.0

                if len(b_idxs) >= 3:
                    b_iats = np.diff(w_t[b_idxs])
                    beacon_tsf_jitter += float(np.std(b_iats) / 0.1024)

            bcn_ac = (self.beacon_ring_64 - np.mean(self.beacon_ring_64)) * self.hann_64
            fft_bcn = np.fft.rfft(bcn_ac)
            psd_bcn = (fft_bcn.real**2 + fft_bcn.imag**2)[1:]
            psd_sum = float(np.sum(psd_bcn))
            if psd_sum > 1e-9:
                comb_energy = float(
                    psd_bcn[5] + psd_bcn[6] + psd_bcn[11] + psd_bcn[12] + psd_bcn[18] + psd_bcn[19]
                )
                beacon_fft_comb_ratio = comb_energy / psd_sum
            else:
                beacon_fft_comb_ratio = 0.0

            pkt_ac = (self.packet_ring_64 - np.mean(self.packet_ring_64)) * self.hann_64
            fft_pkt = np.fft.rfft(pkt_ac)
            psd_pkt = (fft_pkt.real**2 + fft_pkt.imag**2)[1:] + 1e-12
            p_psd = psd_pkt / np.sum(psd_pkt)
            psd_spectral_entropy = float(-np.sum(p_psd * np.log2(p_psd)) / np.log2(len(psd_pkt)))
            gm_psd = float(np.exp(np.mean(np.log(psd_pkt))))
            am_psd = float(np.mean(psd_pkt))
            psd_spectral_flatness = float(np.clip(gm_psd / max(am_psd, 1e-12), 0.0, 1.0))
            haar_dwt_burst_ratio = _haar_dwt_detail_ratio(self.packet_ring_64)

            mgmt_subs = np.clip(w_sub[is_mgmt], 0, 15)
            mgmt_counts = np.bincount(mgmt_subs, minlength=16) if len(mgmt_subs) > 0 else np.zeros(16)
            mgmt_subtype_entropy = _normalized_shannon_entropy(mgmt_counts, 16)

            valid_ts = (w_type >= 0) & (w_type <= 2)
            joint_idx = np.clip(w_type[valid_ts] * 16 + (w_sub[valid_ts] & 0x0F), 0, 47)
            cur_hist_48 = np.bincount(joint_idx, minlength=48).astype(np.float64)
            subtype_js_divergence = _jensen_shannon_divergence(cur_hist_48, self.calib_subtype_hist)

            n_uniq_ta = len(set(w_ta[w_ta != ""]))
            n_uniq_bssid = len(set(w_bssid[w_bssid != ""]))
            n_uniq_ssid = len(set(w_ssid[w_ssid != ""]))
            mac_ssid_cardinality = float(
                np.log1p(n_uniq_ta) + 0.5 * np.log1p(n_uniq_bssid + n_uniq_ssid)
            )

            fcs_error_ratio = float(np.mean(bad_fcs[s_idx:e_idx]))
            tot_air_us = float(np.sum(air_dur_us[s_idx:e_idx]))
            rf_airtime_util = float(np.clip(tot_air_us / (WINDOW_SEC * 1_000_000.0), 0.0, 2.0))
            cck_lowrate_ratio = float(np.mean(cck_flag[s_idx:e_idx]))
            phy_channel_load = float(0.6 * rf_airtime_util + 0.4 * cck_lowrate_ratio)

            nav_airtime_ratio = float(
                np.clip(np.sum(nav_dur[s_idx:e_idx]) / (WINDOW_SEC * 1_000_000.0), 0.0, 2.0)
            )

            retry_ratio = float(np.mean(fc_retry[s_idx:e_idx]))
            w_pwr = fc_pwrmgt[s_idx:e_idx]
            pwr_flips = 0
            for k in range(0, n_pkts, max(1, n_pkts // 64)):
                ta_k = w_ta[k]
                if ta_k:
                    pv = int(w_pwr[k])
                    if ta_k in self.last_pwr_by_ta and self.last_pwr_by_ta[ta_k] != pv:
                        pwr_flips += 1
                    self.last_pwr_by_ta[ta_k] = pv
            retry_pwrmgt_score = float(retry_ratio + (pwr_flips / max(1, min(n_pkts, 64))))

            n_data = int(np.sum(is_data))
            n_ctrl = int(np.sum(is_ctrl))
            ctrl_to_data_ratio = float(n_ctrl / (n_data + 1.0))

            if n_pkts >= 3:
                iats = np.maximum(np.diff(w_t), 0.0)
                mu_iat = float(np.mean(iats)) + 1e-7
                sd_iat = float(np.std(iats))
                cv_iat = sd_iat / mu_iat
                iat_fano_factor = float(np.log1p((sd_iat**2) / mu_iat))
            else:
                cv_iat = 1.0
                iat_fano_factor = 0.0
            data_iat_cv = float(
                0.5 * np.log1p(n_data / WINDOW_SEC) + 0.5 * np.clip(cv_iat, 0.0, 5.0)
            )

            mu_mpdu = float(np.mean(w_mpdu))
            sd_mpdu = float(np.std(w_mpdu))
            cv_mpdu = sd_mpdu / max(mu_mpdu, 1.0)
            mpdu_len_deviation = float(
                abs(mu_mpdu - self.base_mpdu_len) / max(self.base_mpdu_len, 50.0)
                + (1.0 / (1.0 + cv_mpdu))
            )

            w_ds = fc_ds[s_idx:e_idx]
            ds_direction_asym = float(np.mean(w_ds[is_data] == 0)) if n_data > 0 else 0.0
            frag_moredata_ratio = float(np.mean(fc_frag[s_idx:e_idx] | fc_mdata[s_idx:e_idx]))

            cur_pps = n_pkts / WINDOW_SEC
            self.ewma_pps_slow = 0.05 * cur_pps + 0.95 * self.ewma_pps_slow
            ewma_rate_burst = float(cur_pps / max(self.ewma_pps_slow, 1.0))

            non_normal = w_lbl[w_lbl != "Normal"]
            if len(non_normal) > 0:
                vals, cnts = np.unique(non_normal, return_counts=True)
                win_label = str(vals[np.argmax(cnts)])
                is_attack = 1
                atk_frac = float(len(non_normal) / n_pkts)
            else:
                win_label = "Normal"
                is_attack = 0
                atk_frac = 0.0

            if not self.calibrated and calibrate_initial_clean_windows > 0:
                self.normal_windows_seen += 1
                self.calib_subtype_hist += cur_hist_48
                self.calib_mpdu_lengths.append(mu_mpdu)
                if np.any(beacon_mask):
                    b_tl = ie_len_sum[s_idx:e_idx][beacon_mask]
                    b_tl = b_tl[b_tl > 0]
                    if len(b_tl) > 0:
                        self.calib_ie_lengths.extend(b_tl.tolist())
                    b_mf = mfpc[s_idx:e_idx][beacon_mask]
                    b_mf = b_mf[~np.isnan(b_mf)]
                    if len(b_mf) > 0:
                        self.base_pmf_capable = float(np.mean(b_mf) >= 0.5)
                    for bm in w_bssid[beacon_mask]:
                        if bm:
                            self.known_bssids.add(bm)
                self.base_mpdu_len = float(np.median(self.calib_mpdu_lengths))
                if self.calib_ie_lengths:
                    self.base_ie_len = float(np.median(self.calib_ie_lengths))
                if self.normal_windows_seen >= calibrate_initial_clean_windows:
                    self.calibrated = True

            feature_values = [
                deauth_disas_rate,
                seq_gap_ratio,
                rssi_dual_iir_res,
                beacon_tsf_jitter,
                beacon_fft_comb_ratio,
                mgmt_subtype_entropy,
                fcs_error_ratio,
                phy_channel_load,
                nav_airtime_ratio,
                retry_pwrmgt_score,
                data_iat_cv,
                ctrl_to_data_ratio,
                eapol_frame_rate,
                rf_airtime_util,
                ie_rsn_mismatch,
                unprot_bcast_score,
                eapol_handshake_asym,
                kalman_rssi_nis,
                tsf_clock_skew,
                psd_spectral_entropy,
                haar_dwt_burst_ratio,
                subtype_js_divergence,
                cck_lowrate_ratio,
                mpdu_len_deviation,
                mac_ssid_cardinality,
                psd_spectral_flatness,
                iat_fano_factor,
                ds_direction_asym,
                frag_moredata_ratio,
                ewma_rate_burst,
                mgmt_rssi_spread,
                unprot_deauth_score,
            ]
            rows.append(
                [w_id, w_win_start - t0, n_pkts, is_attack, atk_frac, win_label] + feature_values
            )

        columns = list(METADATA_HEAD_COLS) + list(FEATURE_POOL_32)
        return pd.DataFrame(rows, columns=columns)


def inspect_awid3_dataset_root(csv_root: Path) -> list[str]:
    """Return discovered AWID3 attack scenario directories under a raw CSV root."""
    if not csv_root.exists():
        return []
    found: list[str] = []
    for sub in sorted(csv_root.iterdir()):
        if sub.is_dir():
            name = sub.name.split(".", 1)[-1] if "." in sub.name else sub.name
            if name in AWID3_SCENARIOS:
                found.append(name)
    return found


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Inspect an AWID3 directory or extract one capture CSV.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--csv-root",
        type=Path,
        help="Path to raw AWID3 CSV root directory.",
    )
    source.add_argument("--csv-file", type=Path, help="One capture CSV in chronological order.")
    parser.add_argument("--scenario", choices=AWID3_SCENARIOS)
    parser.add_argument("--out-file", type=Path, help="Destination Parquet file for the extracted windows.")
    args = parser.parse_args(argv)
    if args.csv_root is not None:
        if args.scenario or args.out_file:
            parser.error("--scenario and --out-file require --csv-file")
        scenarios = inspect_awid3_dataset_root(args.csv_root)
        print(f"[EWIDS-FEATURES] Discovered {len(scenarios)} AWID3 scenarios: {scenarios}")
        return
    if not args.scenario or args.out_file is None or args.out_file.suffix.lower() != ".parquet":
        parser.error("--csv-file requires --scenario and a Parquet --out-file")
    if args.out_file.exists():
        parser.error(f"Output already exists: {args.out_file}")

    selected_columns = set(RAW_CSV_COLUMNS)
    packets = pd.read_csv(args.csv_file, usecols=lambda name: name in selected_columns)
    extractor = PacketWindowExtractor()
    # A new capture uses the initial reference. The supplied labels are for output only.
    try:
        windows = extractor.process_dataframe(packets)
    except KeyError as exc:
        parser.error(f"Capture CSV is missing a required column: {exc}")
    if windows.empty:
        parser.error("The capture CSV contains no windows with usable timestamps.")
    windows["Scenario"] = args.scenario
    windows["seq_idx"] = windows["win_id"]
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    windows.to_parquet(args.out_file, index=False)
    print(f"[EWIDS-FEATURES] Wrote {len(windows)} windows to {args.out_file}")


if __name__ == "__main__":
    main()
