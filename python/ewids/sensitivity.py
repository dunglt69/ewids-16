"""DSP feature-subset search and calibration-length sensitivity for EWIDS-16.

Implements Addendum 1 of results/robustness/PROTOCOL.md:
  S.  All 16 subsets of the four time-frequency DSP features (20 seeds + purged 5-fold x 4 seeds).
  C1. Threshold estimation length using out-of-fold normal scores.
  C2. On-device ambient recalibration length, mirroring ewids_engine.c.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ewids.config import EwidsPaths, new_results_dir
from ewids.features import EWIDS_16_FEATURES
from ewids.metrics import evaluate_predictions
from ewids.model import EWIDSDetector, sym_log1p
from ewids.robustness import (
    chronological_split,
    load_frames,
    purged_block_folds,
    t_interval,
)

DSP_FEATURES = ["rssi_dual_iir_res", "beacon_fft_comb_ratio", "haar_dwt_burst_ratio", "psd_spectral_flatness"]
DSP_SHORT = {
    "rssi_dual_iir_res": "IIR",
    "beacon_fft_comb_ratio": "FFT",
    "haar_dwt_burst_ratio": "Haar",
    "psd_spectral_flatness": "SFM",
}
FFT_FEATURES = {"beacon_fft_comb_ratio", "psd_spectral_flatness"}
BASE_12 = [c for c in EWIDS_16_FEATURES if c not in DSP_FEATURES]

# Mirrors EWIDS_IS_AMBIENT in firmware/components/ewids_core/src/ewids_engine.c
AMBIENT_MASK = np.array([0, 1, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 0], dtype=bool)
IDX_DEAUTH = EWIDS_16_FEATURES.index("deauth_disas_rate")
IDX_RSN = EWIDS_16_FEATURES.index("ie_rsn_mismatch")
IDX_EAPOL = EWIDS_16_FEATURES.index("eapol_handshake_asym")

SEGMENT_SECONDS = (10, 30, 60, 120, 180)
RECAL_WINDOWS = (40, 120, 240, 480)


def subset_label(subset: Sequence[str]) -> str:
    return "none" if not subset else "+".join(DSP_SHORT[c] for c in subset)


def all_subsets() -> list[tuple[str, ...]]:
    out: list[tuple[str, ...]] = []
    for r in range(len(DSP_FEATURES) + 1):
        out.extend(itertools.combinations(DSP_FEATURES, r))
    return out


def subset_cols(subset: Sequence[str]) -> list[str]:
    keep = set(BASE_12) | set(subset)
    return [c for c in EWIDS_16_FEATURES if c in keep]


# ---------------------------------------------------------------------------
# S. Subset search (process pool)
# ---------------------------------------------------------------------------

_G: dict[str, object] = {}


def _init_worker(data_dir: str) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    paths = EwidsPaths.resolve(data_dir=Path(data_dir))
    df_tn, df_dev, df_test, boundary = load_frames(paths)
    _G["df_dev"], _G["df_test"], _G["boundary"] = df_dev, df_test, boundary
    _G["splits"] = {("A_seeds", -1): chronological_split(df_tn)}
    for f, fv in enumerate(purged_block_folds(df_tn, 5)):
        _G["splits"][("B_purged_kfold", f)] = fv


def _subset_job(job: tuple[str, int, int, int]) -> list[dict[str, object]]:
    protocol, fold, seed, run_id = job
    df_fit, df_val = _G["splits"][(protocol, fold)]  # type: ignore[index]
    df_dev, df_test, boundary = _G["df_dev"], _G["df_test"], _G["boundary"]
    rows = []
    for subset in all_subsets():
        cols = subset_cols(subset)
        m = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=seed, qat_int16=False).fit(df_fit[cols].to_numpy(), df_val, cols)
        for split, df in (("dev", df_dev), ("test", df_test)):
            s = m.score_dataframe(df, cols, mode="fp32", causal=True)  # type: ignore[arg-type]
            met = evaluate_predictions(df, s, m.tau_fp32_, boundary)  # type: ignore[arg-type]
            rows.append(
                {
                    "protocol": protocol, "run_id": run_id, "seed": seed, "fold": fold,
                    "subset": subset_label(subset), "n_dsp": len(subset),
                    "n_fft": sum(c in FFT_FEATURES for c in subset), "n_features": len(cols), "split": split,
                    "pr_auc": met["pr_auc_raw"], "roc_auc": met["roc_auc_raw"], "f1": met["f1_raw"],
                    "recall": met["recall_raw"], "fpr": met["fpr_raw"],
                    "rec_Deauth": met["rec_Deauth"], "rec_Disas": met["rec_Disas"], "rec_ReAssoc": met["rec_ReAssoc"],
                    "rec_Rogue_AP": met["rec_Rogue_AP"], "rec_Evil_Twin": met["rec_Evil_Twin"],
                }
            )
    return rows


def run_subset_search(paths: EwidsPaths, out_dir: Path, n_seeds: int, cv_seeds: int, workers: int, log: logging.Logger) -> pd.DataFrame:
    jobs: list[tuple[str, int, int, int]] = [("A_seeds", -1, s, s) for s in range(n_seeds)]
    rid = 0
    for f in range(5):
        for s in range(cv_seeds):
            jobs.append(("B_purged_kfold", f, s, rid))
            rid += 1
    rows: list[dict[str, object]] = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(paths.data_dir),)) as ex:
        for i, res in enumerate(ex.map(_subset_job, jobs), start=1):
            rows.extend(res)
            log.info("S | %d/%d runs done | %.0fs", i, len(jobs), time.perf_counter() - t0)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "dsp_subsets_runs_long.csv", index=False)
    return df


def analyze_subsets(df: pd.DataFrame) -> pd.DataFrame:
    full_label = subset_label(DSP_FEATURES)
    out = []
    for (protocol, subset), g in df.groupby(["protocol", "subset"], sort=False):
        row: dict[str, object] = {
            "protocol": protocol, "subset": subset,
            "n_dsp": int(g["n_dsp"].iloc[0]), "n_fft": int(g["n_fft"].iloc[0]), "n_features": int(g["n_features"].iloc[0]),
        }
        for split in ("dev", "test"):
            gs = g[g["split"] == split].set_index("run_id").sort_index()
            full = df[(df["protocol"] == protocol) & (df["subset"] == full_label) & (df["split"] == split)].set_index("run_id").sort_index()
            for metric in ("pr_auc", "roc_auc", "f1", "recall", "fpr"):
                mean, sd, _lo, _hi = t_interval(gs[metric].to_numpy(dtype=float))
                row[f"{split}_{metric}_mean"] = mean
                row[f"{split}_{metric}_std"] = sd
                d = gs[metric].to_numpy(dtype=float) - full.loc[gs.index, metric].to_numpy(dtype=float)
                dm, _, dlo, dhi = t_interval(d)
                row[f"{split}_delta_{metric}_vs_all4_mean"] = dm
                row[f"{split}_delta_{metric}_vs_all4_ci_lo"] = dlo
                row[f"{split}_delta_{metric}_vs_all4_ci_hi"] = dhi
        out.append(row)
    res = pd.DataFrame(out)
    ni = res.groupby("subset")["dev_delta_pr_auc_vs_all4_ci_lo"].min() > -0.001
    res["non_inferior_both_protocols"] = res["subset"].map(ni)
    return res


# ---------------------------------------------------------------------------
# Fast threshold metrics
# ---------------------------------------------------------------------------


def fast_metrics(y: np.ndarray, s: np.ndarray, tau: float) -> tuple[float, float, float]:
    pred = s >= tau
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    n_neg = max(1, int(np.sum(y == 0)))
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return f1, tp / max(1, tp + fn), fp / n_neg


def tau_rule(x: np.ndarray) -> float:
    return float(np.quantile(x, 0.995) + 0.75 * np.std(x))


# ---------------------------------------------------------------------------
# C1. Threshold estimation length
# ---------------------------------------------------------------------------


def run_threshold_length(
    df_tn: pd.DataFrame, df_dev: pd.DataFrame, df_test: pd.DataFrame, cv_seeds: int, n_draws: int, log: logging.Logger
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = list(EWIDS_16_FEATURES)
    folds = purged_block_folds(df_tn, 5)
    y_dev = df_dev["is_attack"].to_numpy(dtype=int)
    y_test = df_test["is_attack"].to_numpy(dtype=int)
    rng = np.random.default_rng(2027)
    draws: list[dict[str, object]] = []
    rules: list[dict[str, object]] = []

    for seed in range(cv_seeds):
        models, fold_taus = [], []
        oof_parts = []
        for f, (fit_f, val_f) in enumerate(folds):
            m = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=seed, qat_int16=True).fit(fit_f[cols].to_numpy(), val_f, cols)
            s_val = m.score_dataframe(val_f, cols, mode="int16", causal=True)
            fold_taus.append(float(m.tau_int16_))
            part = val_f[["Scenario", "seq_idx"]].copy()
            part["score"] = s_val
            oof_parts.append(part)
            models.append(
                (
                    m.score_dataframe(df_dev, cols, mode="int16", causal=True),
                    m.score_dataframe(df_test, cols, mode="int16", causal=True),
                )
            )
        oof = pd.concat(oof_parts, ignore_index=True).sort_values(["Scenario", "seq_idx"])
        traces = {sc: g["score"].to_numpy() for sc, g in oof.groupby("Scenario", sort=False)}
        log.info("C1 seed=%d | OOF windows=%d | fold taus=%s", seed, len(oof), np.round(fold_taus, 3).tolist())

        def eval_tau(tau: float, models=models) -> dict[str, float]:
            acc = {"dev_f1": [], "dev_recall": [], "dev_fpr": [], "test_f1": [], "test_recall": [], "test_fpr": []}
            for s_dev, s_test in models:
                for split, y, s in (("dev", y_dev, s_dev), ("test", y_test, s_test)):
                    f1, rec, fpr = fast_metrics(y, s, tau)
                    acc[f"{split}_f1"].append(f1)
                    acc[f"{split}_recall"].append(rec)
                    acc[f"{split}_fpr"].append(fpr)
            return {k: float(np.mean(v)) for k, v in acc.items()}

        for name, tau in (
            ("per-fold threshold (own validation block)", None),
            ("median of 5 fold thresholds", float(np.median(fold_taus))),
            ("pooled out-of-fold threshold", tau_rule(oof["score"].to_numpy())),
        ):
            if tau is None:
                for f, ((s_dev, s_test), t_f) in enumerate(zip(models, fold_taus)):
                    r = {"seed": seed, "rule": name, "fold": f, "tau": t_f}
                    for split, y, s in (("dev", y_dev, s_dev), ("test", y_test, s_test)):
                        f1, rec, fpr = fast_metrics(y, s, t_f)
                        r.update({f"{split}_f1": f1, f"{split}_recall": rec, f"{split}_fpr": fpr})
                    rules.append(r)
            else:
                rules.append({"seed": seed, "rule": name, "fold": -1, "tau": tau, **eval_tau(tau)})

        names = list(traces)
        for sec in SEGMENT_SECONDS:
            n_win = sec * 4
            for mode in ("single trace", "spread over 5 traces"):
                for _ in range(n_draws):
                    if mode == "single trace":
                        sc = names[rng.integers(len(names))]
                        arr = traces[sc]
                        if len(arr) < n_win:
                            continue
                        st = int(rng.integers(0, len(arr) - n_win + 1))
                        seg = arr[st : st + n_win]
                    else:
                        per = max(1, n_win // len(names))
                        pieces = []
                        for sc in names:
                            arr = traces[sc]
                            st = int(rng.integers(0, len(arr) - per + 1))
                            pieces.append(arr[st : st + per])
                        seg = np.concatenate(pieces)
                    tau = tau_rule(seg)
                    draws.append({"seed": seed, "seconds": sec, "mode": mode, "tau": tau, **eval_tau(tau)})
    return pd.DataFrame(draws), pd.DataFrame(rules)


# ---------------------------------------------------------------------------
# C2. On-device ambient recalibration length
# ---------------------------------------------------------------------------


def fast_spike_filter_sorted(raw: np.ndarray, contiguous: np.ndarray) -> np.ndarray:
    prev = np.concatenate(([0.0], raw[:-1]))
    filt = 0.75 * raw + 0.25 * np.minimum(raw, prev)
    return np.where(contiguous, filt, raw)


def run_recalibration_length(
    df_tn: pd.DataFrame, df_dev: pd.DataFrame, df_test: pd.DataFrame, n_seeds: int, n_draws: int, log: logging.Logger
) -> pd.DataFrame:
    cols = list(EWIDS_16_FEATURES)
    df_fit, df_val = chronological_split(df_tn)
    rng = np.random.default_rng(2028)
    scen = sorted(df_test["Scenario"].unique())

    def prep(df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        out = {}
        for sc, g in df.groupby("Scenario", sort=False):
            g = g.sort_values("seq_idx")
            seq = g["seq_idx"].to_numpy()
            contiguous = np.concatenate(([False], np.diff(seq) == 1))
            out[str(sc)] = (g[cols].to_numpy(dtype=np.float64), g["is_attack"].to_numpy(dtype=int), contiguous)
        return out

    dev_by, test_by = prep(df_dev), prep(df_test)
    normal_by = {str(sc): g.sort_values("seq_idx")[cols].to_numpy(dtype=np.float64) for sc, g in df_tn.groupby("Scenario", sort=False)}
    rows: list[dict[str, object]] = []

    for seed in range(n_seeds):
        m = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=seed, qat_int16=True).fit(df_fit[cols].to_numpy(), df_val, cols)
        med0, scale = m.scaler.med_.copy(), m.scaler.scale_.copy()
        tau, gate = float(m.tau_int16_), float(m.cal_gate_int16_)

        def score(x: np.ndarray, med: np.ndarray, contiguous: np.ndarray, m=m, scale=scale) -> np.ndarray:
            z = np.clip((sym_log1p(x) - med) / scale, -32.0, 32.0)
            return fast_spike_filter_sorted(m.raw_window_score(z, "int16"), contiguous)

        def recalibrate(xn: np.ndarray, start: int, n_target: int, m=m, med0=med0, scale=scale, gate=gate) -> tuple[np.ndarray, bool, int]:
            z = np.clip((sym_log1p(xn) - med0) / scale, -32.0, 32.0)
            risk = m.raw_window_score(z, "int16")
            max_contam = max(3, n_target // 10)
            clean_sum = np.zeros(len(cols))
            n_clean = n_bad = 0
            i = start
            while i < len(xn):
                x = xn[i]
                ok = x[IDX_DEAUTH] <= 0.0 and x[IDX_RSN] < 1.0 and x[IDX_EAPOL] < 3.0 and risk[i] <= gate
                if ok:
                    clean_sum += sym_log1p(x)
                    n_clean += 1
                    if n_clean >= n_target:
                        med = med0.copy()
                        mean_xl = clean_sum / n_clean
                        med[AMBIENT_MASK] = (mean_xl - m.mu_z_ * scale)[AMBIENT_MASK]
                        return med, True, i - start + 1
                else:
                    n_bad += 1
                    if n_bad >= max_contam:
                        return med0, False, i - start + 1
                i += 1
            return med0, False, i - start

        def pooled_eval(meds: dict[str, np.ndarray], med0=med0, tau=tau, score=score) -> dict[str, float]:
            res: dict[str, float] = {}
            for split, data in (("dev", dev_by), ("test", test_by)):
                ys, ss = [], []
                for sc, (x, y, cont) in data.items():
                    ss.append(score(x, meds.get(sc, med0), cont))
                    ys.append(y)
                f1, rec, fpr = fast_metrics(np.concatenate(ys), np.concatenate(ss), tau)
                res.update({f"{split}_f1": f1, f"{split}_recall": rec, f"{split}_fpr": fpr})
            return res

        rows.append({"seed": seed, "recal_windows": 0, "recal_seconds": 0, "draw": -1, "n_accepted": 0, **pooled_eval({})})
        for n_target in RECAL_WINDOWS:
            for d in range(n_draws):
                meds: dict[str, np.ndarray] = {}
                n_acc = 0
                for sc in scen:
                    xn = normal_by[sc]
                    if len(xn) < n_target + 5:
                        continue
                    st = int(rng.integers(0, len(xn) - n_target))
                    med, ok, _ = recalibrate(xn, st, n_target)
                    meds[sc] = med
                    n_acc += int(ok)
                rows.append(
                    {"seed": seed, "recal_windows": n_target, "recal_seconds": n_target // 4, "draw": d, "n_accepted": n_acc, **pooled_eval(meds)}
                )
        log.info("C2 seed=%d done", seed)
    return pd.DataFrame(rows)


def summarize_draws(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    out = []
    for kv, g in df.groupby(keys, sort=False):
        row = dict(zip(keys, kv if isinstance(kv, tuple) else (kv,)))
        row["n_draws"] = len(g)
        for col in ("dev_f1", "dev_recall", "dev_fpr", "test_f1", "test_recall", "test_fpr"):
            v = g[col].to_numpy(dtype=float)
            row[f"{col}_median"] = float(np.median(v))
            row[f"{col}_p05"] = float(np.percentile(v, 5))
            row[f"{col}_p95"] = float(np.percentile(v, 95))
            row[f"{col}_min"] = float(np.min(v))
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="EWIDS-16 DSP subset search and calibration sensitivity.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--experiment", choices=("subsets", "calibration", "all"), default="all")
    parser.add_argument("--n-seeds", type=int, default=20)
    parser.add_argument("--cv-seeds", type=int, default=4)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--draws", type=int, default=100)
    args = parser.parse_args(argv)

    paths = EwidsPaths.resolve(data_dir=args.data_dir, results_dir=args.results_dir or new_results_dir("sensitivity"))
    out_dir = paths.results_dir / "robustness"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(f"ewids.sensitivity.{args.experiment}")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(out_dir / f"sensitivity_{args.experiment}.log", mode="w", encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)

    t0 = time.perf_counter()
    if args.experiment in ("subsets", "all"):
        df_s = run_subset_search(paths, out_dir, args.n_seeds, args.cv_seeds, args.workers, log)
        analyze_subsets(df_s).to_csv(out_dir / "dsp_subsets_summary.csv", index=False)

    if args.experiment in ("calibration", "all"):
        df_tn, df_dev, df_test, _ = load_frames(paths)
        d1, r1 = run_threshold_length(df_tn, df_dev, df_test, args.cv_seeds, args.draws, log)
        d1.to_csv(out_dir / "threshold_length_draws.csv", index=False)
        r1.to_csv(out_dir / "threshold_rules.csv", index=False)
        summarize_draws(d1, ["seconds", "mode"]).to_csv(out_dir / "threshold_length_summary.csv", index=False)
        d2 = run_recalibration_length(df_tn, df_dev, df_test, 5, max(10, args.draws // 2), log)
        d2.to_csv(out_dir / "recalibration_length_draws.csv", index=False)
        summarize_draws(d2, ["recal_seconds"]).to_csv(out_dir / "recalibration_length_summary.csv", index=False)

    meta = {"experiment": args.experiment, "elapsed_s": round(time.perf_counter() - t0, 1)}
    (out_dir / f"sensitivity_{args.experiment}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Done | %s", json.dumps(meta))


if __name__ == "__main__":
    main()
