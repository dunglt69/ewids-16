"""Score fusion and post-filter variants (Addendum 3 of results/robustness/PROTOCOL.md).

Compares EWIDS-16 with Gaussian Mahalanobis, two fusions of the two scores, and EWIDS-16 with a
causal three-window median filter. Every candidate calibrates its own threshold from its own
validation-normal scores. Decisions use Dev only; Test is reported for confirmation.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from ewids.config import EwidsPaths, new_results_dir
from ewids.fullbench import (
    COLS,
    RULES,
    best_f1_threshold,
    free_metrics,
    rule_taus,
    thr_metrics,
)
from ewids.model import EWIDSDetector, causal_median3_filter, causal_spike_filter
from ewids.robustness import (
    chronological_split,
    load_frames,
    purged_block_folds,
    t_interval,
)

REFERENCE = "EWIDS-16"
CANDIDATES = ("EWIDS-16", "Gaussian Mahalanobis", "Fusion-mean", "Fusion-max", "EWIDS-16 + median-3")
DECISION_METRICS = (("f1", 0.0), ("pr_auc", -0.001), ("recall_at_1pct_fpr", -0.01))

Filter = Callable[[pd.DataFrame, np.ndarray], np.ndarray]


def robust_normaliser(s_val: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Maps a raw score so that the validation-normal median is 0 and its q99.5 is 1."""
    med = float(np.median(s_val))
    span = max(float(np.quantile(s_val, 0.995)) - med, 1e-6)
    return lambda s: (s - med) / span


def candidate_raw_scores(
    df_fit: pd.DataFrame, df_val: pd.DataFrame, frames: Sequence[pd.DataFrame], seed: int
) -> dict[str, tuple[list[np.ndarray], Filter]]:
    """Raw scores on df_val followed by each frame in `frames`, plus the post-filter to apply."""
    x_fit = df_fit[COLS].to_numpy()
    ew = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=seed, qat_int16=True).fit(x_fit, df_val, COLS)
    z_fit = ew.scaler.transform(x_fit)
    zs = [ew.scaler.transform(f[COLS].to_numpy()) for f in (df_val, *frames)]

    s_ew = [ew.raw_window_score(z, "int16") for z in zs]
    lw = LedoitWolf().fit(z_fit)

    def maha(z: np.ndarray) -> np.ndarray:
        d = z - lw.location_
        return np.log1p(np.maximum(0.0, np.sum((d @ lw.precision_) * d, axis=1)))

    s_mh = [maha(z) for z in zs]
    n_ew, n_mh = robust_normaliser(s_ew[0]), robust_normaliser(s_mh[0])
    a = [n_ew(s) for s in s_ew]
    b = [n_mh(s) for s in s_mh]
    return {
        "EWIDS-16": (s_ew, causal_spike_filter),
        "Gaussian Mahalanobis": (s_mh, causal_spike_filter),
        "Fusion-mean": ([0.5 * (x + y) for x, y in zip(a, b)], causal_spike_filter),
        "Fusion-max": ([np.maximum(x, y) for x, y in zip(a, b)], causal_spike_filter),
        "EWIDS-16 + median-3": (s_ew, causal_median3_filter),
    }


def candidate_rows(
    run: dict[str, object], name: str, s_val: np.ndarray, s_dev: np.ndarray, s_test: np.ndarray,
    y_dev: np.ndarray, y_test: np.ndarray,
) -> list[dict[str, object]]:
    taus = rule_taus(s_val, None)
    dev_f1 = {r: thr_metrics(y_dev, s_dev, t)["f1"] for r, t in taus.items()}
    chosen = max(dev_f1, key=lambda r: (dev_f1[r], -RULES.index(r)))
    rules = dict(taus)
    rules["selected"] = taus[chosen]
    rules["best-F1 on Dev"] = best_f1_threshold(y_dev, s_dev)
    fm = {"dev": free_metrics(y_dev, s_dev), "test": free_metrics(y_test, s_test)}
    rows = []
    for rule, tau in rules.items():
        for split, y, s in (("dev", y_dev, s_dev), ("test", y_test, s_test)):
            rows.append({**run, "model": name, "rule": rule, "selected_rule": chosen if rule == "selected" else "",
                         "split": split, "tau": tau, **thr_metrics(y, s, tau), **fm[split]})
    return rows


def false_positive_positions(df: pd.DataFrame, y: np.ndarray, s: np.ndarray, tau: float) -> dict[str, int]:
    """Counts false positives by distance (in windows) to the last attack window of the same trace."""
    counts = {"before first attack": 0, "0-4 after attack": 0, "5-40 after attack": 0, ">40 after attack": 0}
    df = df.reset_index(drop=True)
    fp = (s >= tau) & (y == 0)
    for idx in df.groupby("Scenario", sort=False).groups.values():
        sub = df.loc[idx].sort_values("seq_idx")
        order = sub.index.to_numpy()
        seq = sub["seq_idx"].to_numpy()
        att_seq = seq[y[order] == 1]
        for pos in np.flatnonzero(fp[order]):
            prev = att_seq[att_seq < seq[pos]]
            if prev.size == 0:
                counts["before first attack"] += 1
                continue
            gap = int(seq[pos] - prev.max())
            key = "0-4 after attack" if gap <= 4 else "5-40 after attack" if gap <= 40 else ">40 after attack"
            counts[key] += 1
    return counts


_G: dict[str, object] = {}


def _init(data_dir: str) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    df_tn, df_dev, df_test, _ = load_frames(EwidsPaths.resolve(data_dir=Path(data_dir)))
    _G.update(df_dev=df_dev, df_test=df_test, chrono=chronological_split(df_tn), folds=purged_block_folds(df_tn, 5))


def job(spec: tuple[str, int, int, int]) -> tuple[list[dict[str, object]], dict[str, object]]:
    protocol, run_id, seed, fold = spec
    df_dev, df_test = _G["df_dev"], _G["df_test"]  # type: ignore[misc]
    df_fit, df_val = _G["chrono"] if protocol == "A_chrono" else _G["folds"][fold]  # type: ignore[index]
    run = {"protocol": protocol, "run_id": run_id, "seed": seed, "fold": fold}
    y_dev = df_dev["is_attack"].to_numpy(dtype=int)
    y_test = df_test["is_attack"].to_numpy(dtype=int)

    rows: list[dict[str, object]] = []
    fp_diag: dict[str, object] = {}
    for name, (scores, filt) in candidate_raw_scores(df_fit, df_val, (df_dev, df_test), seed).items():
        s_val, s_dev, s_test = filt(df_val, scores[0]), filt(df_dev, scores[1]), filt(df_test, scores[2])
        new_rows = candidate_rows(run, name, s_val, s_dev, s_test, y_dev, y_test)
        rows += new_rows
        if name == REFERENCE:
            tau = next(r["tau"] for r in new_rows if r["rule"] == "selected")
            fp_diag = {**run, **false_positive_positions(df_dev, y_dev, s_dev, float(tau))}
    return rows, fp_diag


def paired_against_reference(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    sel = df[df["rule"] == "selected"]
    for (proto, split), g in sel.groupby(["protocol", "split"], sort=False):
        ref = g[g["model"] == REFERENCE].set_index("run_id")
        for name in CANDIDATES[1:]:
            cand = g[g["model"] == name].set_index("run_id")
            common = ref.index.intersection(cand.index)
            row: dict[str, object] = {"protocol": proto, "split": split, "candidate": name, "n_runs": len(common)}
            for m in ("f1", "precision", "recall", "fpr", "pr_auc", "roc_auc", "recall_at_1pct_fpr"):
                d = cand.loc[common, m].to_numpy(float) - ref.loc[common, m].to_numpy(float)
                mean, _, lo, hi = t_interval(d)
                row[f"d_{m}_mean"], row[f"d_{m}_ci_lo"], row[f"d_{m}_ci_hi"] = mean, lo, hi
                row[f"wins_{m}"] = int(np.sum(d > 1e-12))
            out.append(row)
    return pd.DataFrame(out)


def apply_decision_rule(paired: pd.DataFrame) -> dict[str, object]:
    dev = paired[paired["split"] == "dev"]
    passing = []
    for name, g in dev.groupby("candidate", sort=False):
        if set(g["protocol"]) != {"A_chrono", "B_purged_kfold"}:
            continue
        ok = all((g[f"d_{m}_ci_lo"] > bound).all() for m, bound in DECISION_METRICS)
        if ok:
            passing.append((float(g["d_f1_mean"].mean()), name))
    chosen: str | None = max(passing)[1] if passing else None
    return {"passing_candidates": [n for _, n in sorted(passing, reverse=True)], "adopted": chosen or REFERENCE}


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for kv, g in df.groupby(["protocol", "model", "rule", "split"], sort=False):
        row = dict(zip(["protocol", "model", "rule", "split"], kv))
        row["n_runs"] = g["run_id"].nunique()
        for m in ("f1", "precision", "recall", "fpr", "pr_auc", "roc_auc", "recall_at_1pct_fpr"):
            mean, sd, lo, hi = t_interval(g[m].to_numpy(dtype=float))
            row[f"{m}_mean"], row[f"{m}_std"], row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = mean, sd, lo, hi
        out.append(row)
    return pd.DataFrame(out)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="EWIDS-16 score fusion and post-filter study.")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--cv-seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args(argv)

    paths = EwidsPaths.resolve(data_dir=args.data_dir, results_dir=args.results_dir or new_results_dir("fusion"))
    out = paths.results_dir / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("ewids.fusion")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(out / "fusion.log", mode="w", encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)

    jobs = [("A_chrono", s, s, -1) for s in range(args.n_seeds)]
    jobs += [("B_purged_kfold", f * args.cv_seeds + s, s, f) for f in range(5) for s in range(args.cv_seeds)]
    t0 = time.perf_counter()
    rows: list[dict[str, object]] = []
    diags: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(str(paths.data_dir),)) as ex:
        for i, (r, d) in enumerate(ex.map(job, jobs), start=1):
            rows += r
            diags.append(d)
            log.info("%d/%d jobs | %.0fs", i, len(jobs), time.perf_counter() - t0)

    df = pd.DataFrame(rows)
    df.to_csv(out / "fusion_runs_long.csv", index=False)
    summarize(df).to_csv(out / "fusion_summary.csv", index=False)
    paired = paired_against_reference(df)
    paired.to_csv(out / "fusion_paired_vs_ewids.csv", index=False)
    pd.DataFrame(diags).to_csv(out / "fusion_dev_false_positive_positions.csv", index=False)
    decision = apply_decision_rule(paired)
    meta = {"jobs": len(jobs), "rows": len(df), "elapsed_s": round(time.perf_counter() - t0, 1), **decision}
    (out / "fusion_decision.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Done %s", meta)


if __name__ == "__main__":
    main()
