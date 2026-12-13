"""Full benchmark with per-model thresholds (Addendum 2 of results/robustness/PROTOCOL.md).

Every model is trained from scratch per run and calibrates its own threshold from its own
validation-normal scores. Protocols: A (chronological, 20 seeds), B (purged blocked 5-fold x 4
seeds), R (random stratified 80/20, 20 seeds, leaky reference).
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

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy import stats
from sklearn.covariance import OAS, EmpiricalCovariance, LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    ExtraTreesClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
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
    vime_fit_and_score,
)
from ewids.config import EwidsPaths, new_results_dir
from ewids.features import AWID3_SCENARIOS, EWIDS_16_FEATURES
from ewids.model import EWIDSDetector, causal_spike_filter, train_denoising_autoencoder
from ewids.robustness import (
    chronological_split,
    load_frames,
    purged_block_folds,
    t_interval,
)

COLS = list(EWIDS_16_FEATURES)
RULES = ("q99.5", "q99", "q99.9", "q99.5+0.75sd", "native")
FAMILY_HOLDOUT: dict[tuple[str, ...], list[str]] = {
    ("Deauth", "Disas"): ["Deauth", "Disas"],
    ("(Re)Assoc",): ["(Re)Assoc"],
    ("Rogue_AP", "Evil_Twin"): ["Rogue_AP", "Evil_Twin"],
}
FLASH_KB = {
    "EWIDS-16 QAT INT16": 2.44, "MSE-DAE": 3.2, "PCA (T2+SPE)": 1.2, "Gaussian Mahalanobis": 1.3,
    "Isolation Forest": 68.0, "HBOS": 1.8, "LOF": 192.0, "One-Class SVM": 34.0, "ECOD": 48.0,
    "COPOD": 48.0, "Deep SVDD": 1.8, "KitNET": 6.4, "GMM (K=4)": 5.6, "kNN (DTE-NP)": 192.0,
    "VIME": 4.8, "MCM": 9.6, "Decision Tree": 4.5, "Random Forest": 96.0, "ExtraTrees": 104.0,
    "LightGBM": 78.0, "XGBoost": 84.0, "MLP (64-32)": 14.5,
}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def thr_metrics(y: np.ndarray, s: np.ndarray, tau: float) -> dict[str, float]:
    pred = s >= tau
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return {
        "f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "precision": prec,
        "recall": rec,
        "fpr": fp / max(1, fp + tn),
        "accuracy": (tp + tn) / max(1, len(y)),
    }


def free_metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= 0.01 + 1e-12
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "recall_at_1pct_fpr": float(np.max(tpr[ok])) if ok.any() else 0.0,
    }


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    if y.ndim != 1 or y.shape != s.shape or not s.size or not np.isfinite(s).all():
        raise ValueError("Expected aligned, nonempty labels and finite scores")
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + (ys.sum() - tp))
    # A score threshold includes the entire group of tied predictions.
    candidates = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
    i = int(candidates[np.argmax(f1[candidates])])
    return float(ss[i])


def rule_taus(s_val: np.ndarray, native: float | None) -> dict[str, float]:
    t = {
        "q99.5": float(np.quantile(s_val, 0.995)),
        "q99": float(np.quantile(s_val, 0.99)),
        "q99.9": float(np.quantile(s_val, 0.999)),
        "q99.5+0.75sd": float(np.quantile(s_val, 0.995) + 0.75 * np.std(s_val)),
    }
    if native is not None and np.isfinite(native):
        t["native"] = float(native)
    return t


# ---------------------------------------------------------------------------
# Unsupervised model zoo: each returns scores for [val, sel, test] and an optional native tau
# ---------------------------------------------------------------------------


def unsupervised_scores(
    x_fit: np.ndarray, x_val: np.ndarray, x_sel: np.ndarray, x_test: np.ndarray, df_val_for_fit: pd.DataFrame, seed: int, variant: int = 0
) -> dict[str, tuple[list[np.ndarray], float | None]]:
    ew = EWIDSDetector(nu=(3.,2.,5.)[variant], eig_floor=0.02, seed=seed, qat_int16=True).fit(x_fit, df_val_for_fit, COLS)
    zf, zv, zs, zt = (ew.scaler.transform(x) for x in (x_fit, x_val, x_sel, x_test))
    Z = [zv, zs, zt]
    out: dict[str, tuple[list[np.ndarray], float | None]] = {}
    out["EWIDS-16 QAT INT16"] = ([ew.raw_window_score(z, "int16") for z in Z], None)

    dae = train_denoising_autoencoder(zf, d_hidden=(16,12,24)[variant], d_bottleneck=8, epochs=180, lr=4e-3, seed=seed + 1000, qat_int16=False)

    def mse(z: np.ndarray) -> np.ndarray:
        h = np.maximum(0.0, z @ dae["W1"] + dae["b1"])
        h = np.maximum(0.0, h @ dae["W2"] + dae["b2"])
        h = np.maximum(0.0, h @ dae["W3"] + dae["b3"])
        return np.log1p(np.mean((h @ dae["W4"] + dae["b4"] - z) ** 2, axis=1))

    out["MSE-DAE"] = ([mse(z) for z in Z], None)

    pca = PCA(n_components=(8,4,12)[variant]).fit(zf)

    def pca_s(z: np.ndarray) -> np.ndarray:
        p = pca.transform(z)
        r = pca.inverse_transform(p)
        return np.log1p(np.sum(p**2 / np.maximum(pca.explained_variance_, 1e-3), axis=1)) + np.log1p(np.sum((z - r) ** 2, axis=1))

    out["PCA (T2+SPE)"] = ([pca_s(z) for z in Z], None)

    lw = (LedoitWolf,OAS,EmpiricalCovariance)[variant]().fit(zf)

    def maha(z: np.ndarray) -> np.ndarray:
        d = z - lw.location_
        return np.log1p(np.maximum(0.0, np.sum((d @ lw.precision_) * d, axis=1)))

    out["Gaussian Mahalanobis"] = ([maha(z) for z in Z], None)

    ifo = IsolationForest(n_estimators=(200,100,300)[variant], random_state=seed, n_jobs=1).fit(zf)
    out["Isolation Forest"] = ([-ifo.score_samples(z) for z in Z], float(-ifo.offset_))
    out["HBOS"] = ([hbos_score(zf, z,(24,12,48)[variant]) for z in Z], None)
    lof = LocalOutlierFactor(n_neighbors=(35,15,55)[variant], novelty=True, n_jobs=1).fit(zf)
    out["LOF"] = ([-lof.score_samples(z) for z in Z], float(-lof.offset_))
    oc = OneClassSVM(kernel="rbf", nu=0.02, gamma=("scale",.01,.1)[variant]).fit(zf)
    out["One-Class SVM"] = ([-oc.score_samples(z) for z in Z], float(-oc.offset_[0]) if np.ndim(oc.offset_) else float(-oc.offset_))
    out["ECOD"] = ([ecod_score(zf, z,(1.,.5,2.)[variant]) for z in Z], None)
    out["COPOD"] = ([copod_score(zf, z,(1.,.5,2.)[variant]) for z in Z], None)
    sv = deep_svdd_fit_and_score(zf, Z, seed=seed, epochs=(120, 60, 180)[variant])
    out["Deep SVDD"] = ([np.log1p(a) for a in sv], None)
    kt = kitnet_fit_and_score(zf, Z, seed=seed, epochs=(120, 60, 180)[variant])
    out["KitNET"] = ([np.log1p(a) for a in kt], None)
    gmm = GaussianMixture(n_components=(4,2,6)[variant], covariance_type="full", reg_covar=1e-2, random_state=seed).fit(zf)
    out["GMM (K=4)"] = ([-gmm.score_samples(z) for z in Z], None)
    nn = NearestNeighbors(n_neighbors=(15,5,35)[variant], n_jobs=1).fit(zf)
    out["kNN (DTE-NP)"] = ([np.log1p(np.mean(nn.kneighbors(z)[0] ** 2, axis=1)) for z in Z], None)
    vi = vime_fit_and_score(zf, Z, seed=seed, epochs=(150, 75, 225)[variant])
    out["VIME"] = ([np.log1p(a) for a in vi], None)
    out["MCM"] = (list(mcm_fit_and_score(zf, Z, seed=seed, epochs=(160, 80, 240)[variant])), None)
    return out


def sup_builders(seed: int) -> list[tuple[str, Callable[[], object]]]:
    return [
        ("Decision Tree", lambda: DecisionTreeClassifier(max_depth=10, random_state=seed)),
        ("Random Forest", lambda: RandomForestClassifier(n_estimators=200, max_depth=14, random_state=seed, n_jobs=1)),
        ("ExtraTrees", lambda: ExtraTreesClassifier(n_estimators=200, max_depth=14, random_state=seed, n_jobs=1)),
        ("LightGBM", lambda: lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=1)),
        ("XGBoost", lambda: xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05, eval_metric="logloss", random_state=seed, n_jobs=1)),
        ("MLP (64-32)", lambda: MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=250, random_state=seed)),
    ]


# ---------------------------------------------------------------------------
# Row helpers
# ---------------------------------------------------------------------------


def unsup_rows(
    run: dict[str, object], name: str, scores: list[np.ndarray], native: float | None,
    y_sel: np.ndarray, y_test: np.ndarray,
) -> list[dict[str, object]]:
    s_val, s_sel, s_test = scores
    taus = rule_taus(s_val, native)
    sel_f1 = {r: thr_metrics(y_sel, s_sel, t)["f1"] for r, t in taus.items()}
    chosen = max(sel_f1, key=lambda r: (sel_f1[r], -RULES.index(r)))
    taus_all = dict(taus)
    taus_all["selected:" + chosen] = taus[chosen]
    taus_all["best-F1 on selection set"] = best_f1_threshold(y_sel, s_sel)
    base = {**run, "model": name, "paradigm": "unsupervised", "flash_kb": FLASH_KB[name]}
    rows = []
    fm_sel, fm_test = free_metrics(y_sel, s_sel), free_metrics(y_test, s_test)
    for rule, tau in taus_all.items():
        for split, y, s, fm in (("selection", y_sel, s_sel, fm_sel), ("test", y_test, s_test, fm_test)):
            rows.append({**base, "rule": rule.split(":")[0] if rule.startswith("selected") else rule,
                         "selected_rule": chosen if rule.startswith("selected") else "", "split": split, "tau": tau,
                         **thr_metrics(y, s, tau), **fm})
    return rows


def sup_row(run: dict[str, object], name: str, setting: str, y: np.ndarray, p: np.ndarray) -> dict[str, object]:
    return {**run, "model": name, "paradigm": f"supervised ({setting})", "flash_kb": FLASH_KB[name],
            "rule": "p>=0.5", "selected_rule": "", "split": "test", "tau": 0.5, **thr_metrics(y, p, 0.5), **free_metrics(y, p)}


# ---------------------------------------------------------------------------
# Jobs (process pool)
# ---------------------------------------------------------------------------

_G: dict[str, object] = {}


def _init(data_dir: str) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    import warnings

    warnings.filterwarnings("ignore")
    df_tn, df_dev, df_test, _ = load_frames(EwidsPaths.resolve(data_dir=Path(data_dir)))
    _G.update(df_tn=df_tn, df_dev=df_dev, df_test=df_test, chrono=chronological_split(df_tn), folds=purged_block_folds(df_tn, 5))


def _filter(df: pd.DataFrame, s: np.ndarray) -> np.ndarray:
    return causal_spike_filter(df, s)


def job(spec: tuple[str, int, int, int]) -> list[dict[str, object]]:
    protocol, run_id, seed, fold = spec
    df_tn, df_dev, df_test = _G["df_tn"], _G["df_dev"], _G["df_test"]  # type: ignore[misc]
    run = {"protocol": protocol, "run_id": run_id, "seed": seed, "fold": fold}
    rows: list[dict[str, object]] = []

    if protocol in ("A_chrono", "B_purged_kfold"):
        df_fit, df_val = _G["chrono"] if protocol == "A_chrono" else _G["folds"][fold]  # type: ignore[index]
        y_sel = df_dev["is_attack"].to_numpy(dtype=int)
        y_test = df_test["is_attack"].to_numpy(dtype=int)
        zoo = unsupervised_scores(df_fit[COLS].to_numpy(), df_val[COLS].to_numpy(), df_dev[COLS].to_numpy(),
                                  df_test[COLS].to_numpy(), df_val, seed)
        for name, (sc, native) in zoo.items():
            filt = [_filter(df_val, sc[0]), _filter(df_dev, sc[1]), _filter(df_test, sc[2])]
            rows += unsup_rows(run, name, filt, native, y_sel, y_test)

        if protocol in ("A_chrono", "B_purged_kfold"):
            ew = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=seed, qat_int16=True).fit(df_fit[COLS].to_numpy(), df_val, COLS)
            z_fit = ew.scaler.transform(df_fit[COLS].to_numpy())
            z_dev = ew.scaler.transform(df_dev[COLS].to_numpy())
            z_test = ew.scaler.transform(df_test[COLS].to_numpy())
            y_dev = y_sel
            scen_dev = df_dev["Scenario"].to_numpy()
            scen_test = df_test["Scenario"].to_numpy()
            early_idx, future_idx = [], []
            for sc in AWID3_SCENARIOS:
                ad = df_dev[(df_dev["Scenario"] == sc) & (df_dev["is_attack"] == 1)]
                cut = int(ad["seq_idx"].min() + 0.45 * (ad["seq_idx"].max() - ad["seq_idx"].min()))
                early_idx += ad[ad["seq_idx"] <= cut].index.tolist()
                tv = df_test[df_test["Scenario"] == sc]
                future_idx += tv[(tv["is_attack"] == 0) | (tv["seq_idx"] > cut + 60)].index.tolist()
            z_tr_ch = np.vstack([z_fit, z_dev[early_idx]])
            y_tr_ch = np.concatenate([np.zeros(len(z_fit), dtype=int), np.ones(len(early_idx), dtype=int)])
            for name, build in sup_builders(seed):
                clf = build(); clf.fit(z_dev, y_dev)
                p_seen = _filter(df_test, clf.predict_proba(z_test)[:, 1])
                rows.append(sup_row(run, name, "seen attacks", y_test, p_seen))
                p = np.zeros(len(z_test))
                for targets, excl in FAMILY_HOLDOUT.items():
                    tr = ~np.isin(scen_dev, excl)
                    c = build(); c.fit(z_dev[tr], y_dev[tr])
                    te = np.isin(scen_test, list(targets))
                    p[te] = c.predict_proba(z_test[te])[:, 1]
                rows.append(sup_row(run, name, "family LOASO", y_test, _filter(df_test, p)))
                p1 = np.zeros(len(z_test))
                for sc in AWID3_SCENARIOS:
                    tr = scen_dev != sc
                    c = build(); c.fit(z_dev[tr], y_dev[tr])
                    te = scen_test == sc
                    p1[te] = c.predict_proba(z_test[te])[:, 1]
                rows.append(sup_row(run, name, "single-scenario LOASO", y_test, _filter(df_test, p1)))
                c = build(); c.fit(z_tr_ch, y_tr_ch)
                p_future = _filter(df_test.iloc[future_idx].reset_index(drop=True),
                                   c.predict_proba(z_test[future_idx])[:, 1])
                rows.append(sup_row(run, name, "chronological early attacks", y_test[future_idx], p_future))
        return rows

    # Protocol R: random stratified 80/20 of pooled windows (leaky reference)
    pool = pd.concat([df_tn, df_dev], ignore_index=True)
    key = pool["Scenario"].astype(str) + "_" + pool["is_attack"].astype(str)
    idx = np.arange(len(pool))
    tr_idx, te_idx = train_test_split(idx, test_size=0.20, stratify=key, random_state=seed)
    tr_idx, sel_idx = train_test_split(tr_idx, test_size=0.15, stratify=key.iloc[tr_idx], random_state=seed + 1)
    tr, sel, te = pool.iloc[tr_idx].reset_index(drop=True), pool.iloc[sel_idx].reset_index(drop=True), pool.iloc[te_idx].reset_index(drop=True)
    tr_norm = tr[tr["is_attack"] == 0].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_fit = int(0.85 * len(tr_norm))
    fit, val = tr_norm.iloc[:n_fit].reset_index(drop=True), tr_norm.iloc[n_fit:].reset_index(drop=True)
    y_sel, y_test = sel["is_attack"].to_numpy(dtype=int), te["is_attack"].to_numpy(dtype=int)
    zoo = unsupervised_scores(fit[COLS].to_numpy(), val[COLS].to_numpy(), sel[COLS].to_numpy(), te[COLS].to_numpy(), val, seed)
    for name, (sc, native) in zoo.items():
        rows += unsup_rows(run, name, sc, native, y_sel, y_test)
    ew = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=seed, qat_int16=True).fit(fit[COLS].to_numpy(), val, COLS)
    z_tr = ew.scaler.transform(tr[COLS].to_numpy())
    z_te = ew.scaler.transform(te[COLS].to_numpy())
    y_tr = tr["is_attack"].to_numpy(dtype=int)
    for name, build in sup_builders(seed):
        clf = build(); clf.fit(z_tr, y_tr)
        rows.append(sup_row(run, name, "random split", y_test, clf.predict_proba(z_te)[:, 1]))
    return rows


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["protocol", "paradigm", "model", "rule", "split"]
    out = []
    for kv, g in df.groupby(keys, sort=False):
        row = dict(zip(keys, kv))
        row["n_runs"] = g["run_id"].nunique()
        row["flash_kb"] = g["flash_kb"].iloc[0]
        if (g["selected_rule"] != "").any():
            row["selected_rules"] = ";".join(f"{k}:{v}" for k, v in g["selected_rule"].value_counts().items())
        for m in ("f1", "precision", "recall", "fpr", "accuracy", "pr_auc", "roc_auc", "recall_at_1pct_fpr"):
            mean, sd, lo, hi = t_interval(g[m].to_numpy(dtype=float))
            row[f"{m}_mean"], row[f"{m}_std"], row[f"{m}_ci_lo"], row[f"{m}_ci_hi"] = mean, sd, lo, hi
        out.append(row)
    return pd.DataFrame(out)


def paired_vs_ewids(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    test = df[df["split"] == "test"]
    for proto, gp in test.groupby("protocol", sort=False):
        for rule in ("selected", "best-F1 on selection set", "q99.5"):
            e = gp[(gp["model"] == "EWIDS-16 QAT INT16") & (gp["rule"] == rule)].set_index("run_id")
            if e.empty:
                continue
            for model, gm in gp[(gp["rule"] == rule) | (gp["paradigm"].str.startswith("supervised"))].groupby(["model", "paradigm"], sort=False):
                if model[0] == "EWIDS-16 QAT INT16":
                    continue
                gm = gm.drop_duplicates("run_id").set_index("run_id")
                common = e.index.intersection(gm.index)
                if len(common) < 2:
                    continue
                row = {"protocol": proto, "ewids_rule": rule, "model": model[0], "paradigm": model[1], "n_runs": len(common)}
                for m in ("pr_auc", "roc_auc", "recall_at_1pct_fpr", "f1"):
                    d = e.loc[common, m].to_numpy(float) - gm.loc[common, m].to_numpy(float)
                    mean, _, lo, hi = t_interval(d)
                    nz = d[np.abs(d) > 1e-12]
                    row[f"d_{m}_mean"], row[f"d_{m}_ci_lo"], row[f"d_{m}_ci_hi"] = mean, lo, hi
                    row[f"ewids_wins_{m}"] = int(np.sum(d > 1e-12))
                    row[f"p_{m}"] = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 5 else 1.0
                out.append(row)
    return pd.DataFrame(out)


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="EWIDS-16 full benchmark with per-model thresholds.")
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--cv-seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--protocols", type=str, default="A,B,R")
    args = ap.parse_args(argv)

    paths = EwidsPaths.resolve(data_dir=args.data_dir,
                              results_dir=args.results_dir or new_results_dir("fullbench"))
    out = paths.results_dir / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("ewids.fullbench")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    for h in (logging.FileHandler(out / "fullbench.log", mode="w", encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)

    protos = set(args.protocols.split(","))
    jobs: list[tuple[str, int, int, int]] = []
    if "A" in protos:
        jobs += [("A_chrono", s, s, -1) for s in range(args.n_seeds)]
    if "B" in protos:
        jobs += [("B_purged_kfold", f * args.cv_seeds + s, s, f) for f in range(5) for s in range(args.cv_seeds)]
    if "R" in protos:
        jobs += [("R_random_80_20", s, s, -1) for s in range(args.n_seeds)]

    t0 = time.perf_counter()
    rows: list[dict[str, object]] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(str(paths.data_dir),)) as ex:
        for i, r in enumerate(ex.map(job, jobs), start=1):
            rows += r
            log.info("%d/%d jobs | %.0fs", i, len(jobs), time.perf_counter() - t0)

    df = pd.DataFrame(rows)
    df.to_csv(out / "fullbench_runs_long.csv", index=False)
    summarize(df).to_csv(out / "fullbench_summary.csv", index=False)
    paired_vs_ewids(df).to_csv(out / "fullbench_paired_vs_ewids.csv", index=False)
    meta = {"jobs": len(jobs), "rows": len(df), "elapsed_s": round(time.perf_counter() - t0, 1)}
    (out / "fullbench_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("Done %s", meta)


if __name__ == "__main__":
    main()
