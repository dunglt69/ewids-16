"""Time one frozen Dev-selected representative per algorithm, seed 42."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ewids.features import load_window_parquet
from ewids.fullbench import COLS, sup_builders
from ewids.model import EWIDSDetector
from ewids.robustness import chronological_split
from ewids.tuned import supervised_variants
from matched_kernels import other_kernels, supervised
from profile_devices import kernels, measure
from sklearn.covariance import OAS, EmpiricalCovariance, LedoitWolf
from sklearn.decomposition import PCA


def candidates(path):
    runs = pd.read_csv(path, usecols=["protocol", "model", "seed", "dev_ap0", "dev_ap1", "dev_ap2"])
    a = runs.query("protocol=='A_chrono'")
    if len(a) != 440 or not a.groupby("model").seed.nunique().eq(20).all():
        raise ValueError("Incomplete selection set")
    scores = a.groupby("model")[["dev_ap0", "dev_ap1", "dev_ap2"]].mean()
    return {key: int(np.argmax(row)) for key, row in scores.iterrows()}


def methods(fit, val, dev, selection, cp):
    idx = selection["EWIDS-16 QAT INT16"]
    ew = EWIDSDetector(nu=(3.0, 2.0, 5.0)[idx], eig_floor=0.02, seed=42, qat_int16=True).fit(
        fit[COLS].to_numpy(), val, COLS
    )
    ew.mu_z_ = ew.mu_z_.astype(np.float32)
    z = ew.scaler.transform(fit[COLS].to_numpy())
    x = ew.scaler.transform(dev[COLS].to_numpy()).astype(np.float32)
    lw = (LedoitWolf, OAS, EmpiricalCovariance)[selection["Gaussian Mahalanobis"]]().fit(z)
    pca = PCA(n_components=(8, 4, 12)[selection["PCA (T2+SPE)"]]).fit(z)
    a, b = [dict(kernels(ew, lw, pca, xp)) for xp in [np, cp]]
    for key in ["Gaussian Mahalanobis", "PCA (T2+SPE)", "int16"]:
        yield ("EWIDS-16 QAT INT16" if key == "int16" else key), x, a[key], b[key]
    x = x.astype(float)
    for key, cpu, gpu in other_kernels(z, cp, selection):
        yield key, x, cpu, gpu
    for j, (key, build) in enumerate(sup_builders(42)):
        clf = build().set_params(**supervised_variants(selection[key])[j]).fit(x, dev.is_attack.to_numpy())
        yield key, x, lambda a, clf=clf: clf.predict_proba(a)[:, 1], supervised(clf, key, cp)


def main():
    import cupy as cp

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("selection", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    selected = candidates(args.selection)
    fit, val = chronological_split(load_window_parquet(args.data / "awid3_train_normal_32f.parquet"))
    dev = (
        load_window_parquet(args.data / "awid3_sandbox_dev_32f.parquet")
        .sort_values(["Scenario", "seq_idx"])
        .reset_index(drop=True)
    )
    rows = []
    for key, x, cpu, gpu in methods(fit, val, dev, selected, cp):
        gx = cp.asarray(x)
        a, b = cpu(x), cp.asnumpy(gpu(gx))
        err = np.max(abs(a - b))
        print(key, err, flush=True)
        if not np.allclose(a, b, rtol=1e-5, atol=1e-5):
            rows.append(
                {"model": key, "candidate": selected[key], "max_error": err, "status": "parity failed"}
            )
            continue
        for n in (1, len(x)):
            _, cpu_us = measure(cpu, x[:n], lambda: None)
            _, gpu_us = measure(gpu, gx[:n], cp.cuda.Stream.null.synchronize)
            rows.append(
                {
                    "model": key,
                    "candidate": selected[key],
                    "max_error": err,
                    "batch": n,
                    "cpu_us_per_row": cpu_us / n,
                    "gpu_us_per_row": gpu_us / n,
                    "status": "ok",
                }
            )
    pd.DataFrame(rows).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
