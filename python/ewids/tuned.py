"""Equal-budget exploratory model selection. See results/robustness/TUNING.md."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ewids import fullbench as fb
from ewids.model import RobustNormalScaler


def supervised_variants(index):
    return [
        {"max_depth": (10, 5, 15)[index]},
        {"max_depth": (14, 7, None)[index]},
        {"max_depth": (14, 7, None)[index]},
        {"num_leaves": (31, 15, 63)[index]},
        {"max_depth": (6, 3, 9)[index]},
        {"hidden_layer_sizes": ((64, 32), (32, 16), (96, 48))[index]},
    ]


def blocked_dev(dev):
    order = dev.groupby("Scenario").cumcount()
    cut = (dev.groupby("Scenario").seq_idx.transform("size") * 0.60).astype(int)
    return (order < cut - 60).to_numpy(), (order >= cut).to_numpy()


def job(spec):
    import warnings

    warnings.resetwarnings()
    warnings.simplefilter("once")
    protocol, run, seed, fold = spec
    fit, val = fb._G["chrono"] if fold < 0 else fb._G["folds"][fold]
    dev = fb._G["df_dev"].sort_values(["Scenario", "seq_idx"]).reset_index(drop=True)
    test = fb._G["df_test"].sort_values(["Scenario", "seq_idx"]).reset_index(drop=True)
    early, late = blocked_dev(dev)
    xd, xt = dev[fb.COLS].to_numpy(), test[fb.COLS].to_numpy()
    xf, xv = fit[fb.COLS].to_numpy(), val[fb.COLS].to_numpy()
    y, yt = dev.is_attack.to_numpy(), test.is_attack.to_numpy()
    candidates = {}
    for idx in range(3):
        for name, (scores, _) in fb.unsupervised_scores(xf, xv, xd, xt, val, seed, idx).items():
            candidates.setdefault(name, []).append((fb._filter(dev, scores[1]), scores[2]))
    scaler = RobustNormalScaler().fit(xf)
    zd, zt = scaler.transform(xd), scaler.transform(xt)
    rows = []

    def record(name, scores, labels, predict, group):
        ap = [average_precision_score(labels, p) for p in scores]
        selected = int(np.argmax(ap))
        tau = fb.best_f1_threshold(labels, scores[selected])
        final = fb._filter(test, predict(selected))
        rows.append(
            dict(
                protocol=protocol,
                run=run,
                seed=seed,
                fold=fold,
                model=name,
                group=group,
                dev_ap0=ap[0],
                dev_ap1=ap[1],
                dev_ap2=ap[2],
                candidate=selected,
                tau=tau,
                **fb.free_metrics(yt, final),
                **fb.thr_metrics(yt, final, tau),
            )
        )

    for name, variants in candidates.items():
        record(name, [v[0] for v in variants], y, lambda i, variants=variants: variants[i][1], "unsupervised")
    for j, (name, build) in enumerate(fb.sup_builders(seed)):

        def predict(idx, train, query, build=build, j=j):
            clf = build().set_params(**supervised_variants(idx)[j])
            return clf.fit(zd[train], y[train]).predict_proba(query)[:, 1]

        pred = [fb._filter(dev[late], predict(i, early, zd[late])) for i in range(3)]
        record(name, pred, y[late], lambda i: predict(i, slice(None), zt), "supervised")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    specs = [("A_chrono", s, s, -1) for s in range(20)]
    specs.extend(("B_purged_kfold", 4 * f + s, s, f) for f in range(5) for s in range(4))
    with ProcessPoolExecutor(args.workers, initializer=fb._init, initargs=(str(args.data),)) as pool:
        for i, rows in enumerate(pool.map(job, specs)):
            if len(rows) != 22:
                raise ValueError("Missing comparator")
            pd.DataFrame(rows).to_csv(args.out, mode="x" if i == 0 else "a", header=i == 0, index=False)
            print(i + 1, "of", len(specs), flush=True)


if __name__ == "__main__":
    main()
