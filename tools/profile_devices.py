import argparse
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ewids.features import load_window_parquet
from ewids.fullbench import COLS, sup_builders
from ewids.model import EWIDSDetector, causal_spike_filter
from ewids.robustness import chronological_split
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score


def measure(fn, x, synchronize):
    for _ in range(2):
        fn(x)
    times = []
    for _ in range(7):
        synchronize()
        start = time.perf_counter_ns()
        score = fn(x)
        synchronize()
        times.append((time.perf_counter_ns() - start) / 1000)
    return score, float(np.median(times))


def kernels(model, lw, pca, xp):
    m = copy.copy(model)
    for key, value in vars(model).items():
        if isinstance(value, np.ndarray):
            setattr(m, key, xp.asarray(value))
    m.dae_ = {k: xp.asarray(v) for k, v in model.dae_.items()}
    center, prec = xp.asarray(lw.location_), xp.asarray(lw.precision_)
    mu, comp, var = map(xp.asarray, (pca.mean_, pca.components_, pca.explained_variance_))

    def maha(x):
        d = x - center
        return xp.log1p(xp.maximum(0.0, xp.sum((d @ prec) * d, axis=1)))

    def principal(x):
        t = (x - mu) @ comp.T
        return xp.log1p(xp.sum(t**2 / xp.maximum(var, 1e-3), axis=1)) + xp.log1p(
            xp.sum((x - (t @ comp + mu)) ** 2, axis=1)
        )

    def energy(x):
        y = (x - m.mu_z_) @ m.whiten_mat_.T
        return xp.sum(xp.log1p(y * y / m.nu), axis=1)

    def recon(x):
        y = x
        for i in range(1, 5):
            y = y @ m.dae_[f"W{i}"] + m.dae_[f"b{i}"]
            if i < 4:
                y = xp.maximum(0.0, y)
        return xp.sum(xp.log1p((x - y) ** 2 / m.nu), axis=1)

    yield "Gaussian Mahalanobis", maha
    yield "PCA (T2+SPE)", principal
    yield "FP energy only", energy
    yield "FP reconstruction only", recon
    for mode in ("fp32", "int16", "int8", "int8_per_channel"):
        yield mode, lambda x, mode=mode: m.raw_window_score(x, mode)


def ablations(fit, val, dev, xp):
    from ewids.robustness import DSP_ABLATION_SPECS

    for name, cols in DSP_ABLATION_SPECS:
        m = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=42, qat_int16=False).fit(
            fit[cols].to_numpy(), val, cols
        )
        m.mu_z_ = m.mu_z_.astype(np.float32)
        if xp is not np:
            for key, value in vars(m).items():
                if isinstance(value, np.ndarray):
                    setattr(m, key, xp.asarray(value))
            m.dae_ = {k: xp.asarray(v) for k, v in m.dae_.items()}
        x = xp.asarray(m.scaler.transform(dev[cols].to_numpy()).astype(np.float32))
        yield name, x, lambda a, m=m: m.raw_window_score(a, "fp32")
        if cols == COLS:
            yield "PTQ INT16", x, lambda a, m=m: m.raw_window_score(a, "int16")


def branch_filters(dev, xp, m):
    continuous = (dev.Scenario.eq(dev.Scenario.shift(1)) & dev.seq_idx.diff().eq(1)).to_numpy()
    prev = xp.asarray(continuous)
    prev2 = xp.asarray(continuous & np.roll(continuous, 1))

    def predict(a, kind):
        v = m.raw_window_score(a, "int16")
        if kind == 0:
            return v
        p = xp.roll(v, 1)
        if kind == 2:
            return xp.where(prev[: len(v)], 0.75 * v + 0.25 * xp.minimum(p, v), v)
        q = xp.roll(v, 2)
        middle = xp.maximum(xp.minimum(v, p), xp.minimum(xp.maximum(v, p), q))
        return xp.where(prev2[: len(v)], middle, xp.where(prev[: len(v)], 0.5 * (p + v), v))

    for i, name in enumerate(["QAT no filter", "QAT median3", "QAT asymmetric"]):
        yield name, lambda a, i=i: predict(a, i)


def main():
    import cupy as cp

    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train = load_window_parquet(args.data / "awid3_train_normal_32f.parquet")
    dev = (
        load_window_parquet(args.data / "awid3_sandbox_dev_32f.parquet")
        .sort_values(["Scenario", "seq_idx"])
        .reset_index(drop=True)
    )
    fit, val = chronological_split(train)
    model = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=42, qat_int16=True).fit(
        fit[COLS].to_numpy(), val, COLS
    )
    z, x = [model.scaler.transform(d[COLS].to_numpy()) for d in (fit, dev)]
    x = x.astype(np.float32)
    model.mu_z_ = model.mu_z_.astype(np.float32)
    y = dev.is_attack.to_numpy()
    lw, pca = LedoitWolf().fit(z), PCA(n_components=8).fit(z)
    results = []
    for xp, sync in [(np, lambda: None), (cp, cp.cuda.Stream.null.synchronize)]:
        a = xp.asarray(x)
        for key, fn in kernels(model, lw, pca, xp):
            ref = dict(kernels(model, lw, pca, np))[key](x)
            got = cp.asnumpy(fn(a))
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)
            scores = causal_spike_filter(dev, got)
            for batch in [1, len(a)]:
                _, us = measure(fn, a[:batch], sync)
                results.append(
                    {
                        "backend": xp.__name__,
                        "model": key,
                        "batch": batch,
                        "us": us,
                        "us_per_row": us / batch,
                        "dev_ap": average_precision_score(y, scores),
                        "max_error": np.max(abs(ref - got)),
                    }
                )
            print(results[-1], flush=True)
            pd.DataFrame(results).to_csv(args.output, index=False)

    from matched_kernels import other_kernels, supervised

    x = x.astype(np.float64)

    def pairs():
        for name, cpu, gpu in other_kernels(z, cp):
            yield name, cpu, gpu, False
        for name, builder in sup_builders(42):
            clf = builder().fit(x, y)
            yield name, lambda a, clf=clf: clf.predict_proba(a)[:, 1], supervised(clf, name, cp), True

    for name, cpu, gpu, fitted_dev in pairs():
        ref = cpu(x)
        ax = cp.asarray(x)
        got = cp.asnumpy(gpu(ax))
        err = float(np.max(np.abs(got - ref)))
        print(name, err, flush=True)
        if not np.allclose(ref, got, rtol=1e-5, atol=1e-5):
            results.append({"backend": "failed parity", "model": name, "max_error": err})
            continue
        for backend, fn, a, sync, score in [
            ("numpy", cpu, x, lambda: None, ref),
            ("cupy", gpu, ax, cp.cuda.Stream.null.synchronize, got),
        ]:
            for batch in (1, len(x)):
                _, us = measure(fn, a[:batch], sync)
                results.append(
                    {
                        "backend": backend,
                        "model": name,
                        "batch": batch,
                        "us": us,
                        "us_per_row": us / batch,
                        "max_error": err,
                        "dev_ap": None
                        if fitted_dev
                        else average_precision_score(y, causal_spike_filter(dev, score)),
                    }
                )
        pd.DataFrame(results).to_csv(args.output, index=False)
    pd.DataFrame(results).to_csv(args.output, index=False)

    x = x.astype(np.float32)
    # Score the order-sensitive temporal filters over a complete timeline.
    # The one-row case represents a fresh sequence with no prior observation.
    refs = {}
    for xp, sync in [(np, lambda: None), (cp, cp.cuda.Stream.null.synchronize)]:

        def variants(xp=xp):
            yield from ablations(fit, val, dev, xp)
            replica = copy.copy(model)
            for k, v in vars(model).items():
                if isinstance(v, np.ndarray):
                    setattr(replica, k, xp.asarray(v))
            for key, fn in branch_filters(dev, xp, replica):
                yield key, xp.asarray(x), fn

        for key, a, fn in variants():
            observed = cp.asnumpy(fn(a))
            if xp is np:
                refs[key] = observed
            np.testing.assert_allclose(observed, refs[key], rtol=1e-5, atol=1e-5)
            for batch in (1, len(a)):
                _, us = measure(fn, a[:batch], sync)
                filtered = observed if key.startswith("QAT ") else causal_spike_filter(dev, observed)
                results.append(
                    {
                        "backend": xp.__name__,
                        "model": key,
                        "batch": batch,
                        "us": us,
                        "us_per_row": us / batch,
                        "max_error": np.max(abs(observed - refs[key])),
                        "dev_ap": average_precision_score(y, filtered),
                    }
                )
        pd.DataFrame(results).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
