"""Frozen numerical portability check. Never use the output to adjust thresholds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from ewids.config import EwidsPaths
from ewids.fullbench import COLS, sup_builders
from ewids.model import EWIDSDetector, causal_spike_filter
from ewids.robustness import chronological_split, load_frames
from matched_kernels import other_kernels, supervised
from profile_devices import ablations, branch_filters, kernels
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, f1_score


def compare(key, val, test, normal, ref, got, is_supervised=False, already_filtered=False):
    def apply(df, arr):
        return arr if already_filtered else causal_spike_filter(df, arr)

    if is_supervised:
        tau = 0.5
    else:
        v = apply(val, normal)
        tau = np.quantile(v, 0.995) + 0.75 * np.std(v)
    y = test.is_attack.to_numpy()
    a, b = apply(test, ref), apply(test, got)
    return {
        "model": key,
        "supervised": is_supervised,
        "tau": tau,
        "ap_cpu": average_precision_score(y, a),
        "ap_gpu": average_precision_score(y, b),
        "f1_cpu": f1_score(y, a >= tau),
        "f1_gpu": f1_score(y, b >= tau),
        "max_error": np.max(abs(ref - got)),
        "mismatches": np.count_nonzero((a >= tau) != (b >= tau)),
        "ok": np.allclose(got, ref, rtol=1e-5, atol=1e-5) and np.array_equal(a >= tau, b >= tau),
    }


def run(data):
    import cupy as cp

    train, dev, test, _ = load_frames(EwidsPaths.resolve(data_dir=data))
    fit, val = chronological_split(train)
    dev, test = [d.sort_values(["Scenario", "seq_idx"]).reset_index(drop=True) for d in [dev, test]]
    model = EWIDSDetector(nu=3.0, eig_floor=0.02, seed=42, qat_int16=True).fit(
        fit[COLS].to_numpy(), val, COLS
    )
    model.mu_z_ = model.mu_z_.astype(np.float32)
    z, v, d, x = [model.scaler.transform(q[COLS].to_numpy()) for q in (fit, val, dev, test)]
    v, d, x = [a.astype(np.float32) for a in (v, d, x)]
    lw, pca = LedoitWolf().fit(z), PCA(n_components=8).fit(z)
    host = dict(kernels(model, lw, pca, np))
    for key, fn in kernels(model, lw, pca, cp):
        yield compare(key, val, test, host[key](v), host[key](x), cp.asnumpy(fn(cp.asarray(x))))
    for key, cpu, gpu in other_kernels(z, cp):
        yield compare(
            key,
            val,
            test,
            cpu(v.astype(float)),
            cpu(x.astype(float)),
            cp.asnumpy(gpu(cp.asarray(x, dtype=float))),
        )
    for key, builder in sup_builders(42):
        clf = builder().fit(d.astype(float), dev.is_attack.to_numpy())
        cpu = clf.predict_proba(x.astype(float))[:, 1]
        gpu = cp.asnumpy(supervised(clf, key, cp)(cp.asarray(x, dtype=float)))
        yield compare(key, val, test, None, cpu, gpu, True)
    for (key, a, h), (name, b, g), (name2, c, vfn) in zip(
        ablations(fit, val, test, np),
        ablations(fit, val, test, cp),
        ablations(fit, val, val, np),
        strict=True,
    ):
        if key != name or key != name2:
            raise ValueError("Ablation order changed")
        yield compare(key, val, test, vfn(c), h(a), cp.asnumpy(g(b)))
    cpu_model = model
    import copy

    gpu_model = copy.copy(model)
    for k, arr in vars(model).items():
        if isinstance(arr, np.ndarray):
            setattr(gpu_model, k, cp.asarray(arr))
    norm = dict(branch_filters(val, np, cpu_model))
    ht = dict(branch_filters(test, np, cpu_model))
    for key, g in branch_filters(test, cp, gpu_model):
        yield compare(
            key, val, test, norm[key](v), ht[key](x), cp.asnumpy(g(cp.asarray(x))), already_filtered=True
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    out = pd.DataFrame(run(args.data))
    out.to_csv(args.output, index=False)
    print(out[~out.ok].to_string(index=False))
    print(len(out), "variants,", out.mismatches.sum(), "decision differences")
