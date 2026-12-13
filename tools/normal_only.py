"""Normal-only threshold lock and evaluation. See results/robustness/PROTOCOL.md."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from ewids.benchmark import compute_sha256
from ewids.config import EXPECTED_VAULT_SHA256
from ewids.features import load_window_parquet
from ewids.fullbench import COLS, free_metrics, thr_metrics, unsupervised_scores
from ewids.model import EWIDSDetector, causal_spike_filter, train_denoising_autoencoder
from ewids.robustness import chronological_split, purged_block_folds
from threadpoolctl import threadpool_limits

TRAIN = "awid3_train_normal_32f.parquet"
DEV = "awid3_sandbox_dev_32f.parquet"
TEST = "awid3_quarantined_vault_UNTOUCHED.parquet"
BASE = "EWIDS-16 QAT INT16"
ORIGINAL = "EWIDS-16 original rule"


def cutoff(normal):
    """Lowest float64 tau satisfying count(score >= tau) <= floor(n/100)."""
    normal = np.asarray(normal, dtype=np.float64)
    if normal.ndim != 1 or not normal.size or not np.all(np.isfinite(normal)):
        raise ValueError("Need nonempty, finite calibration scores")
    index = normal.size - 1 - normal.size // 100
    value = np.partition(normal, index)[index]
    tau = float(np.nextafter(value, np.inf))
    if not np.isfinite(tau):
        raise ValueError("No finite cutoff")
    return tau


def timeline(df):
    return df.sort_values(["Scenario", "seq_idx"]).reset_index(drop=True)


def smooth(df, scores, width):
    s = causal_spike_filter(df, scores)
    if width == 1:
        return s
    boundary = df.Scenario.ne(df.Scenario.shift()) | df.seq_idx.diff().ne(1)
    rolling = (
        pd.Series(s)
        .groupby(boundary.cumsum())
        .transform(lambda x: x.rolling(width, min_periods=1).mean())
    )
    return (s + rolling.to_numpy()) * 0.5


def raw_models(fit, val, queries, seed):
    """Evaluation matrices contain features alone. The lock stage has no queries."""
    x, v = fit[COLS].to_numpy(), val[COLS].to_numpy()
    # Existing baseline API accepts two query matrices. During calibration only
    # use training-derived probes in those positions and ignore both outputs.
    a, b = queries if queries else (v[:2], v[:2])
    zoo = unsupervised_scores(x, v, a, b, val, seed)
    result = {k: scores[: 1 + len(queries)] for k, (scores, _) in zoo.items()}
    m = EWIDSDetector(seed=seed).fit(x, val, COLS)
    zfit = m.scaler.transform(x)
    inputs = [m.scaler.transform(arr) for arr in [v, *queries]]
    result["EWIDS FP32"] = [m.raw_window_score(z, "fp32") for z in inputs]
    components = [result["EWIDS FP32"]]
    for width, offset in ((32, 2000), (64, 3000)):
        m.dae_ = train_denoising_autoencoder(
            zfit, d_hidden=width, d_bottleneck=8, seed=seed + offset, qat_int16=True
        )
        recon = m._branches_fp32(zfit)[1]
        m.recon_med_ = np.median(recon)
        m.recon_scale_ = max(
            1.4826 * np.median(abs(recon - m.recon_med_)), np.std(recon), 1e-3
        )
        scores = [m.raw_window_score(z, "fp32") for z in inputs]
        result[f"EWIDS H{width}"] = scores
        components.append(scores)
    result["EWIDS ensemble"] = [
        np.mean(s, axis=0) for s in zip(*components, strict=True)
    ]
    return result


def score_job(spec):
    folder, proto, seed, fold, locked = spec
    with threadpool_limits(limits=1):
        normal = load_window_parquet(folder / TRAIN)
        if normal.is_attack.any() or not normal.Label.eq("Normal").all():
            raise ValueError(
                "Only normal windows are allowed for fitting and calibration"
            )
        fit, val = (
            chronological_split(normal)
            if fold < 0
            else purged_block_folds(normal)[fold]
        )
        val = timeline(val)
        frames = (
            []
            if locked is None
            else [timeline(load_window_parquet(folder / f)) for f in (DEV, TEST)]
        )
        zoo = raw_models(fit, val, [f[COLS].to_numpy() for f in frames], seed)
        rows, scored = [], {}
        for key, raw in zoo.items():
            for width in (
                (1, 4)
                if key
                in (BASE, "EWIDS FP32", "EWIDS H32", "EWIDS H64", "EWIDS ensemble")
                else (1,)
            ):
                name = key if width == 1 else key + " history4"
                s = smooth(val, raw[0], width)
                auto = cutoff(s)
                options = [(name, auto)]
                if name == BASE:
                    options.append(
                        (ORIGINAL, float(np.quantile(s, 0.995) + 0.75 * np.std(s)))
                    )
                for label, tau in options:
                    row = {
                        "protocol": proto,
                        "seed": seed,
                        "fold": fold,
                        "model": label,
                        "tau": tau,
                        "n_fit": len(fit),
                        "n_cal": len(val),
                        "cal_fp": int(np.sum(s >= tau)),
                        "calibration_sha256": hashlib.sha256(
                            s.astype("<f8").tobytes()
                        ).hexdigest(),
                    }
                    if locked is None:
                        rows.append(row)
                        continue
                    if row != locked[label]:
                        raise ValueError(
                            f"Calibration differs from lock: {proto}/{seed}/{fold}/{label}"
                        )
                    scored[label] = (
                        locked[label]["tau"],
                        [
                            smooth(f, scores, width)
                            for f, scores in zip(frames, raw[1:], strict=True)
                        ],
                    )
        if locked is None:
            return rows
        if set(scored) != set(locked):
            raise ValueError("Candidate list changed")
        # Read evaluation labels only after reproducing all locked cutoffs for this job.
        y = [frame.is_attack.to_numpy(dtype=int) for frame in frames]
        for label, (tau, scores) in scored.items():
            for split, truth, s in zip(
                ("Dev", "Test", "Pooled"),
                [*y, np.concatenate(y)],
                [*scores, np.concatenate(scores)],
                strict=True,
            ):
                if not np.isfinite(s).all():
                    raise ValueError("Nonfinite evaluation score")
                rows.append(
                    dict(
                        protocol=proto,
                        seed=seed,
                        fold=fold,
                        model=label,
                        split=split,
                        tau=tau,
                        n=len(s),
                        fp=int(np.sum((s >= tau) & (truth == 0))),
                        fn=int(np.sum((s < tau) & (truth == 1))),
                        **thr_metrics(truth, s, tau),
                        **free_metrics(truth, s),
                    )
                )
        return rows


def specs():
    jobs = [("A", s, -1) for s in range(20)]
    jobs += [("B", s, f) for f in range(5) for s in range(4)]
    return [("seed42", 42, -1), *jobs]


def run(folder, out, evaluate, workers):
    out.mkdir(parents=True, exist_ok=True)
    lockfile = out / "lock.json"
    path = out / "metrics.csv"
    train_hash = compute_sha256(folder / TRAIN)
    locks = {}
    if evaluate:
        if path.exists():
            raise FileExistsError(path)
        lock = json.loads(lockfile.read_text())
        if lock["train_sha256"] != train_hash or lock["code_sha256"] != compute_sha256(
            Path(__file__)
        ):
            raise ValueError("Training data or code changed")
        for rec in lock["rows"]:
            locks.setdefault((rec["protocol"], rec["seed"], rec["fold"]), {})[
                rec["model"]
            ] = rec
        if set(locks) != set(specs()) or any(len(v) != 26 for v in locks.values()):
            raise ValueError("Incomplete threshold lock")
        if compute_sha256(folder / TEST) != EXPECTED_VAULT_SHA256:
            raise ValueError("Test hash mismatch")
    elif lockfile.exists():
        raise FileExistsError(lockfile)

    jobs = [(folder, *j, locks.get(j)) for j in specs()]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(score_job, jobs), 1):
            if len(batch) != (78 if evaluate else 26):
                raise ValueError("Incomplete model comparison")
            rows.extend(batch)
            print(i, "/", len(jobs), flush=True)
    if train_hash != compute_sha256(folder / TRAIN):
        raise ValueError("Train input changed")
    if not evaluate:
        with lockfile.open("x") as fp:
            json.dump(
                {
                    "train_sha256": train_hash,
                    "code_sha256": compute_sha256(Path(__file__)),
                    "rows": rows,
                },
                fp,
                allow_nan=False,
                indent=2,
            )
            fp.write("\n")
        print(compute_sha256(lockfile))
        return
    if compute_sha256(folder / TEST) != EXPECTED_VAULT_SHA256:
        raise ValueError("Test changed")
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    summary = frame.groupby(["protocol", "split", "model"], as_index=False).mean(
        numeric_only=True
    )
    summary.drop(columns=["seed", "fold"]).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["lock", "evaluate"])
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.data, args.out, args.stage == "evaluate", args.workers)
