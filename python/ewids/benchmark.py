"""Compare twelve detectors on the AWID3 windows. Protocol: results/robustness/PROTOCOL.md.

Every detector learns from the first 300 s of a recording, which hold no attack, and is tested on the rest of it.
EWIDS also has factory knowledge. In every test it comes from the first 300 s of the four other recordings, so the
recording under test is new to it.

The results go to `results/benchmark/cpu`: one row per run (`runs.csv`), the score of every window
(`scores.parquet`), the averages (`summary.csv`) and the timing (`times.csv`).
"""

import argparse
import json
import platform
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.metrics import (
    auc,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from threadpoolctl import threadpool_limits

from ewids import model as ewids
from ewids.capture import SCOPE, SIGNAL_COLUMN, TIME_COLUMN, TRAIN_WINDOWS, sha256_file
from ewids.detectors import MODELS, RANDOM, Fit, fit, histories
from ewids.features import AWID3_SCENARIOS, WINDOW_SEC, features, usual
from ewids.features import EWIDS_16_FEATURES as F

DEFAULT_OUT = Path("results/benchmark")
DSP = ("rssi_dual_iir_res", "beacon_fft_comb_ratio", "haar_dwt_burst_ratio", "psd_spectral_flatness")
SEEDS = range(42, 52)
WINDOWS = 13286
BLOCK = 40  # windows per bootstrap block, 10 s


@dataclass
class Recording:
    """One AWID3 recording: sums of every window, labels of the test part, factory knowledge from the others."""

    name: str
    sums: np.ndarray
    truth: np.ndarray  # 1 for an attack window, after the learning time
    onset: float  # seconds until the first attack frame
    factory: ewids.Factory | None = None


def recordings(directory: Path) -> list[Recording]:
    """Read the windows and check hashes, settings, time axis, labels and the learning time."""
    manifest = json.loads((directory / "windows_manifest.json").read_bytes())
    if (
        sha256_file(directory / "windows.parquet") != manifest["windows_sha256"]
        or sha256_file(directory / "windows.npy") != manifest["sums_sha256"]
        or manifest.get("time_column") != TIME_COLUMN
        or manifest.get("signal_column") != SIGNAL_COLUMN
        or manifest.get("scope") != SCOPE
        or manifest["window_s"] != WINDOW_SEC
        or manifest["learning_windows"] != TRAIN_WINDOWS
    ):
        raise ValueError("The windows do not match the extraction settings or hash")
    onsets = {c["scenario"]: c["first_labelled_attack_s"] for c in manifest["captures"]}
    table, sums = pd.read_parquet(directory / "windows.parquet"), np.load(directory / "windows.npy")
    if set(table.Scenario) != set(onsets) or set(onsets) != set(AWID3_SCENARIOS) or len(table) != WINDOWS:
        raise ValueError("Unexpected AWID3 recording set")
    found = []
    for name, g in table.groupby("Scenario"):
        y = g.is_attack.to_numpy()
        if not (
            np.array_equal(g.win_id, np.arange(len(g)))
            and np.array_equal(g.rel_time_s, g.win_id * WINDOW_SEC)
            and np.isfinite(g[F].to_numpy()).all()
            and np.isin(y, [0, 1]).all()
            and not y[:TRAIN_WINDOWS].any()
            and y.any()
            and int(onsets[name] / WINDOW_SEC) == np.flatnonzero(y)[0]
        ):
            raise ValueError(f"Invalid windows, labels or time alignment in {name}")
        found.append(Recording(name, sums[g.index], y[TRAIN_WINDOWS:].astype(int), onsets[name]))
    normal = {r.name: learning_features(r.sums) for r in found}
    for r in found:
        r.factory = ewids.make_factory([x for name, x in normal.items() if name != r.name])
    return found


def learning_features(sums):
    """Features of the learning time, steadied with its own usual values."""
    return features(sums[:TRAIN_WINDOWS], usual(sums[:TRAIN_WINDOWS]))


def threshold(train):
    """The score that 99.5% of the learning windows stay below."""
    if not np.isfinite(train).all():
        raise ValueError("Invalid training scores")
    return np.quantile(train, ewids.QUANTILE, method="linear")


def evaluate(tau, score, y, onset):
    """All measures of one run, and the decision for every window."""
    if not np.isfinite(score).all() or len(score) != len(y):
        raise ValueError("Invalid test scores")
    alert = (score > tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, alert, labels=[0, 1]).ravel()
    p, r, f, _ = precision_recall_fscore_support(y, alert, average="macro", zero_division=0)
    prec, rec, _ = precision_recall_curve(y, score)
    hits = np.flatnonzero(alert & y)
    return {
        "tau": tau,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tn + tp) / len(y),
        "macro_precision": p,
        "macro_recall": r,
        "macro_f1": f,
        "fpr": fp / (fp + tn),
        "recall": tp / (tp + fn),
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": auc(rec, prec),
        "delay_s": (TRAIN_WINDOWS + hits[0] + 1) * WINDOW_SEC - onset if len(hits) else np.nan,
        "missed": int(not len(hits)),
    }, alert


def train(model, seed, learning, factory):
    """Let a detector learn from the sums of its learning windows.

    Returns the trained detector, its threshold, and a function that scores a sequence of windows given as sums. EWIDS
    steadies the features with the windows it accepted, the others with all windows they were given.
    """
    if model == "EWIDS":
        m, _ = ewids.learn(learning, factory)
        size = sum(a.nbytes for a in (m.median, m.scale, m.whitening))
        detector = Fit(m.score, m.score(features(learning, m.usual)), size)
        return detector, m.threshold, lambda sums: m.score(features(sums, m.usual))
    habits = usual(learning)

    def view(sums):
        """The LSTM sees the current window and the seven before it, the others see one window."""
        x = features(sums, habits)
        return histories(x) if model == "LSTM-AE" else x

    detector = fit(model, view(learning), seed)
    return detector, threshold(detector.train), lambda sums: detector.predict(view(sums))


def one_run(job):
    """Train one detector on the learning time of one recording and score the rest."""
    configure()
    model, seed, r = job
    with threadpool_limits(1):
        detector, tau, score = train(model, seed, r.sums[:TRAIN_WINDOWS], r.factory)
        values = score(r.sums)[TRAIN_WINDOWS:]
    metrics, alert = evaluate(tau, values, r.truth, r.onset)
    key = {"model": model, "capture": r.name, "seed": seed}
    size = {"state_B": detector.state_bytes, "params": detector.params or np.nan}
    windows = {
        "win_id": np.arange(len(values)) + TRAIN_WINDOWS,
        "truth": r.truth,
        "score": values,
        "alert": alert,
    }
    losses = [dict(**key, epoch=i + 1, loss=v) for i, v in enumerate(detector.loss)]
    return dict(**key, **metrics, **size), pd.DataFrame(dict(**key, **windows)), losses


def variants(r):
    """EWIDS with fewer bits, without the signal-processing features and with them alone."""
    m, used = ewids.learn(r.sums[:TRAIN_WINDOWS], r.factory)
    x = features(r.sums, m.usual)
    learning = np.flatnonzero(used)
    full = m.score(x) > m.threshold
    versions = {"FP32": (m.score, 4 * (len(m.whitening) ** 2 + 2 * len(m.median) + 1))}
    versions |= {f"INT{bits}": m.quantized(bits) for bits in (16, 8)}
    rows = []
    for name, (predict, size) in versions.items():
        score = predict(x)
        tau = max(r.factory.limit, threshold(score[learning]))
        metrics, _ = evaluate(tau, score[TRAIN_WINDOWS:], r.truth, r.onset)
        flips = ((score > tau) != full)[TRAIN_WINDOWS:].sum()
        rows.append(dict(capture=r.name, variant=name, payload_B=size, flips=flips, **metrics))
    dsp = np.isin(F, DSP)
    for name, chosen in (("without F9-F12", ~dsp), ("F9-F12 alone", dsp)):
        factory = ewids.Factory(r.factory.spread[np.ix_(chosen, chosen)], 0.0)
        part = ewids.fit(x[learning][:, chosen], factory)
        metrics, _ = evaluate(part.threshold, part.score(x[TRAIN_WINDOWS:, chosen]), r.truth, r.onset)
        rows.append(dict(capture=r.name, variant=name, **metrics))
    return rows


def time_models(found, rounds=3):
    """Learning time and scoring time of single windows, as on the device.

    The models take turns in several rounds, so a busy moment of the computer does not fall on one of them.
    """
    fits, calls = defaultdict(list), defaultdict(list)
    for _ in range(rounds):
        for r in found:
            for model in MODELS:
                start = time.perf_counter()
                detector, _, _ = train(model, 42, r.sums[:TRAIN_WINDOWS], r.factory)
                fits[model, r.name].append(time.perf_counter() - start)
                x = features(r.sums, usual(r.sums[:TRAIN_WINDOWS]))
                x = histories(x) if model == "LSTM-AE" else x
                detector.predict(x[:1])
                for i in np.linspace(TRAIN_WINDOWS, len(x) - 1, 128, dtype=int):
                    start = time.perf_counter_ns()
                    detector.predict(x[i : i + 1])
                    calls[model, r.name].append((time.perf_counter_ns() - start) / 1000)
    return pd.DataFrame(
        {
            "model": model,
            "capture": name,
            "fit_s": np.median(fits[model, name]),
            "latency_us": np.median(times),
            "p95_us": np.percentile(times, 95),
        }
        for (model, name), times in calls.items()
    )


def macro_f1(counts):
    """Macro-F1 from the last axis [tn, fp, fn, tp]."""
    tn, fp, fn, tp = np.moveaxis(counts, -1, 0)
    return tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn)


def bootstrap(scores, resamples=2000):
    """Paired block bootstrap of the macro-F1 difference between EWIDS and every other detector."""
    rng = np.random.default_rng(42)
    draws = {m: np.zeros(resamples) for m in MODELS}
    names = scores.capture.unique()
    for name in names:
        part = scores[scores.capture == name]
        blocks = (part.win_id - TRAIN_WINDOWS) // BLOCK
        n = int(blocks.max()) + 1
        weights = rng.multinomial(n, np.full(n, 1 / n), size=resamples)
        cell = 2 * part.truth + part.alert
        table = pd.crosstab([part.model, part.seed, blocks], cell).reindex(columns=range(4), fill_value=0)
        for model in MODELS:
            counts = table.loc[model].to_numpy().reshape(-1, n, 4)  # seed, block, cell
            draws[model] += macro_f1(np.einsum("rb,sbc->rsc", weights, counts)).mean(axis=1) / len(names)
    rows = []
    for model in MODELS[1:]:
        low, high = np.percentile(draws["EWIDS"] - draws[model], [2.5, 97.5])
        rows.append({"model": model, "low": low, "high": high})
    return pd.DataFrame(rows).set_index("model")


def count_alarms(model, excess):
    """Alarms on consecutive windows, from the scores minus the threshold.

    The scores of the other detectors have no common unit, so each of their abnormal windows gives one full point.
    """
    on = ewids.watch(excess if model == "EWIDS" else np.where(excess > 0, 1.0, -1.0))[1]
    return int(on[0]) + int((on[1:] & ~on[:-1]).sum())


def alarms(runs, scores, found):
    """The alarm of the device on the EWIDS scores: false alarms before the attack, delay after its start."""
    taus = runs[runs.model == "EWIDS"].set_index("capture").tau
    rows = []
    for r in found:
        g = scores[(scores.model == "EWIDS") & (scores.capture == r.name)]
        on = ewids.watch(g.score.to_numpy() - taus[r.name])[1]
        end = (g.win_id.to_numpy() + 1) * WINDOW_SEC
        starts = end[on & ~np.append(False, on[:-1])]
        after = end[on & (end > r.onset)]
        rows.append(
            {
                "capture": r.name,
                "normal_s": r.onset - TRAIN_WINDOWS * WINDOW_SEC,
                "windows_above_before": int(g.alert.to_numpy()[: np.argmax(r.truth)].sum()),
                "alarms_before": int((starts <= r.onset).sum()),
                "delay_s": after[0] - r.onset if len(after) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def summarize(out, runs, times):
    """Average the seeds inside each recording first, then the five recordings with equal weight."""
    by_capture = runs.drop(columns="seed").groupby(["model", "capture"]).mean(numeric_only=True)
    by_capture.to_csv(out / "captures.csv")
    table = by_capture.drop(columns=["tau", "tn", "fp", "fn", "tp"]).groupby("model").mean()
    table["seed_sd_f1"] = runs.groupby(["model", "seed"]).macro_f1.mean().groupby("model").std()
    table = table.join(times.groupby("model")[["fit_s", "latency_us", "p95_us"]].mean())
    table.sort_values("macro_f1", ascending=False).to_csv(out / "summary.csv")
    times.to_csv(out / "times.csv", index=False)


def run(data, output, workers):
    """The whole comparison."""
    out = output / "cpu"
    out.mkdir(parents=True, exist_ok=True)
    found = recordings(data)
    # Slow models first, so that no process is left alone with one at the end.
    jobs = [
        (m, seed, r) for m in reversed(MODELS) for seed in (SEEDS if m in RANDOM else [42]) for r in found
    ]
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(one_run, jobs))
    runs = pd.DataFrame([r for r, _, _ in results])
    scores = pd.concat([s for _, s, _ in results], ignore_index=True)
    runs.to_csv(out / "runs.csv", index=False)
    scores.to_parquet(out / "scores.parquet", index=False)
    pd.DataFrame([x for _, _, losses in results for x in losses]).to_csv(out / "loss.csv", index=False)
    pd.DataFrame([v for r in found for v in variants(r)]).to_csv(out / "variants.csv", index=False)
    bootstrap(scores).to_csv(out / "bootstrap.csv")
    alarms(runs, scores, found).to_csv(out / "alarms.csv", index=False)
    runs.groupby(["model", "seed"])[["tn", "fp", "fn", "tp"]].sum().to_csv(out / "confusion.csv")
    summarize(out, runs, time_models(found))
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "cpu": platform.processor(),
        "features": F,
        "data_hash": sha256_file(data / "windows.npy"),
        "sha": {f.name: sha256_file(f) for f in sorted(Path(__file__).parent.glob("*.py"))},
    }
    (out / "metadata.json").write_text(json.dumps(versions, indent=2))


def configure():
    """One thread and repeatable operations in every process."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--times-only", action="store_true", help="measure the times again, keep the scores"
    )
    args = parser.parse_args()
    configure()
    with threadpool_limits(1):
        if args.times_only:
            out = args.output / "cpu"
            summarize(out, pd.read_csv(out / "runs.csv"), time_models(recordings(args.data)))
        else:
            run(args.data, args.output, args.workers)


if __name__ == "__main__":
    main()
