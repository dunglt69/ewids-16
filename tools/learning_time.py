"""How long must a detector learn? Protocol: results/robustness/PROTOCOL.md, run 5.

Two questions, one table each:

- `learning_minutes.csv`: 5 to 25 minutes, all combinations of one to five AWID3 recordings, 300 s from each.
- `learning_short.csv`: half a minute to five minutes of the recording under test.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ewids import model as ewids
from ewids.benchmark import DEFAULT_OUT, RANDOM, SEEDS, configure, evaluate, recordings, train
from ewids.capture import TRAIN_WINDOWS
from ewids.detectors import MODELS
from ewids.features import features, usual

MINUTE = 240  # windows
SHORT = (0.5, 1, 2, 5)  # minutes
KEEP = ("macro_f1", "fpr", "recall", "roc_auc")


def own_factory(learning):
    """Factory knowledge from the learning windows alone, cut into pieces of one minute."""
    x = features(learning, usual(learning))
    return ewids.make_factory([x[i : i + MINUTE] for i in range(0, len(x), MINUTE)])


def one_job(job):
    """Train once, then score the test part of every given recording."""
    configure()
    model, seed, learning, factory, tests, key = job
    with threadpool_limits(1):
        _, tau, score = train(model, seed, learning, factory or own_factory(learning))
        rows = []
        for r in tests:
            metrics, _ = evaluate(tau, score(r.sums)[TRAIN_WINDOWS:], r.truth, r.onset)
            rows.append(dict(model=model, seed=seed, **key, test=r.name, **{k: metrics[k] for k in KEEP}))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    found = recordings(args.data)
    runs = [(m, seed) for m in reversed(MODELS) for seed in (list(SEEDS)[:3] if m in RANDOM else [42])]

    long, short = [], []
    for k in range(len(found), 0, -1):
        for chosen in combinations(found, k):
            learning = np.concatenate([r.sums[:TRAIN_WINDOWS] for r in chosen])
            key = {"minutes": 5 * k, "learned": "+".join(r.name for r in chosen)}
            long += [(m, seed, learning, None, found, key) for m, seed in runs]
    for r in found:
        for minutes in SHORT:
            learning = r.sums[TRAIN_WINDOWS - round(minutes * MINUTE) : TRAIN_WINDOWS]
            short += [(m, seed, learning, r.factory, [r], {"minutes": minutes}) for m, seed in runs]
    with ProcessPoolExecutor(args.workers) as pool:
        for name, jobs in (("learning_minutes", long), ("learning_short", short)):
            table = pd.DataFrame([row for rows in pool.map(one_job, jobs) for row in rows])
            table.to_csv(args.output / f"{name}.csv", index=False)
            mean = table.groupby(["model", "minutes", "test"])[list(KEEP)].mean()
            mean = mean.groupby(["model", "minutes"]).mean()
            mean.to_csv(args.output / f"{name}_summary.csv")
            print((100 * mean.macro_f1.unstack()).round(2).to_string())
            print((100 * mean.fpr.unstack()).round(2).to_string())


if __name__ == "__main__":
    main()
