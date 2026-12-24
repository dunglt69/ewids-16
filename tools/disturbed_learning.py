"""What happens when the network is attacked while the detector learns? Protocol: PROTOCOL.md, run 5.

A share of the learning windows of every AWID3 recording is replaced by attack windows from its test part. They come
as one stretch or scattered over the learning time, and they are not tested again.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ewids.benchmark import DEFAULT_OUT, configure, evaluate, recordings, train
from ewids.capture import TRAIN_WINDOWS
from ewids.detectors import MODELS

SHARES = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
DRAWS = 3
KEEP = ("macro_f1", "fpr", "recall", "roc_auc")


def disturb(r, share, stretch, rng):
    """The learning windows with attack windows in them, and a mask of the windows left for the test."""
    attack = TRAIN_WINDOWS + np.flatnonzero(r.truth)
    m = round(share * TRAIN_WINDOWS)
    if stretch:
        first, place = rng.integers(0, len(attack) - m + 1), rng.integers(0, TRAIN_WINDOWS - m + 1)
        source, target = attack[first : first + m], np.arange(place, place + m)
    else:
        source, target = rng.choice(attack, m, False), rng.choice(TRAIN_WINDOWS, m, False)
    learning = r.sums[:TRAIN_WINDOWS].copy()
    learning[target] = r.sums[source]
    left = np.ones(len(r.sums), bool)
    left[:TRAIN_WINDOWS] = left[source] = False
    return learning, left


def one_job(job):
    """Disturb the learning windows, train one detector and test it."""
    configure()
    model, draw, share, stretch, r = job
    # The same draw for every detector.
    rng = np.random.default_rng([draw, round(1000 * share), stretch, len(r.sums)])
    learning, left = disturb(r, share, stretch, rng)
    with threadpool_limits(1):
        _, tau, score = train(model, 42 + draw, learning, r.factory)
        metrics, _ = evaluate(tau, score(r.sums)[left], r.truth[left[TRAIN_WINDOWS:]], r.onset)
    key = {
        "model": model,
        "share": share,
        "placed": "stretch" if stretch else "scattered",
        "draw": draw,
        "test": r.name,
    }
    return key | {k: metrics[k] for k in KEEP}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    found = recordings(args.data)
    jobs = [
        (model, draw, share, stretch, r)
        for model in reversed(MODELS)
        for draw in range(DRAWS)
        for share in SHARES
        for stretch in (True, False)
        for r in found
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        table = pd.DataFrame(list(pool.map(one_job, jobs, chunksize=4)))
    table.to_csv(args.output / "disturbed.csv", index=False)
    mean = table.groupby(["placed", "model", "share"])[list(KEEP)].mean()
    mean.to_csv(args.output / "disturbed_summary.csv")
    print((100 * mean.macro_f1.unstack()).round(2).to_string())


if __name__ == "__main__":
    main()
