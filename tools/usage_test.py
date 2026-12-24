"""Does it matter how much the network was used while the detector learned? Protocol: PROTOCOL.md, run 5.

The first 300 s of every AWID3 recording hold no attack. They are taken at four levels of use: with all management
frames and with 0, 1, 10 or 100% of the control and data frames, drawn at random. Every detector learns at one level
and watches at another, so everything it reports is false. EWIDS gets its factory knowledge from the other recordings.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ewids.benchmark import DEFAULT_OUT, configure, count_alarms, recordings, train
from ewids.capture import TRAIN_WINDOWS, split_windows
from ewids.detectors import MODELS
from ewids.features import SUMS, WINDOW_US, Extractor, belongs

LEVELS = (0, 0.01, 0.1, 1)  # share of the control and data frames that are kept
FIRST_USER = 16  # kinds from here on are control and data frames


def at_level(job):
    """Sums of the learning windows of one recording at one level of use."""
    path, network, level = job
    f = np.load(path, mmap_mode="r")
    f = np.array(f[: np.searchsorted(f["t_us"], TRAIN_WINDOWS * WINDOW_US)])
    f = f[belongs(f, network)]
    f = f[(f["kind"] < FIRST_USER) | (np.random.default_rng(42).random(len(f)) < level)]
    extractor = Extractor()
    rows = [extractor.window(f[part], w * WINDOW_US, learning=True) for w, part in split_windows(f)]
    return np.array([r for r in rows if r is not None], SUMS)


def one_job(job):
    """One detector on one recording: learn at every level, watch at every level."""
    configure()
    model, name, factory, sums = job
    rows = []
    for learned, own in sums.items():
        with threadpool_limits(1):
            _, tau, score = train(model, 42, own, factory)
            for watched, others in sums.items():
                excess = score(others) - tau
                rows.append(
                    {
                        "model": model,
                        "capture": name,
                        "learned_at": learned,
                        "watched_at": watched,
                        "windows": len(excess),
                        "above": (excess > 0).mean(),
                        "alarms": count_alarms(model, excess),
                    }
                )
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
    captures = json.loads((args.data / "windows_manifest.json").read_bytes())["captures"]
    network = {c["scenario"]: tuple(c["network"]) for c in captures}
    pairs = list(product([r.name for r in found], LEVELS))
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(args.data / "frames" / f"{name}.npy", network[name], level) for name, level in pairs]
        sums = dict(zip(pairs, pool.map(at_level, jobs), strict=True))
        jobs = [
            (m, r.name, r.factory, {level: sums[r.name, level] for level in LEVELS})
            for m in reversed(MODELS)
            for r in found
        ]
        table = pd.DataFrame([row for rows in pool.map(one_job, jobs) for row in rows])
    table.to_csv(args.output / "usage.csv", index=False)
    groups = table.groupby(["model", "learned_at", "watched_at"])
    print((100 * groups.above.mean()).unstack([1, 2]).round(1).to_string())
    print(groups.alarms.sum().unstack([1, 2]).to_string())


if __name__ == "__main__":
    main()
