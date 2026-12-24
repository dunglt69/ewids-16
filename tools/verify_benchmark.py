"""Recompute every decision, confusion count and metric of the benchmark from the saved scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from ewids import model as ewids
from ewids.benchmark import DEFAULT_OUT, SEEDS, bootstrap, recordings
from ewids.capture import TRAIN_WINDOWS
from ewids.detectors import MODELS, RANDOM
from ewids.features import features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    captures = {r.name: r for r in recordings(args.data)}
    folder = args.output / "cpu"
    keys = ["model", "capture", "seed"]
    runs = pd.read_csv(folder / "runs.csv", converters={"tau": float}).set_index(keys)
    scores = pd.read_parquet(folder / "scores.parquet")
    groups = scores.groupby(keys)
    grid = {(m, c, s) for m in MODELS for c in captures for s in (SEEDS if m in RANDOM else [42])}
    if not runs.index.is_unique or set(runs.index) != grid or set(groups.groups) != grid:
        raise SystemExit("The experiment grid is incomplete")
    for key, g in groups:
        r = runs.loc[key]
        truth, onset = captures[key[1]].truth, captures[key[1]].onset
        np.testing.assert_array_equal(g.win_id, np.arange(len(truth)) + TRAIN_WINDOWS)
        np.testing.assert_array_equal(g.truth, truth)
        alert = (g.score.to_numpy() > r.tau).astype(int)
        np.testing.assert_array_equal(alert, g.alert)
        tn, fp, fn, tp = np.bincount(2 * truth + alert, minlength=4)
        np.testing.assert_array_equal([tn, fp, fn, tp], [r.tn, r.fp, r.fn, r.tp])
        hits = np.flatnonzero(truth & alert)
        delay = (TRAIN_WINDOWS + hits[0] + 1) * 0.25 - onset if len(hits) else np.nan
        macro = tn / (2 * tn + fp + fn) + tp / (2 * tp + fp + fn)
        np.testing.assert_allclose(
            [macro, fp / (tn + fp), delay], [r.macro_f1, r.fpr, r.delay_s], atol=1e-12
        )
    summary = pd.read_csv(folder / "summary.csv").set_index("model")
    mean = runs.groupby(["model", "capture"]).macro_f1.mean().groupby("model").mean()
    np.testing.assert_allclose(mean, summary.loc[mean.index, "macro_f1"])
    np.testing.assert_allclose(bootstrap(scores), pd.read_csv(folder / "bootstrap.csv").set_index("model"))
    # The scores of EWIDS once more, with the distance function of SciPy and the plain formula for the spread.
    for r in captures.values():
        m, used = ewids.learn(r.sums[:TRAIN_WINDOWS], r.factory)
        y = ewids.slog(features(r.sums, m.usual))
        centre = np.median(y[:TRAIN_WINDOWS][used], axis=0)
        around = y[:TRAIN_WINDOWS][used] - centre
        spread = (around.T @ around + ewids.TRUST * r.factory.spread) / (used.sum() + ewids.TRUST)
        distance = cdist(y[TRAIN_WINDOWS:], centre[None], "mahalanobis", VI=np.linalg.inv(spread)).ravel()
        saved = groups.get_group(("EWIDS", r.name, 42)).score
        np.testing.assert_allclose(saved, np.log1p(distance**2), rtol=1e-9)
    print(len(runs), "runs and", len(scores), "decisions agree with the saved tables")


if __name__ == "__main__":
    main()
