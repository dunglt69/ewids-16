"""Other settings of the comparison models, and two rules without a model, on the AWID3 windows.

Shows how far the ranking of the benchmark depends on settings. Nothing in the main table is chosen from here.
Protocol: results/robustness/PROTOCOL.md.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM
from threadpoolctl import threadpool_limits

from ewids.benchmark import DEFAULT_OUT, evaluate, recordings, threshold
from ewids.capture import TRAIN_WINDOWS
from ewids.detectors import Scaler
from ewids.features import features, usual


def pca(rank, a, b):
    """Error after keeping only the strongest components."""
    model = PCA(rank, svd_solver="full").fit(a)
    return [((q - model.inverse_transform(model.transform(q))) ** 2).mean(1) for q in (a, b)]


def knn(k, a, b):
    """Distance to the k-th neighbour."""
    model = NearestNeighbors(n_neighbors=k).fit(a)
    return model.kneighbors()[0][:, -1], model.kneighbors(b)[0][:, -1]


def lof(k, a, b):
    """Local density compared with that of the neighbours."""
    model = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(a)
    return -model.negative_outlier_factor_, -model.score_samples(b)


def ocsvm(nu, a, b):
    """Distance from the border around the learning windows."""
    model = OneClassSVM(nu=nu, gamma="scale").fit(a)
    return -model.score_samples(a), -model.score_samples(b)


def gmm(parts, a, b):
    """Negative log-likelihood under a mixture of normal distributions."""
    model = GaussianMixture(parts, covariance_type="diag", reg_covar=1e-5, n_init=5, random_state=42).fit(a)
    return -model.score_samples(a), -model.score_samples(b)


GRID = {
    "PCA": (pca, "components", (4, 6, 8, 10, 12, 14)),
    "kNN": (knn, "neighbours", (5, 10, 20, 40, 80, 160)),
    "LOF": (lof, "neighbours", (10, 20, 40, 80, 160)),
    "OCSVM": (ocsvm, "nu", (0.005, 0.01, 0.05, 0.1)),
    "GMM": (gmm, "components", (1, 2, 3, 5, 8)),
}


def one_recording(r):
    """Every setting of every model on one recording."""
    x = features(r.sums, usual(r.sums[:TRAIN_WINDOWS]))
    scaler = Scaler(x[:TRAIN_WINDOWS])
    a, b = scaler.transform(x[:TRAIN_WINDOWS]), scaler.transform(x[TRAIN_WINDOWS:])
    out = []

    def add(model, setting, value, tau, score):
        """Store the result of one setting."""
        metrics, _ = evaluate(tau, score, r.truth, r.onset)
        row = {"model": model, "setting": setting, "value": value, "capture": r.name}
        out.append(row | {k: metrics[k] for k in ("macro_f1", "fpr", "recall")})

    with threadpool_limits(1):
        for model, (score, setting, values) in GRID.items():
            for value in values:
                train, test = score(value, a, b)
                add(model, setting, value, threshold(train), test)
    # Without a model: how far the window lies above the largest value of the learning period.
    excess = x[TRAIN_WINDOWS:] - x[:TRAIN_WINDOWS].max(axis=0)
    add("Rule", "largest value, any feature", 16, 0, excess.max(axis=1))
    add("Rule", "largest value, F1, F6 or F16", 3, 0, excess[:, [0, 5, 15]].max(axis=1))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    with ProcessPoolExecutor(5) as pool:
        table = pd.DataFrame(
            [row for rows in pool.map(one_recording, recordings(args.data)) for row in rows]
        )
    table.to_csv(args.output / "settings.csv", index=False)
    print(
        table.groupby(["model", "setting", "value"])[["macro_f1", "fpr", "recall"]]
        .mean()
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
