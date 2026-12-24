"""The twelve detectors of the comparison, all trained on normal windows only.

`fit(name, x)` returns a `Fit` with one function, `predict`. A higher score means a stranger window. EWIDS itself is in
`model.py`. The eleven others start from the same scaled features (`Scaler`) and keep the settings of their papers or
of scikit-learn.
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.svm import OneClassSVM
from torch import nn

from ewids import model as ewids

NETS = ("AE", "SVDD", "LSTM-AE")
RANDOM = NETS + ("IF", "GMM")
MODELS = ("EWIDS", "OCSVM", "PCA", "kNN", "LOF", "HBOS", "ECOD") + RANDOM


@dataclass
class Fit:
    """A trained detector."""

    predict: Callable  # rows of features in, one score per row out
    train: np.ndarray  # scores of the learning windows
    state_bytes: int  # memory the model needs
    params: int = 0  # weights of a neural network
    loss: tuple = ()  # its training loss after every epoch


class Scaler:
    """Logarithm, centre and spread of every feature. Used by the detectors that EWIDS is compared with."""

    CLIP = 32.0  # farthest value in units of the spread

    def __init__(self, x):
        y = ewids.slog(x)
        self.median = np.median(y, axis=0)
        distance = np.abs(y - self.median)
        low, high = np.percentile(y, [25, 75], axis=0)
        # The largest of five estimates, so that a nearly constant feature does not explode.
        self.scale = np.maximum.reduce(
            [
                1.4826 * np.median(distance, axis=0),
                0.7413 * (high - low),
                y.std(axis=0),
                0.35 * np.percentile(distance, 99.5, axis=0),
                np.full(y.shape[1], ewids.FINEST),
            ]
        )

    def transform(self, x):
        """Scaled features, cut off at 32 times the usual spread."""
        return np.clip((ewids.slog(x) - self.median) / self.scale, -self.CLIP, self.CLIP)


def histories(x):
    """The window and the seven before it, for the recurrent network."""
    pad = np.pad(x, ((7, 0), (0, 0)), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(pad, 8, axis=0).swapaxes(1, 2).copy()


class RecurrentAE(nn.Module):
    """LSTM autoencoder: read eight windows, keep eight numbers, write the windows again."""

    def __init__(self, p, width):
        super().__init__()
        self.enc = nn.LSTM(p, width, batch_first=True)
        self.dec = nn.LSTM(width, width, batch_first=True)
        self.readout = nn.Linear(width, p)

    def forward(self, x):
        """Squeeze eight windows into one state and rebuild them from it."""
        h = self.enc(x)[1][0].transpose(0, 1)
        return self.readout(self.dec(h.expand(-1, x.size(1), -1))[0])


def neural(name, z, transform, seed):
    """Train one of the three neural networks for at most 100 epochs, stop after ten without progress."""
    p, width = z.shape[-1], 8
    torch.manual_seed(seed)
    if name == "AE":
        net = nn.Sequential(
            nn.Linear(p, 16),
            nn.ReLU(),
            nn.Linear(16, width),
            nn.ReLU(),
            nn.Linear(width, 16),
            nn.ReLU(),
            nn.Linear(16, p),
        )
    elif name == "SVDD":
        net = nn.Sequential(
            nn.Linear(p, 16, bias=False), nn.LeakyReLU(0.1), nn.Linear(16, width, bias=False)
        )
    else:
        net = RecurrentAE(p, width)

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32)

    x = tensor(z)
    center = None
    if name == "SVDD":
        with torch.no_grad():
            c = net(x).mean(0)
            center = torch.where(c < 0, -1.0, 1.0) * c.abs().clamp_min(0.1)

    def objective(a):
        """Mean squared error of every window: rebuilt against real, or distance from the centre for SVDD."""
        target = center if center is not None else a
        return (net(a) - target).square().flatten(1).mean(1)

    opt = torch.optim.Adam(net.parameters(), lr=0.003, weight_decay=1e-5)
    order = torch.Generator().manual_seed(seed)
    loss = []
    best = reference = float("inf")
    stale = 0
    snapshot = None
    for _ in range(100):
        for idx in torch.randperm(len(x), generator=order).split(256):
            opt.zero_grad(set_to_none=True)
            err = objective(x[idx])
            err.mean().backward()
            opt.step()
        with torch.no_grad():
            value = objective(x).mean().item()
        if not np.isfinite(value):
            raise FloatingPointError(f"Nonfinite Train loss for {name}")
        loss.append(value)
        if value < best:
            best = value
            snapshot = deepcopy(net.state_dict())
        if value < reference * 0.999:
            reference, stale = value, 0
        else:
            stale += 1
            if stale == 10:
                break
    net.load_state_dict(snapshot)
    net.eval()

    @torch.inference_mode()
    def predict(a):
        return objective(tensor(transform(a))).cpu().numpy().astype(float)

    count = sum(t.numel() for t in net.parameters())
    with torch.inference_mode():
        train = objective(x).cpu().numpy().astype(float)
    return Fit(predict, train, 4 * (count + (width if center is not None else 0)), count, tuple(loss))


def hbos(z, bins=10):
    """HBOS with equal-width bins. One is added to every count so that empty bins have a finite score."""
    histograms = [np.histogram(col, bins=bins) for col in z.T]

    def score(a):
        out = np.zeros(len(a))
        for v, (count, edge) in zip(a.T, histograms, strict=True):
            k = np.searchsorted(edge[1:-1], v, side="right")
            n = np.where((v < edge[0]) | (v > edge[-1]), 0, count[k])
            out -= np.log((n + 1) / (len(z) + bins + 1))
        return out

    return score, sum(c.nbytes + e.nbytes for c, e in histograms)


def ecod(z):
    """ECOD. New points are placed in the distribution functions of the training data."""
    n = len(z)
    columns = np.sort(z.T, axis=1)
    centred = z - z.mean(0)
    left_skewed = (centred**3).mean(0) < 0

    def score(a):
        left, right, auto = np.zeros((3, len(a)))
        for v, column, use_left in zip(a.T, columns, left_skewed, strict=True):
            low = -np.log((np.searchsorted(column, v, side="right") + 1) / (n + 1))
            high = -np.log((n - np.searchsorted(column, v, side="left") + 1) / (n + 1))
            left += low
            right += high
            auto += low if use_left else high
        return np.maximum.reduce([left, right, auto])

    return score, columns.nbytes


def fit(name, x, seed=42):
    """Train one of the eleven comparison detectors on the features of the learning windows."""
    if name not in MODELS or name == "EWIDS":
        raise ValueError(name)
    sc = Scaler(x[:, -1] if x.ndim == 3 else x)
    base = sc.median.nbytes + sc.scale.nbytes
    z = sc.transform(x)
    if name in NETS:
        result = neural(name, z, sc.transform, seed)
        result.state_bytes += base
        return result
    train = None
    if name == "IF":
        m = IsolationForest(n_estimators=100, max_samples=256, random_state=seed, n_jobs=1).fit(z)
        size = sum(t.tree_.node_count * (8 * 4 + 8) for t in m.estimators_)

        def score(a):
            return -m.score_samples(a)
    elif name == "OCSVM":
        m = OneClassSVM(nu=0.05, gamma="scale").fit(z)
        size = m.support_vectors_.nbytes + m.dual_coef_.nbytes + 16

        def score(a):
            return -m.score_samples(a)
    elif name == "PCA":
        m = PCA(8, svd_solver="full").fit(z)
        size = m.components_.nbytes + m.mean_.nbytes

        def score(a):
            return ((a - m.inverse_transform(m.transform(a))) ** 2).mean(1)
    elif name == "GMM":
        m = GaussianMixture(3, covariance_type="diag", reg_covar=1e-5, n_init=5, random_state=seed).fit(z)
        size = m.means_.nbytes + m.covariances_.nbytes + m.weights_.nbytes

        def score(a):
            return -m.score_samples(a)
    elif name == "kNN":
        m = NearestNeighbors(n_neighbors=20, algorithm="kd_tree").fit(z)
        train = m.kneighbors()[0][:, -1]
        size = z.nbytes

        def score(a):
            return m.kneighbors(a)[0][:, -1]
    elif name == "LOF":
        m = LocalOutlierFactor(n_neighbors=20, novelty=True, algorithm="kd_tree").fit(z)
        train = -m.negative_outlier_factor_
        size = z.nbytes + 16 * len(z)

        def score(a):
            return -m.score_samples(a)
    elif name == "HBOS":
        score, size = hbos(z)
    else:
        score, size = ecod(z)
    return Fit(lambda a: score(sc.transform(a)), score(z) if train is None else train, base + size)
