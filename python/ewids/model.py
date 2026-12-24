"""The EWIDS model: what it knows from the factory, how it learns a network, how it scores and when it raises an alarm.

One distance does the work. After a logarithm, normal windows of a network form a cloud around a centre. The score
of a window is ln(1 + d^2), where d is its distance from the centre measured in the natural spread of the cloud
(Mahalanobis distance). Three parts keep noise out:

- `Factory` holds the spread of normal traffic seen in other recordings and the score that normal traffic there
  stays below. A few minutes on site only shift and refine this knowledge.
- `learn` leaves out learning windows that the factory calls impossible, so an attack during the learning time does
  not become "normal".
- `watch` adds up how far the scores lie above the threshold. One odd second is forgiven, a lasting or often
  repeated event is not.

The C version is in `firmware/components/ewids_core`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ewids.features import Usual, features, usual

TRUST = 600.0  # the factory spread weighs as much as this many learning windows
QUANTILE = 0.995  # share of normal windows below the threshold
FINEST = 0.05  # smallest spread of a feature, so that a constant one does not explode
ROUNDS = 3  # passes over the learning windows
FEWEST = 100  # learning windows needed for a model

LEAK = 0.02  # evidence lost with every quiet window
ALARM = (
    5.0  # evidence at which the alarm starts: five clearly abnormal windows, a little more than one second
)
QUIET = 8  # quiet windows after which a steady attack is over, two seconds
FADE = 0.9  # an earlier pause counts less with every abnormal window


def slog(x: np.ndarray) -> np.ndarray:
    """Logarithm that keeps the sign. It tames counts that range from 0 to thousands."""
    x = np.asarray(x, np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


def squared_distance(r: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance of every row of r from zero."""
    return np.einsum("ij,ij->i", r, np.linalg.solve(spread, r.T).T)


@dataclass(frozen=True)
class Factory:
    """Knowledge about normal Wi-Fi traffic that the device brings along."""

    spread: np.ndarray  # covariance of the 16 features after the logarithm
    limit: float  # 99.5% of the normal windows of a recording it has never seen score below this

    @classmethod
    def load(cls, path: Path) -> Factory:
        """Read the file written by `tools/make_factory.py`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(np.array(data["spread"]), data["limit"])

    def save(self, path: Path) -> None:
        """Write the knowledge as JSON."""
        text = json.dumps({"limit": self.limit, "spread": self.spread.tolist()}, indent=1)
        Path(path).write_text(text + "\n", encoding="utf-8")


def _common_spread(sessions: list[np.ndarray]) -> np.ndarray:
    """Variation inside the sessions plus the variation of their centres from one session to the next."""
    centres = np.array([np.median(y, axis=0) for y in sessions])
    r = np.concatenate([y - c for y, c in zip(sessions, centres, strict=True)])
    spread = r.T @ r / len(r)
    if len(sessions) > 1:
        spread = spread + np.cov(centres, rowvar=False)
    return spread + np.diag(np.maximum(0, FINEST**2 - np.diag(spread)))


def make_factory(sessions: list[np.ndarray]) -> Factory:
    """Learn the factory knowledge from the features of several recordings of normal traffic.

    Every recording is judged once with the spread of the others. The limit is therefore a fair guess for a network
    that is not among them. No attack is needed.
    """
    logs = [slog(x) for x in sessions]
    distances = [
        squared_distance(y - np.median(y, axis=0), _common_spread(logs[:i] + logs[i + 1 :]))
        for i, y in enumerate(logs)
    ]
    limit = np.log1p(np.quantile(np.concatenate(distances), QUANTILE))
    return Factory(_common_spread(logs), float(limit))


@dataclass(frozen=True)
class Model:
    """What is stored on the device after learning."""

    median: np.ndarray  # centre of every feature after the logarithm
    scale: np.ndarray  # its spread
    whitening: np.ndarray  # turns the 16 scaled features into independent ones
    threshold: float
    usual: Usual | None = None

    def score(self, x: np.ndarray) -> np.ndarray:
        d = (slog(x) - self.median) / self.scale @ self.whitening
        return np.log1p((d * d).sum(axis=1))

    def quantized(self, bits: int):
        """The same score with INT8 or INT16 weights and inputs, as on the device. Also returns the bytes to store."""
        if bits not in (8, 16):
            raise ValueError("Expected 8 or 16 bits")
        most, integer = 2 ** (bits - 1) - 1, np.int8 if bits == 8 else np.int16
        median, scale, w = (a.astype(np.float32) for a in (self.median, self.scale, self.whitening))
        step = np.abs(w).max(axis=0) / most
        weights = np.rint(w / step).astype(integer)

        def score(x):
            a = np.asarray(x, np.float32)
            d = (np.sign(a) * np.log1p(np.abs(a)) - median) / scale
            unit = np.maximum(np.abs(d).max(axis=1, keepdims=True), 1e-12) / most
            q = np.rint(d / unit).astype(np.int64)
            y = (q @ weights.astype(np.int64)).astype(np.float32) * unit * step
            return np.log1p((y * y).sum(axis=1))

        return score, weights.nbytes + 4 * (3 * len(median) + 1)


def fit(x: np.ndarray, factory: Factory) -> Model:
    """Centre and spread of the learning windows, blended with the spread from the factory."""
    y = slog(x)
    median = np.median(y, axis=0)
    r = y - median
    spread = (r.T @ r + TRUST * factory.spread) / (len(r) + TRUST)
    scale = np.sqrt(np.diag(spread))
    whitening = np.linalg.cholesky(np.linalg.inv(spread / np.outer(scale, scale)))
    model = Model(median, scale, whitening, 0.0)
    threshold = max(factory.limit, float(np.quantile(model.score(x), QUANTILE)))
    return Model(median, scale, whitening, threshold)


def learn(sums: np.ndarray, factory: Factory) -> tuple[Model, np.ndarray]:
    """Learn one network from the sums of its learning windows. Also tells which windows were used."""
    used = np.ones(len(sums), bool)
    if len(sums) < FEWEST:
        raise ValueError("Too few learning windows")
    for _ in range(ROUNDS):
        habits = usual(sums[used])
        y = slog(features(sums, habits))
        far = np.log1p(squared_distance(y - np.median(y[used], axis=0), factory.spread))
        keep = far <= factory.limit
        if (keep == used).all():
            break
        if keep.sum() < FEWEST:
            raise ValueError("Too little normal traffic in the learning time")
        used = keep
    habits = usual(sums[used])
    m = fit(features(sums[used], habits), factory)
    return Model(m.median, m.scale, m.whitening, m.threshold, habits), used


def watch(excess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evidence and alarm after every window, from the scores minus the threshold.

    An abnormal window adds its excess, at most one, and a quiet window takes `LEAK` away. This is a cumulative sum
    test (CUSUM) with limited steps, so that a single extreme window cannot raise an alarm. The alarm ends when it has
    been quiet for twice the usual pause of this attack, at least for `QUIET` windows. The evidence then starts again
    from zero. A pause is usual only when it came twice, so the time between an odd event and a later attack does not
    delay the end. Therefore the second longest recent pause is used.
    """
    level, quiet, longest, pause, on = 0.0, 0, 0.0, 0.0, False
    levels, alarm = np.zeros(len(excess)), np.zeros(len(excess), bool)
    for i, e in enumerate(excess):
        if e > 0:
            before = FADE * longest
            longest, pause = max(before, quiet), max(FADE * pause, min(before, quiet))
            quiet = 0
            level = min(ALARM, level + min(e, 1.0))
            on = on or level >= ALARM
        else:
            quiet += 1
            level = level if on else max(0.0, level - LEAK)
        if quiet >= max(QUIET, 2 * pause) if on else level == 0:
            level, quiet, longest, pause, on = 0.0, 0, 0.0, 0.0, False
        levels[i], alarm[i] = level, on
    return levels, alarm
