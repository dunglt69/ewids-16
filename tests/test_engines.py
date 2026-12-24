"""The C engine and the Python reference on random frames. Needs a C compiler, but no data set."""

import os
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ewids.capture import TRAIN_WINDOWS
from ewids.features import FRAME, SUMS, WINDOW_US, Extractor, belongs, protected_network
from ewids.model import Factory
from verify_features import FACTORY, build, python_side, run

WINDOWS = TRAIN_WINDOWS + 100
HOME, NAME = 0xA0000001, 0x0000BEEF


def random_frames(rng):
    """Beacons of the protected access point, and frames with arbitrary fields around them."""
    t = np.arange(5000, WINDOWS * WINDOW_US, 102400)
    beacon = np.zeros(len(t), FRAME)
    beacon["t_us"], beacon["mac_us"], beacon["tsf_us"] = t, t, t + 10**9 + rng.integers(0, 90, len(t))
    beacon["ta"] = beacon["bssid"] = HOME
    beacon["ssid"], beacon["kind"], beacon["flags"], beacon["ie_len"] = NAME, 8, 0b111000, 230
    beacon["seq"], beacon["rssi"], beacon["len"] = np.arange(len(t)) % 4096, -50, 300
    n = 20 * WINDOWS
    other = np.zeros(n, FRAME)
    other["t_us"] = rng.integers(0, WINDOWS * WINDOW_US, n)
    other["mac_us"], other["tsf_us"] = other["t_us"], rng.integers(0, 2**40, n)
    other["ta"] = rng.choice([0, HOME, *range(1, 60)], n)
    other["bssid"] = rng.choice([0, HOME, HOME, HOME, 7, 8], n)
    other["ssid"] = rng.choice([0, 0, 0, NAME, 5], n)
    other["kind"] = rng.choice([0, 2, 4, 5, 8, 10, 11, 12, 13, 27, 28, 29, 32, 36, 40, 44], n)
    other["flags"], other["eapol"] = rng.integers(0, 64, n), rng.choice([0] * 40 + [1, 2, 3, 4, 5], n)
    other["ie_len"] = rng.integers(20, 400, n)
    other["seq"], other["rssi"] = rng.integers(-1, 4096, n), rng.integers(-95, -20, n)
    other["len"], other["nav"] = rng.integers(10, 1600, n), rng.integers(0, 400, n)
    f = np.concatenate([beacon, other])
    f["rate"], f["channel"] = rng.choice([10, 60, 540, 1500], len(f)), 1
    return f[np.argsort(f["t_us"], kind="stable")]


@unittest.skipUnless(shutil.which(os.environ.get("CC", "gcc")), "no C compiler")
class Engines(unittest.TestCase):
    def test_random_frames(self):
        f = random_frames(np.random.default_rng(3))
        network = protected_network(f, TRAIN_WINDOWS * WINDOW_US)
        self.assertEqual(network, (HOME, NAME))
        with TemporaryDirectory() as d:
            np.save(Path(d) / "frames.npy", f)
            model, known, rows = run(build(Path(d)), Path(d) / "frames.npy", Path(d) / "out.bin")
        ours = f[belongs(f, network)]
        edges = np.searchsorted(ours["t_us"], np.arange(WINDOWS + 1) * WINDOW_US)
        extractor = Extractor()
        sums = [
            extractor.window(ours[edges[w] : edges[w + 1]], w * WINDOW_US, learning=w < TRAIN_WINDOWS)
            for w in range(WINDOWS)
        ]
        x, score, threshold = python_side(np.array(sums, SUMS), Factory.load(FACTORY))
        self.assertEqual(known["count"], len(extractor.known))
        np.testing.assert_allclose(rows["x"], x, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(rows["score"], score, atol=0.1)  # an INT8 input may round the other way
        self.assertAlmostEqual(float(model["threshold"]), threshold, delta=0.02)


if __name__ == "__main__":
    unittest.main()
