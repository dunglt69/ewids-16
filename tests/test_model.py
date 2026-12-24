"""Factory knowledge, learning, score and alarm."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_features import frames

from ewids import model as ewids
from ewids.features import PROTECTED, SUMS, Extractor, features, usual


def quiet_windows(rng, n):
    """Sums of a network with a few beacons and data frames per window."""
    e, rows = Extractor(), []
    for w in range(n):
        beacon = frames(rng.integers(2, 4), kind=8, ta=11, bssid=11, ssid=33)
        data = frames(rng.integers(0, 5), kind=40, ta=22, bssid=11, flags=PROTECTED)
        f = np.concatenate([beacon, data])
        f["t_us"] = w * 250_000 + np.sort(rng.integers(0, 250_000, len(f)))
        rows.append(e.window(f, w * 250_000, learning=True))
    return np.array(rows, SUMS)


def attacked(sums):
    """The same windows with sixty deauthentication frames each."""
    s = sums.copy()
    s["kinds"][:, 12] += 60
    s["farewell_all"] += 60
    return s


class Learning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        sessions = [quiet_windows(rng, 300) for _ in range(4)]
        cls.factory = ewids.make_factory([features(s, usual(s)) for s in sessions])
        cls.quiet, cls.later = quiet_windows(rng, 600), quiet_windows(rng, 600)

    def judge(self, m, sums):
        """Which windows lie above the threshold."""
        return m.score(features(sums, m.usual)) > m.threshold

    def test_separates_an_attack_from_normal_traffic(self):
        m, used = ewids.learn(self.quiet, self.factory)
        self.assertGreater(used.mean(), 0.97)
        self.assertGreaterEqual(m.threshold, self.factory.limit)
        self.assertLess(self.judge(m, self.later).mean(), 0.02)
        self.assertTrue(self.judge(m, attacked(self.later)).all())

    def test_attack_during_the_learning_time_is_left_out(self):
        mixed = self.quiet.copy()
        mixed[100:300] = attacked(mixed[100:300])
        m, used = ewids.learn(mixed, self.factory)
        self.assertFalse(used[100:300].any())
        self.assertTrue(self.judge(m, attacked(self.later)).all())
        self.assertLess(self.judge(m, self.later).mean(), 0.02)

    def test_too_little_normal_traffic(self):
        with self.assertRaises(ValueError):
            ewids.learn(self.quiet[:50], self.factory)

    def test_quantized_score(self):
        m, _ = ewids.learn(self.quiet, self.factory)
        x = features(self.later, m.usual)
        for bits, error in ((16, 0.001), (8, 0.1)):
            np.testing.assert_allclose(m.quantized(bits)[0](x), m.score(x), atol=error)
        self.assertEqual(m.quantized(8)[1], 452)
        with self.assertRaises(ValueError):
            m.quantized(4)

    def test_factory_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "factory.json"
            self.factory.save(path)
            again = ewids.Factory.load(path)
        np.testing.assert_array_equal(again.spread, self.factory.spread)
        self.assertEqual(again.limit, self.factory.limit)


class Watch(unittest.TestCase):
    def test_one_extreme_second_is_forgiven(self):
        excess = np.full(400, -1.0)
        excess[10:14] = 100
        level, alarm = ewids.watch(excess)
        self.assertEqual((level.max(), level[-1], alarm.any()), (4, 0, False))

    def test_lasting_attack_starts_and_ends_quickly(self):
        _, alarm = ewids.watch(np.r_[np.full(1000, 3.0), np.full(100, -1.0)])
        self.assertEqual(np.flatnonzero(alarm)[[0, -1]].tolist(), [4, 1000 + ewids.QUIET - 2])

    def test_slow_attack_is_one_alarm(self):
        excess = np.tile(np.r_[np.ones(2), -np.ones(22)], 40)  # half a second out of every six
        _, alarm = ewids.watch(np.r_[excess, -np.ones(400)])
        on = np.flatnonzero(alarm)
        self.assertTrue(6 < on[0] / 4 < 60)
        self.assertEqual(len(on), on[-1] - on[0] + 1)  # no gap
        self.assertLess((on[-1] - len(excess)) / 4, 12)

    def test_an_old_event_does_not_slow_down_the_end(self):
        for odd, pause, attack in ((3, 60, 8), (3, 100, 8), (4, 100, 20), (3, 120, 200)):
            before = np.r_[np.ones(odd), np.full(pause, -1.0)]
            _, alarm = ewids.watch(np.r_[before, np.full(attack, 3.0), np.full(400, -1.0)])
            last = np.flatnonzero(alarm)[-1] - len(before) - attack
            self.assertEqual(last, ewids.QUIET - 2)


if __name__ == "__main__":
    unittest.main()
