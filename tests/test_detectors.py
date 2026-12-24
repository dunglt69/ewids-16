"""The eleven comparison detectors on artificial data."""

import unittest

import numpy as np

from ewids.detectors import MODELS, NETS, fit, histories


class Detectors(unittest.TestCase):
    def test_shifted_windows_score_higher(self):
        rng = np.random.default_rng(42)
        for name in MODELS[1:]:
            with self.subTest(model=name):
                x, t = rng.normal(size=(1200, 16)), rng.normal(size=(256, 16))
                t[128:] += 12
                if name == "LSTM-AE":
                    x, t = histories(x), histories(t)
                m = fit(name, x, 42)
                if name in NETS:
                    self.assertTrue(11 <= len(m.loss) <= 100)
                    np.testing.assert_allclose(m.train.mean(), min(m.loss), rtol=2e-5)
                y = m.predict(t)
                self.assertTrue(np.isfinite(m.train).all())
                self.assertGreater(np.median(y[144:]), np.median(y[:128]))
                np.testing.assert_allclose(y[:100], m.predict(t[:100]), atol=1e-5, rtol=1e-4)

    def test_scoring_does_not_change_the_model(self):
        x = np.random.default_rng(7).normal(size=(1200, 16))
        for model in ("HBOS", "ECOD", "LOF", "kNN"):
            detector = fit(model, x)
            before, tail = detector.train.copy(), detector.predict(x[:10])
            detector.predict(np.full((80, 16), 1e5))
            np.testing.assert_array_equal(before, detector.train)
            np.testing.assert_array_equal(tail, detector.predict(x[:10]))

    def test_stops_after_ten_stale_epochs(self):
        result = fit("SVDD", np.zeros((300, 16)), 42)
        self.assertEqual(len(result.loss), 11)
        self.assertEqual(len(set(result.loss)), 1)

    def test_history_pads_only_the_start_of_a_recording(self):
        x = np.arange(144).reshape(9, 16)
        np.testing.assert_array_equal(histories(x)[0], np.repeat(x[:1], 8, axis=0))
        np.testing.assert_array_equal(histories(x)[-1], x[1:])

    def test_ecod_takes_the_largest_of_three_sums(self):
        x = np.random.default_rng(1).exponential(size=(1200, 16))  # skewed to the right
        detector = fit("ECOD", x)
        low, high = detector.predict(np.zeros((1, 16)))[0], detector.predict(np.full((1, 16), 50.0))[0]
        self.assertAlmostEqual(low, 16 * np.log(1201))
        self.assertAlmostEqual(high, 16 * np.log(1201))
        self.assertLess(detector.predict(np.median(x, axis=0)[None])[0], 16)


if __name__ == "__main__":
    unittest.main()
