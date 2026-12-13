import unittest

import numpy as np
import pandas as pd
from ewids.features import FEATURE_POOL_32, RAW_CSV_COLUMNS, PacketWindowExtractor
from ewids.metrics import compute_detection_latency_ms, evaluate_predictions
from ewids.model import causal_median3_filter, causal_spike_filter


class Alignment(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"Scenario": ["A"] * 4, "seq_idx": [1, 0, 5, 6],
                                       "is_attack": [1, 0, 1, 0]}, index=[8, 8, 5, 1])
        self.scores = np.array([7, 0, 8, 1])

    def test_filters(self):
        np.testing.assert_allclose(causal_spike_filter(self.frame, self.scores), [5.25, 0, 8, 1])
        np.testing.assert_allclose(causal_median3_filter(self.frame, self.scores), [3.5, 0, 8, 4.5])

    def test_metrics(self):
        stats = evaluate_predictions(self.frame, self.scores, 4, set())
        self.assertEqual(stats["f1_raw"], 1)
        self.assertEqual(stats["episodes_total"], 2)
        self.assertEqual(stats["median_detect_latency_ms"], 250)
        with self.assertRaises(ValueError):
            compute_detection_latency_ms(self.frame, self.scores[:2])

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            evaluate_predictions(self.frame, self.scores, np.nan, set())

    def test_label_invariance(self):
        df = pd.DataFrame(0, index=range(12), columns=RAW_CSV_COLUMNS)
        df["frame.time_epoch"] = np.arange(len(df)) * .25
        df["frame.len"] = np.arange(len(df)) * 100 + 60
        df["wlan.fc.subtype"] = np.arange(len(df)) % 3
        for prefix in (0, 5):
            def extract(label, prefix=prefix):
                return PacketWindowExtractor().process_dataframe(df.assign(Label=label), prefix)
            a, b = extract("Normal"), extract("Other")
            self.assertTrue((a.is_attack != b.is_attack).all())
            np.testing.assert_allclose(a[list(FEATURE_POOL_32)], b[list(FEATURE_POOL_32)])


if __name__ == "__main__":
    unittest.main()
