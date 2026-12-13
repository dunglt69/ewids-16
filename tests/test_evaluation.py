"""Regression tests for leakage boundaries, ranking and deployment reports."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from ewids.baselines import copod_score, ecod_score, hbos_score
from ewids.fullbench import best_f1_threshold, thr_metrics
from ewids.model import causal_spike_filter
from ewids.tuned import blocked_dev

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from confirm_devices import compare
from matched_kernels import empirical


class EvaluationTests(unittest.TestCase):
    def test_entire_tied_groups_are_selected(self):
        labels = np.array([1, 0, 0, 1, 1])
        scores = np.array([1.0, 1.0, 1.0, 0.5, 0.5])
        actual = best_f1_threshold(labels, scores)
        best = max(thr_metrics(labels, scores, t)["f1"] for t in set(scores))
        self.assertEqual(thr_metrics(labels, scores, actual)["f1"], best)

    def test_purged_dev_is_separate_for_each_trace(self):
        df = pd.DataFrame(
            {"Scenario": ["a"] * 200 + ["b"] * 300, "seq_idx": list(range(200)) + list(range(300))}
        )
        early, late = blocked_dev(df)
        self.assertFalse((early & late).any())
        for key in df.Scenario.unique():
            mask = df.Scenario.eq(key).to_numpy()
            self.assertEqual(df.seq_idx[mask & late].min() - df.seq_idx[mask & early].max(), 61)

    def test_gap_resets_history_and_does_not_use_future(self):
        df = pd.DataFrame({"Scenario": ["a", "a", "a", "b"], "seq_idx": [1, 2, 5, 6]})
        first = causal_spike_filter(df, np.array([1.0, 5.0, 8.0, 12.0]))
        np.testing.assert_array_equal(first, [1.0, 4.0, 8.0, 12.0])
        changed = causal_spike_filter(df, np.array([1.0, 5.0, 8.0, 200.0]))
        np.testing.assert_array_equal(first[:-1], changed[:-1])

    def test_cached_histograms_match_originals_on_ties(self):
        rng = np.random.default_rng(8)
        x = np.round(rng.normal(size=(200, 16)), 1)
        y = np.vstack([x[:20], np.zeros(16), np.ones(16) * 9])
        for key, ref in [("HBOS", hbos_score), ("ECOD", ecod_score), ("COPOD", copod_score)]:
            np.testing.assert_allclose(empirical(x, np, key, 0)(y), ref(x, y))

    def test_equal_f1_cannot_mask_backend_flips(self):
        d = pd.DataFrame({"Scenario": ["a", "b", "c", "d"], "seq_idx": [1] * 4, "is_attack": [1, 1, 0, 0]})
        out = compare(
            "test", None, d, None, np.array([1.0, 0.0, 0.0, 1.0]), np.array([0.0, 1.0, 1.0, 0.0]), True
        )
        self.assertEqual(out["f1_cpu"], out["f1_gpu"])
        self.assertEqual(out["mismatches"], 4)
        self.assertFalse(out["ok"])
