"""Invariants of the normal-only calibration protocol."""

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from audit_normal_only import audit
from normal_only import ORIGINAL, cutoff, smooth


class NormalOnlyTests(unittest.TestCase):
    def test_h16_control_matches_frozen_study(self):
        repo = Path(__file__).resolve().parents[1]
        results = repo / "results"
        study = results / "robustness/normal_only"
        differences = audit(study, check=True)
        self.assertFalse(differences.pass_all.any())
        rebuild = json.loads(
            (results / "robustness/dev_only/train_only.json").read_text()
        )
        blob = (repo / "artifacts/models/ewids16_v1.ewids").read_bytes()
        self.assertEqual(hashlib.sha256(blob).hexdigest(), rebuild["binary_sha256"])
        frozen = json.loads((study / "lock.json").read_text())
        self.assertEqual(
            frozen["train_sha256"].lower(), rebuild["train_sha256"].lower()
        )
        (control,) = [
            row
            for row in frozen["rows"]
            if row["protocol"] == "seed42" and row["model"] == ORIGINAL
        ]
        self.assertEqual(control["tau"], rebuild["tau"])
        trace = json.loads((results / "device/parity_trace.json").read_text())
        for split in ("dev", "test"):
            self.assertEqual(trace[split]["tau"], control["tau"])
            self.assertEqual(trace[split]["C_mismatches"], 0)
            self.assertEqual(trace[split]["python_mismatches"], 0)

    def test_budget_is_maximally_sensitive_with_ties(self):
        rng = np.random.default_rng(3)
        for n in (1, 99, 100, 101, 698, 799):
            for scores in (np.arange(n), np.ones(n), rng.integers(-20, 20, size=n)):
                tau = cutoff(scores)
                self.assertLessEqual(np.sum(scores >= tau), n // 100)
                self.assertGreater(
                    np.sum(scores >= np.nextafter(tau, -np.inf)), n // 100
                )
                self.assertEqual(tau, cutoff(scores[::-1]))

    def test_invalid_calibration_rejected(self):
        for invalid in ([], [np.nan], [np.inf], [[1], [2]]):
            with self.assertRaises(ValueError):
                cutoff(invalid)

    def test_history_is_causal_and_resets(self):
        frame = pd.DataFrame(
            {"Scenario": ["A", "A", "A", "B"], "seq_idx": [0, 1, 3, 4]}
        )
        data = np.array([2.0, 10.0, 30.0, 80.0])
        # Filtered values [2, 8, 30, 80], second rolling mean 5.
        np.testing.assert_allclose(smooth(frame, data, 4), [2.0, 6.5, 30.0, 80.0])
        np.testing.assert_allclose(smooth(frame.iloc[:2], data[:2], 4), [2.0, 6.5])
