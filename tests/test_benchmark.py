"""Window boundaries, labels, thresholds and the analyses of the benchmark."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ewids.benchmark import BLOCK, Recording, alarms, bootstrap, evaluate, macro_f1, recordings, threshold
from ewids.capture import SCOPE, SIGNAL_COLUMN, TIME_COLUMN, Capture, build_capture_windows, sha256_file
from ewids.detectors import MODELS
from ewids.features import EWIDS_16_FEATURES, RAW_CSV_COLUMNS


class Calibration(unittest.TestCase):
    def test_strict_cutoff_and_delay(self):
        train = np.ones(1200)
        tau = threshold(train)
        y = np.array([0, 1, 1, 0])
        row, pred = evaluate(tau, np.array([1.0, 1.0, 2.0, 0.0]), y, 300.4)
        np.testing.assert_array_equal(pred, [0, 0, 1, 0])
        self.assertAlmostEqual(row["delay_s"], 0.35)
        self.assertAlmostEqual(row["macro_f1"], 0.5 * (4 / 5 + 2 / 3))
        self.assertEqual(row["missed"], 0)

    def test_linear_quantile(self):
        self.assertAlmostEqual(threshold(np.arange(1200)), 1199 * 0.995)

    def test_false_alarm_before_onset_is_not_a_hit(self):
        row, _ = evaluate(0.5, np.array([1.0, 0.0, 0.0]), np.array([0, 0, 1]), 300.5)
        self.assertEqual((row["fp"], row["fn"], row["missed"]), (1, 1, 1))
        self.assertTrue(np.isnan(row["delay_s"]))

    def test_invalid_scores_fail(self):
        with self.assertRaises(ValueError):
            threshold([0, np.nan])
        with self.assertRaises(ValueError):
            evaluate(0, np.array([np.inf, 0]), np.array([0, 1]), 300.25)


class Analyses(unittest.TestCase):
    def scores(self, alerts):
        """A score table in which EWIDS is right and the other detectors raise the given alerts."""
        n = 40 * BLOCK
        truth = np.repeat([0, 1], 20 * BLOCK)
        rows = []
        for model in MODELS:
            alert = truth if model == "EWIDS" else alerts
            rows.append(
                pd.DataFrame(
                    {
                        "model": model,
                        "capture": "A",
                        "seed": 42,
                        "win_id": np.arange(n) + 1200,
                        "truth": truth,
                        "alert": alert,
                    }
                )
            )
        return pd.concat(rows, ignore_index=True)

    def test_macro_f1(self):
        self.assertAlmostEqual(macro_f1(np.array([2, 1, 1, 0])), 0.5 * 2 * 2 / (2 * 2 + 1 + 1))

    def test_bootstrap_interval(self):
        same = bootstrap(self.scores(np.repeat([0, 1], 20 * BLOCK)), 50)
        self.assertTrue((same == 0).all(axis=None))
        worse = bootstrap(self.scores(np.tile([0, 1], 20 * BLOCK)), 50)
        self.assertTrue((worse.low > 0).all())

    def test_alarms_before_and_after_the_attack(self):
        score = np.zeros(200)
        score[[3, 10, 11]] = 9  # odd windows before the attack
        score[100:140] = 9
        scores = pd.DataFrame(
            {
                "model": "EWIDS",
                "capture": "A",
                "win_id": np.arange(200) + 1200,
                "score": score,
                "alert": score > 5,
            }
        )
        runs = pd.DataFrame({"model": ["EWIDS"], "capture": ["A"], "tau": [5.0]})
        r = Recording("A", None, (np.arange(200) >= 100).astype(int), 325.0)
        row = alarms(runs, scores, [r]).iloc[0]
        self.assertEqual((row.windows_above_before, row.alarms_before), (3, 0))
        self.assertAlmostEqual(
            row.delay_s, 1.25 - 0.25
        )  # one point of evidence was left from the odd windows


def rows(times, labels):
    """AWID3 rows of an access point that sends beacons."""
    frame = pd.DataFrame(0, index=range(len(times)), columns=RAW_CSV_COLUMNS)
    frame["wlan.ta"] = frame["wlan.bssid"] = frame["wlan.ra"] = "02:00:00:00:00:01"
    frame["wlan.fc.subtype"] = 8  # beacons
    frame["wlan.ssid"] = "Home"
    frame["wlan.tag.length"] = "4-8"
    frame[TIME_COLUMN] = times
    frame["Label"] = labels
    return frame


class Streaming(unittest.TestCase):
    def build(self, *parts):
        """Extract the windows of a recording that consists of the given parts."""
        with TemporaryDirectory() as tmp:
            paths = []
            for i, part in enumerate(parts):
                paths.append(Path(tmp) / f"part{i}.csv")
                part.to_csv(paths[-1], index=False)
            windows, _, meta = build_capture_windows(Capture("Deauth", tuple(paths)))
            return windows, meta

    def test_windows_follow_the_relative_time(self):
        windows, meta = self.build(rows([0.0, 0.25, 0.5, 0.75], ["Normal"] * 3 + ["Deauth"]))
        np.testing.assert_array_equal(windows.win_id, [0, 1, 2, 3])
        np.testing.assert_array_equal(windows.is_attack, [0, 0, 0, 1])
        self.assertEqual(meta["first_labelled_attack_s"], 0.75)

    def test_window_split_between_files_and_missing_labels(self):
        windows, meta = self.build(
            rows([0.0, 0.25], ["Normal"] * 2),
            rows([0.26, 0.49, 0.5, 0.75], ["Other", None, None, "Normal"]),
        )
        np.testing.assert_array_equal(windows.n_pkts, [1, 3, 1, 1])
        np.testing.assert_array_equal(windows.is_attack, [0, 1, 0, 0])
        self.assertEqual((meta["ambiguous_windows"], meta["frames_without_label"]), ([2], 2))

    def test_labels_never_change_the_features(self):
        times = np.arange(12) * 0.1
        a, b = (self.build(rows(times, label))[0] for label in ("Normal", "Other"))
        self.assertTrue((a.is_attack != b.is_attack).all())
        pd.testing.assert_frame_equal(a[EWIDS_16_FEATURES], b[EWIDS_16_FEATURES])

    def test_old_caches_are_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("windows.parquet", "windows.npy"):
                (root / name).touch()
            good = {
                "time_column": TIME_COLUMN,
                "signal_column": SIGNAL_COLUMN,
                "window_s": 0.25,
                "learning_windows": 1200,
                "scope": SCOPE,
            }
            good["windows_sha256"] = good["sums_sha256"] = sha256_file(root / "windows.npy")
            for name, value in (
                ("time_column", "frame.time_epoch"),
                ("signal_column", "radiotap.dbm_antsignal"),
                ("scope", "all networks"),
            ):
                (root / "windows_manifest.json").write_text(json.dumps(good | {name: value}))
                with self.assertRaisesRegex(ValueError, "do not match"):
                    recordings(root)


if __name__ == "__main__":
    unittest.main()
