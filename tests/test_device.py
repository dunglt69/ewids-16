"""Reading and checking the logs of the board."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from device_results import DONE, LIVE, RAW, check_replay, replay_times, rows


def raw(window, frames, x, alert=0):
    """One line of a replay log."""
    fields = ["Deauth", window, frames, *[240] * 13, 1, 3.0, 3.0, alert, *x]
    assert len(fields) == len(RAW)
    return "0.1 @RAW," + ",".join(map(str, fields)) + "\n"


class Logs(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(32).reshape(2, 16) / 7
        self.expected = {"Deauth": np.column_stack([self.x, [3.0, 3.0], [0, 1]])}

    def replay(self, *lines, done="0.2 @DONE,Deauth,9,5,0\n"):
        """Read and check a log made of the given lines."""
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.log"
            path.write_text("".join(lines) + done, encoding="ascii")
            table = rows(path, "RAW", RAW)
            return table, check_replay(table, rows(path, "DONE", DONE), self.expected)

    def test_agreement(self):
        table, check = self.replay(raw(0, 2, self.x[0]), raw(1, 3, self.x[1], 1))
        self.assertEqual(int(check.features_outside_tolerance[0] + check.decisions_different[0]), 0)
        self.assertAlmostEqual(replay_times(table).loc["whole_window", "median_us"], 4.0)

    def test_disagreement_is_counted(self):
        _, check = self.replay(raw(0, 2, self.x[0] + 0.01), raw(1, 3, self.x[1], 0))
        self.assertEqual(check.features_outside_tolerance[0], 16)
        self.assertEqual(check.decisions_different[0], 1)

    def test_incomplete_replay(self):
        first, second = raw(0, 2, self.x[0]), raw(1, 3, self.x[1], 1)
        with self.assertRaises(ValueError):
            self.replay(first)
        with self.assertRaises(ValueError):
            self.replay(first, second, done="0.2 @DONE,Deauth,9,6,0\n")
        with self.assertRaises(ValueError):
            self.replay(first, second, done="0.2 @DONE,Deauth,9,5,1\n")

    def test_cut_line(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.log"
            path.write_text("0.1 @LIVE,1,2,3\n", encoding="ascii")
            with self.assertRaises(ValueError):
                rows(path, "LIVE", LIVE)


if __name__ == "__main__":
    unittest.main()
