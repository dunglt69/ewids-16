"""The reader of the alarm journal (`tools/read_alerts.py`), with a mocked serial port."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from read_alerts import records, request


def event(name, **fields):
    """One message of the board as bytes."""
    return b"@EWIDS_EVT:" + json.dumps({"evt": name, **fields}).encode() + b"\n"


class ReaderTests(unittest.TestCase):
    def test_live_telemetry_and_holes(self):
        port = Mock()
        port.read_until.side_effect = [
            b"@EWIDS_TELEM:{}\n",
            b"@EWIDS_EVT:{\n",
            event("LOG_RECORD", id=1),
            event("LOG_STATUS", newest=105, slots=64),
            event("LOG_RECORD", id=105, state="open"),
            event("LOG_MISSING"),
            event("LOG_RECORD", id=44),
            event("LOG_RECORD", id=103, state="incomplete"),
        ]
        status = request(port, "LOG:STATUS")
        rows = list(records(port, status, 2))
        self.assertEqual([(r["id"], r["state"]) for r in rows], [(105, "open"), (103, "incomplete")])
        self.assertEqual(
            [call.args[0] for call in port.write.call_args_list],
            [
                b"LOG:STATUS\n",
                b"LOG:READ:105\n",
                b"LOG:READ:104\n",
                b"LOG:READ:103\n",
            ],
        )

    def test_bounds_and_empty(self):
        port = Mock()
        self.assertEqual(list(records(port, {"newest": 0, "slots": 128}, None)), [])
        port.write.assert_not_called()
        port.read_until.return_value = event("LOG_MISSING")
        self.assertEqual(list(records(port, {"newest": 99, "slots": 2}, None)), [])
        self.assertEqual(port.write.call_count, 2)
        with self.assertRaises(ValueError):
            list(records(port, {"newest": -1, "slots": 2}, 1))

    def test_errors_are_not_empty_results(self):
        port = Mock()
        for name in ["LOG_UNAVAILABLE", "LOG_BUSY"]:
            port.read_until.return_value = event(name)
            with self.assertRaisesRegex(RuntimeError, name):
                request(port, "LOG:STATUS")
        with self.assertRaises(TimeoutError):
            request(port, "LOG:STATUS", timeout=0)


if __name__ == "__main__":
    unittest.main()
