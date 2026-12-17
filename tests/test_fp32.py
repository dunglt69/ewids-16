"""Check the EWIDS-16 FP32 build without reopening any datasets or serial devices."""

import hashlib
import json
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/fp32"
STUDY = ROOT / "results/robustness/normal_only"


class Fp32ReleaseTests(unittest.TestCase):
    def test_export(self):
        export = json.loads((OUT / "calibration.json").read_text())
        lock = json.loads((STUDY / "lock.json").read_text())
        (frozen,) = [
            row
            for row in lock["rows"]
            if row["protocol"] == "seed42" and row["model"] == "EWIDS FP32"
        ]
        self.assertEqual(export["model"], "EWIDS-16 FP32")
        self.assertEqual(export["shape"], [16, 16, 8, 16, 16])
        self.assertEqual(export["seed"], 42)
        self.assertEqual(export["n_fit"], frozen["n_fit"])
        self.assertEqual(export["n_cal"], frozen["n_cal"])
        self.assertEqual(export["calibration_sha256"], frozen["calibration_sha256"])
        self.assertEqual(export["tau_fp32"], float(np.float32(export["tau"])))

        header = (
            ROOT / "firmware/components/ewids_core/include/ewids_fp32.h"
        ).read_text()
        self.assertEqual(
            hashlib.sha256(header.encode()).hexdigest(), export["header_sha256"]
        )
        for field, key in [("TAU", "tau_fp32"), ("GATE", "gate_fp32")]:
            token = re.search(rf"#define FP32_{field} (.+)f", header)
            self.assertIsNotNone(token)
            self.assertEqual(float(np.float32(token[1])), export[key])

    def test_version_metadata(self):
        import ewids

        cmake = (ROOT / "firmware/CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('set(PROJECT_VER "1.0.3")', cmake)
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('version = "1.0.3"', pyproject)
        self.assertEqual(ewids.__version__, "1.0.3")
        citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        self.assertIn(f'version: "{ewids.__version__}"', citation.splitlines())
        self.assertFalse((ROOT / "results/h32").exists())

    def test_verification(self):
        ver = json.loads((OUT / "verification.json").read_text())
        self.assertTrue(ver["host_parity"]["parity_all_passed"])
        self.assertEqual(ver["host_parity"]["edge_passed"], 23)
        self.assertEqual(ver["host_parity"]["edge_total"], 23)
        self.assertTrue(ver["idf_build"]["build_ok"])
        self.assertGreater(ver["idf_build"]["app_bin_bytes"], 0)
        for forbidden in ("microkernel_cycles", "dualcore_avg_cycles", "total_core1_window_us"):
            self.assertNotIn(forbidden, ver["qemu"])
        for key in (
            "s16_pie_bitexact",
            "s8_pie_bitexact",
            "tv_parity_pass",
            "calibration_profile_pass",
            "rejection_storage_pass",
            "window_ssid_pass",
        ):
            self.assertTrue(ver["qemu"][key], msg=key)

    def test_alert_journal_build(self):
        v = json.loads((OUT / "alert_log_verification.json").read_text())
        self.assertTrue(v["host_parity"]["alert_log_pass"])
        self.assertTrue(v["qemu"]["alert_log_pass"])
        self.assertTrue(v["idf_build"]["build_ok"])
        self.assertLessEqual(v["idf_build"]["app_bin_bytes"], 0x1E0000)
        self.assertLess(v["idf_build"]["diram_used_bytes"], v["idf_build"]["diram_total_bytes"])

    def test_load(self):
        df = pd.read_csv(OUT / "raw_matrix.csv")
        self.assertEqual(list(df["case"]), ["idle", "mixed", "stress"])
        for row in df.itertuples():
            self.assertEqual(row.windows, 1200)
            self.assertEqual(row.win_us_n, row.windows)
            self.assertEqual(row.drops_end + row.shed_end + row.win_ovf_end, 0)
            self.assertTrue(0 < row.win_us_p95 <= row.win_us_max < 250000)

    def test_site_calibration_evidence(self):
        evidence = json.loads((OUT / "site_calibration.json").read_text())
        self.assertEqual(evidence["firmware"], "1.0.1")  # Version used for the archived UART run.
        self.assertRegex(evidence["app_sha256"], r"^[0-9a-f]{64}$")
        history = evidence["intermediate_shared_ssid_diagnostics"]
        attempts = evidence["live_recalibration"]
        self.assertTrue(history and attempts)
        for event in history:
            self.assertEqual(event["bad"], max(3, event["target"] // 10))
            self.assertLess(event["clean"], event["target"])
            self.assertEqual(event["last_flags"], event["seen_flags"])
            self.assertTrue(event["restored"])
        for event in attempts:
            self.assertEqual(event["evt"], "CAL_SAVED_NVS")
            self.assertTrue(event["ok"])
            self.assertEqual(event["clean"], 40)
            self.assertLess(event["bad"], 4)
            self.assertIn(event["shared"], range(41))
        self.assertEqual(evidence["last_rejection_after_restart"], history[-1])
        restored = evidence["after_restart"]
        self.assertEqual(restored["cal"], "LOCKED_CLEAN")
        self.assertEqual(restored["aps"], attempts[-1]["aps"])
        self.assertEqual(restored["mode"], 0)
        self.assertTrue(evidence["awake_after_uart_wake"])
        self.assertFalse(evidence["awake_after_9s"])
        replay = evidence["replay_rcal_24"]
        self.assertTrue(replay["cal_rejected_triggered"])
        self.assertEqual(sum(replay[k] for k in ("tp", "fp", "tn", "fn")), replay["windows"])

    def test_device_decisions(self):
        parity_path = OUT / "parity.json"
        self.assertTrue(
            parity_path.exists(),
            "Missing ESP32-S3 UART replay parity.json: restore the reviewed artifact for this firmware revision.",
        )
        records = json.loads(parity_path.read_text())
        export = json.loads((OUT / "calibration.json").read_text())
        summary = pd.read_csv(STUDY / "summary.csv").set_index(
            ["protocol", "split", "model"]
        )
        cal = records["calibration"]
        self.assertEqual(cal["fp"], export["cal_fp"])
        self.assertEqual(cal["mismatches"], 0)
        for split, label in [("dev", "Dev"), ("vault", "Test")]:
            row = records[split]
            old = summary.loc["seed42", label, "EWIDS-16 original rule"]
            self.assertEqual(sum(row[k] for k in ("tp", "tn", "fp", "fn")), row["n"])
            self.assertEqual(row["mismatches"], 0)
            self.assertLessEqual(row["fp"], int(old.fp))
            self.assertGreaterEqual(row["f1"] + 1e-12, float(old.f1))
            self.assertGreater(row["median_infer_us"], 0)
