"""Regression checks for the published model and matched timing tables."""

import json
import re
import struct
import unittest
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


class ReleaseEvidence(unittest.TestCase):
    def test_threshold_in_all_exports(self):
        blob = (ROOT / "artifacts/models/ewids16_v1.ewids").read_bytes()
        self.assertEqual(struct.unpack_from("<4sHHHHI", blob), (b"EW16", 1, 16, 16, 8, 1))
        self.assertEqual(len(blob), 16 + 36 + 192 + 2048 + 224 + 4)
        self.assertEqual(zlib.crc32(blob[:-4]), struct.unpack_from("<I", blob, len(blob)-4)[0])
        header = (ROOT / "firmware/components/ewids_core/include/ewids_model_weights.h").read_text()
        summary = json.loads((RESULTS / "ewids_benchmark_summary.json").read_text())
        for idx, key in enumerate(("tau_fp32", "tau_int16", "tau_int8", "cal_gate_int16"), 5):
            name = "CAL_GATE" if key == "cal_gate_int16" else key.upper()
            value = re.search(rf"#define EWIDS_{name}_F\s+([0-9.e+\-]+)f", header)
            self.assertIsNotNone(value)
            actual = struct.unpack_from("<f", blob, 16 + idx * 4)[0]
            self.assertEqual(actual, float(np.float32(value[1])))
            self.assertEqual(actual, float(np.float32(summary[key])))

    def test_timing_sources(self):
        quant = pd.read_csv(RESULTS / "ewids_quantization_study.csv")
        self.assertFalse(any(c.startswith("qemu_") and c.endswith("_us") for c in quant))
        self.assertNotIn("throughput_wins_per_sec", quant)
        ptq = quant[quant.variant.str.contains("PTQ")]
        self.assertEqual(len(ptq), 1)
        self.assertTrue(ptq.filter(regex="^qemu_").isna().all().all())
        profile = pd.read_csv(RESULTS / "device/board-scores105.csv").set_index("model")
        self.assertTrue(profile.index.is_unique)
        self.assertTrue(profile.tolerance_ok.eq(True).all())
        self.assertTrue(profile.n.eq(1544).all())
        np.testing.assert_allclose(profile.device_us_per_row * profile.n, profile.batch_us)
        for label in ("fp32", "int16", "int16_scalar", "int8", "int8_scalar"):
            self.assertGreater(profile.at[label, "device_us_per_row"], 0)
