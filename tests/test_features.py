"""The feature extractor on hand-made frames, and the conversion of AWID3 rows."""

import unittest

import numpy as np
import pandas as pd

from ewids.features import (
    BROADCAST,
    ELEMENTS,
    EWIDS_16_FEATURES,
    FRAME,
    PMF,
    PROTECTED,
    RAW_CSV_COLUMNS,
    RETRY,
    SUMS,
    Extractor,
    belongs,
    element_lengths,
    features,
    fnv1a,
    frames_from_csv,
    protected_network,
    usual,
)


def frames(n, **fields):
    """Frame records with sensible defaults."""
    f = np.zeros(n, FRAME)
    f["rate"], f["len"], f["seq"], f["rssi"] = 60, 100, -1, -50
    for name, value in fields.items():
        f[name] = value
    return f


def beacons(t_us, seq, tsf_us, **fields):
    """Beacons of the protected access point."""
    settings = {"kind": 8, "ta": 11, "bssid": 11, "ssid": 33, "ie_len": 200, "flags": ELEMENTS | PMF}
    return frames(len(t_us), t_us=t_us, mac_us=t_us, seq=seq, tsf_us=tsf_us, **(settings | fields))


class Sums(unittest.TestCase):
    def test_steady_access_point_raises_nothing(self):
        s = Extractor().window(beacons([0, 102400, 204800], [1, 2, 3], [5000, 107400, 209800]), 0)
        self.assertEqual((s["gaps"], s["stranger"], s["level"], s["kinds"][8]), (0, 0, 0, 3))
        self.assertLess(s["clock"], 0.01)

    def test_copied_address_shows_in_clock_sequence_and_content(self):
        e = Extractor()
        e.window(beacons([0, 102400], [1, 2], [5000, 107400]), 0, learning=True)
        twin = beacons(
            [260000, 270000], [3, 900], [265000, 90], ie_len=[200, 100], flags=[ELEMENTS | PMF, ELEMENTS]
        )
        s = e.window(twin, 250000)
        self.assertEqual((s["checked"], s["gaps"]), (2, 1))
        self.assertGreater(s["clock"], 5)
        self.assertEqual(s["stranger"], 1.5)

    def test_second_access_point_under_our_name(self):
        e = Extractor()
        e.window(beacons([0, 102400], [1, 2], [5000, 107400]), 0, learning=True)
        copy = beacons([260000], [9], [77], ta=56, bssid=56)  # only the address differs
        self.assertEqual(e.window(copy, 250000)["stranger"], 1)
        clumsy = beacons([510000], [9], [77], ta=57, bssid=57, ie_len=90, flags=ELEMENTS)
        self.assertAlmostEqual(float(e.window(clumsy, 500000)["stranger"]), 2.55, places=6)

    def test_only_one_network_is_kept(self):
        home = beacons([0, 102400, 204800], [1, 2, 3], [0, 1, 2])
        neighbour = beacons([50000], [1], [0], ta=55, bssid=55, ssid=66)
        copy = beacons([60000], [1], [0], ta=56, bssid=56)
        station = frames(1, kind=40, ta=22, bssid=11)
        rts = frames(1, kind=27, ta=11)
        ack = frames(1, kind=29)
        f = np.concatenate([home, neighbour, copy, station, rts, ack])
        network = protected_network(f, 250000)
        self.assertEqual(network, (11, 33))
        self.assertEqual(belongs(f, network).tolist(), [True] * 3 + [False, True, True, True, False])
        with self.assertRaises(ValueError):
            protected_network(station, 250000)

    def test_new_visit_forgets_counters(self):
        e = Extractor()
        e.window(beacons([0], [1], [5000]), 0)
        e.start_visit()
        s = e.window(beacons([3_000_000], [2000], [900_000_000]), 3_000_000)
        self.assertEqual((s["checked"], s["clock"]), (0, 0))

    def test_access_points_are_learned_only_on_request(self):
        e = Extractor()
        e.window(beacons([0], [1], [1]), 0, learning=True)
        e.window(beacons([250000], [2], [2], bssid=77, ta=77, ie_len=20), 250000)
        self.assertEqual(list(e.known), [11])

    def test_empty_window(self):
        self.assertIsNone(Extractor().window(frames(0), 0))


class Features(unittest.TestCase):
    def of(self, s, learned):
        """Features of one window by name."""
        x = features(np.atleast_1d(s), usual(np.atleast_1d(learned)))[0]
        return dict(zip(EWIDS_16_FEATURES, x, strict=True))

    def test_rates(self):
        f = frames(4, kind=[12, 12, 40, 40], flags=[BROADCAST, BROADCAST, PROTECTED, 0], ta=5, bssid=6)
        s = Extractor().window(f, 0)
        x = self.of(s, np.zeros(1, SUMS))
        self.assertEqual(x["deauth_disas_rate"], 8)
        self.assertAlmostEqual(x["unprot_bcast_score"], 1 / 10 + 2 / 10)  # eight imaginary frames in each
        self.assertAlmostEqual(x["rf_airtime_util"], 4 * (20 + 800 / 6) / 250000, places=6)

    def test_one_odd_frame_counts_little_in_a_thin_window(self):
        busy = Extractor().window(frames(100, kind=11, ta=6, bssid=6), 0)
        lonely = Extractor().window(frames(1, kind=11, ta=6, bssid=6, flags=RETRY), 0)
        self.assertAlmostEqual(self.of(lonely, busy)["mgmt_retry_ratio"], 1 / 9)
        many = Extractor().window(frames(1000, kind=11, ta=6, bssid=6, flags=RETRY), 0)
        self.assertGreater(self.of(many, busy)["mgmt_retry_ratio"], 0.99)

    def test_usual_traffic_does_not_diverge(self):
        s = Extractor().window(frames(1000, kind=8, ta=6, bssid=6), 0)
        self.assertLess(self.of(s, s)["subtype_js_divergence"], 0.01)

    def test_using_the_network_looks_like_no_attack(self):
        """Nobody used the network while the device learned. Afterwards somebody does."""
        alone = beacons([0, 102400, 204800], [1, 2, 3], [0, 102400, 204800])
        data = frames(200, kind=40, ta=22, bssid=11, flags=PROTECTED | RETRY)
        asleep = frames(200, kind=44, ta=22, bssid=11)  # Null frames, never encrypted
        action = frames(
            50, kind=13, ta=22, bssid=11, flags=RETRY, seq=np.arange(50) * 40
        )  # prepare a transfer
        learned = Extractor().window(alone, 0)
        used = Extractor().window(np.concatenate([alone, data, asleep, action]), 0)
        self.assertEqual((used["data"], used["open"], used["retries"]), (200, 0, 0))
        quiet, busy = self.of(learned, learned), self.of(used, learned)
        for name in (
            "mgmt_subtype_entropy",
            "subtype_js_divergence",
            "unprot_bcast_score",
            "seq_gap_ratio",
            "mgmt_retry_ratio",
        ):
            self.assertAlmostEqual(busy[name], quiet[name])


class Conversion(unittest.TestCase):
    def rows(self, **fields):
        """Two AWID3 rows with the given fields, converted to frame records."""
        df = pd.DataFrame(np.nan, index=range(2), columns=RAW_CSV_COLUMNS).astype(object)
        df["frame.time_relative"] = [0.0, 0.5]
        for name, value in fields.items():
            df[name.replace("__", ".")] = value
        return frames_from_csv(df)

    def test_address_ssid_and_lengths(self):
        f = self.rows(
            wlan__fc__type=0,
            wlan__fc__subtype=8,
            wlan__ta="02:00:00:00:00:01",
            wlan__bssid=["02:00:00:00:00:01", "02:00:00:00:00:01,02:00:00:00:00:02"],
            wlan__ssid="Home",
            wlan__tag__length="7-8-4-52",
            frame__len=300,
            radiotap__length=56,
            wlan_radio__signal_dbm=-36,
        )
        self.assertEqual(f["ta"][0], fnv1a(bytes([2, 0, 0, 0, 0, 1])))
        self.assertEqual(f["bssid"][1], 0)  # a damaged frame lists two addresses
        self.assertEqual((f["ssid"][0], f["ie_len"][0], f["len"][0]), (fnv1a(b"Home"), 71, 244))
        self.assertEqual((f["rssi"][0], f["t_us"][1]), (-36, 500_000))

    def test_protected_body_is_hidden(self):
        f = self.rows(wlan__fc__type=2, wlan__fc__subtype=8, wlan__fc__protected=[0, 1], eapol__type=3)
        self.assertEqual(f["eapol"].tolist(), [5, 0])

    def test_element_lengths(self):
        self.assertEqual(element_lengths(pd.Series(["1-2-3", "42", np.nan])).tolist(), [6, 42, 0])


if __name__ == "__main__":
    unittest.main()
