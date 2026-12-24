"""Turn Wi-Fi frames into 16 numbers per window of 250 ms.

Three steps:

1. `frames_from_csv` reads AWID3 and keeps only what an ESP32-S3 could have received.
2. `Extractor.window` adds up the frames of one window (`SUMS`). It needs no learned values.
3. `features` turns these sums into the 16 features. It uses `Usual`, the learned habits of the network, to steady
   the ratios of windows that hold only a few frames.

This module is the reference for `firmware/components/ewids_core`. Both sides use the same 48-byte frame record,
count time in whole microseconds, identify addresses by the same 32-bit hash and keep tables of the same size, so
`tools/verify_features.py` can compare them window by window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

WINDOW_US = 250_000
WINDOW_SEC = WINDOW_US / 1e6
BIN_US = 10_000  # frames are counted in steps of 10 ms for the signal processing
BINS = WINDOW_US // BIN_US
RING = 64  # the last 640 ms, one block of the Fourier and Haar transforms
KINDS = 48  # management, control and data frames with 16 subtypes each
# Beacons and the frames that start or end a connection: association and reassociation with their answers,
# disassociation, authentication, deauthentication. The attacks need them, the everyday use of a network hardly does.
CONNECTION = (0x00, 0x01, 0x02, 0x03, 0x08, 0x0A, 0x0B, 0x0C)
NO_CONTENT = 0x04  # this bit of the subtype marks a data frame without content (Null frame)

AWID3_SCENARIOS = ("Deauth", "Disas", "(Re)Assoc", "Rogue_AP", "Evil_Twin")

EWIDS_16_FEATURES = [
    # Management frames
    "deauth_disas_rate",
    "mgmt_subtype_entropy",
    "subtype_js_divergence",
    "unprot_bcast_score",
    # Integrity of the access points
    "seq_gap_ratio",
    "ie_rsn_mismatch",
    "tsf_clock_skew",
    "mac_ssid_cardinality",
    # Signal processing
    "rssi_dual_iir_res",
    "beacon_fft_comb_ratio",
    "haar_dwt_burst_ratio",
    "psd_spectral_flatness",
    # Medium use and handshake
    "nav_airtime_ratio",
    "rf_airtime_util",
    "mgmt_retry_ratio",
    "eapol_handshake_asym",
]

# One received frame as the firmware stores it (`ewids_frame_t`). Zero hashes mean "absent".
FRAME = np.dtype(
    [
        ("t_us", "<u8"),
        ("tsf_us", "<u8"),
        ("mac_us", "<u4"),
        ("ta", "<u4"),
        ("bssid", "<u4"),
        ("ssid", "<u4"),
        ("len", "<u2"),
        ("rate", "<u2"),  # 100 kbit/s
        ("nav", "<u2"),
        ("ie_len", "<u2"),
        ("seq", "<i2"),  # -1 when the frame has none
        ("rssi", "i1"),
        ("kind", "u1"),  # type << 4 | subtype
        ("flags", "u1"),
        ("eapol", "u1"),  # 0 none, 1 to 4 handshake message, 5 other
        ("channel", "u1"),  # on which it was received
        ("home", "u1"),  # channel that a beacon announces, unused here
    ]
)
# No feature uses POWER_SAVE. It stays in the record, so that old recordings keep their meaning.
RETRY, POWER_SAVE, PROTECTED, BROADCAST, PMF, ELEMENTS = (1 << i for i in range(6))

# What one window contributes before anything is known about the network (`ewids_sums_t`).
SUMS = np.dtype(
    [
        ("kinds", "<u2", KINDS),  # frames of every type and subtype
        ("data", "<u2"),  # data frames with content, without handshake messages
        ("open", "<u2"),  # of these, not encrypted
        ("checked", "<u2"),  # sequence numbers that could be compared with the one before
        ("gaps", "<u2"),  # of these, jumps
        ("retries", "<u2"),  # beacons and connection frames that were sent again
        ("farewell_all", "<u2"),  # deauthentication or disassociation sent to everybody
        ("message1", "<u2"),  # first message of the handshake, from the access point
        ("message2", "<u2"),  # second message, the answer of the station
        ("beacons", "<f4"),  # beacons and probe responses in the last 640 ms
        ("packets", "<f4"),  # all frames in the last 640 ms
        ("stranger", "<f4"),  # F6
        ("clock", "<f4"),  # F7
        ("addresses", "<f4"),  # F8
        ("level", "<f4"),  # F9
        ("comb", "<f4"),  # F10 before it is steadied
        ("haar", "<f4"),  # F11 before it is steadied
        ("flatness", "<f4"),  # F12 before it is steadied
        ("nav", "<f4"),  # F13
        ("airtime", "<f4"),  # F14
    ]
)

RAW_CSV_COLUMNS = [
    "frame.len",
    "frame.time_relative",
    "radiotap.length",
    "wlan.bssid",
    "wlan.duration",
    "wlan.fc.protected",
    "wlan.fc.pwrmgt",
    "wlan.fc.retry",
    "wlan.fc.subtype",
    "wlan.fc.type",
    "wlan.fixed.timestamp",
    "wlan.ra",
    "wlan.rsn.capabilities.mfpc",
    "wlan.seq",
    "wlan.ssid",
    "wlan.ta",
    "wlan.tag.length",
    "wlan_radio.data_rate",
    # `radiotap.dbm_antsignal` is unusable: 167 of the 227 files hold the sum of three antennas.
    "wlan_radio.signal_dbm",
    "wlan_rsna_eapol.keydes.msgnr",
    "eapol.type",
    "Label",
]

TABLE_SETS, TABLE_WAYS = 32, 4  # transmitters followed at once
KNOWN_APS = 16  # access points that carry the name of the network
UNIQUE_MAX = 384
PULL = 8.0  # imaginary frames of usual traffic added to every ratio
# Beacons come every 102.4 ms, at 9.77 Hz. With 1.5625 Hz per bin their rate and its first two harmonics
# fall on bins 6.25, 12.5 and 18.75. Each lies between two neighbours.
COMB_BINS = np.array([6, 7, 12, 13, 18, 19]) - 1


def fnv1a(data: bytes) -> int:
    """32-bit FNV-1a. Zero is reserved for "absent"."""
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h or 1


def _mac_bytes(text: str) -> bytes:
    """Six bytes, or none for the 46 damaged four-address frames that list two BSSIDs."""
    return bytes.fromhex(text.replace(":", "")) if len(text) == 17 else b""


def _hash_column(values: pd.Series, encode) -> np.ndarray:
    """Hash every distinct text of a column once. Missing values become zero."""
    codes, names = pd.factorize(values)
    raw = [encode(n) for n in names]
    return np.array([fnv1a(b) if b else 0 for b in raw] + [0], dtype=np.uint32)[codes]


def _number(df: pd.DataFrame, column: str, default: float) -> np.ndarray:
    """A column as numbers, with a default for missing values."""
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(np.float64)
    return np.where(np.isfinite(values), values, default)


def element_lengths(values: pd.Series) -> np.ndarray:
    """Sum the tag lengths that Wireshark joins with hyphens, for example `7-8-4-52`."""
    codes, names = pd.factorize(values)
    sums = [sum(int(p) for p in str(n).split("-") if p.isdigit()) for n in names]
    return np.array([*sums, 0], dtype=np.int64)[codes]


def frames_from_csv(df: pd.DataFrame, origin_us: int = 0) -> np.ndarray:
    """Convert AWID3 rows to frame records, keeping only what an ESP32-S3 can observe.

    AWID3 was dissected with the network keys. The body of a protected frame is hidden here because a
    passive receiver without the keys cannot read it.
    """
    f = np.zeros(len(df), FRAME)
    t = np.rint(_number(df, "frame.time_relative", np.nan) * 1e6).astype(np.int64) - origin_us
    f["t_us"], f["mac_us"], f["channel"] = t, t & 0xFFFFFFFF, 1
    f["len"] = np.clip(_number(df, "frame.len", 64) - _number(df, "radiotap.length", 0), 10, 4096)
    f["rate"] = np.clip(np.rint(10 * _number(df, "wlan_radio.data_rate", 6)), 10, 65535)
    f["nav"] = np.clip(_number(df, "wlan.duration", 0), 0, 32767)
    f["seq"] = _number(df, "wlan.seq", -1)
    f["rssi"] = np.clip(_number(df, "wlan_radio.signal_dbm", -60), -127, 0)
    kind = _number(df, "wlan.fc.type", 3).astype(np.uint8) << 4 | _number(df, "wlan.fc.subtype", 0).astype(
        np.uint8
    )
    f["kind"] = kind
    f["ta"] = _hash_column(df["wlan.ta"], _mac_bytes)
    f["bssid"] = _hash_column(df["wlan.bssid"], _mac_bytes)
    f["ssid"] = _hash_column(df["wlan.ssid"], lambda text: str(text).encode())

    protected = _number(df, "wlan.fc.protected", 0) > 0
    elements = np.where(protected, 0, element_lengths(df["wlan.tag.length"]))
    beacon = (kind == 0x08) | (kind == 0x05)
    f["ie_len"] = np.where(beacon, np.minimum(elements, 65535), 0)
    f["tsf_us"] = np.where(beacon, np.clip(_number(df, "wlan.fixed.timestamp", 0), 0, 2.0**62), 0)
    message = _number(df, "wlan_rsna_eapol.keydes.msgnr", 0)
    f["eapol"] = np.where(
        df["eapol.type"].notna() & ~protected, np.where((message >= 1) & (message <= 4), message, 5), 0
    )
    f["flags"] = (
        RETRY * (_number(df, "wlan.fc.retry", 0) > 0)
        + POWER_SAVE * (_number(df, "wlan.fc.pwrmgt", 0) > 0)
        + PROTECTED * protected
        + BROADCAST * (df["wlan.ra"].to_numpy() == "ff:ff:ff:ff:ff:ff")
        + PMF * ((_number(df, "wlan.rsn.capabilities.mfpc", 0) > 0) & beacon & ~protected)
        + ELEMENTS * (f["ie_len"] > 0)
    )
    return f


def protected_network(f: np.ndarray, learn_us: int) -> tuple[int, int]:
    """Address and name of the access point with the most beacons in the learning period."""
    beacons = f[(f["kind"] == 0x08) & (f["ssid"] != 0) & (f["t_us"] < learn_us)]
    if not len(beacons):
        raise ValueError("No named access point in the learning period")
    addresses, counts = np.unique(beacons["bssid"], return_counts=True)
    bssid = addresses[counts.argmax()]
    return int(bssid), int(beacons["ssid"][beacons["bssid"] == bssid][0])


def belongs(f: np.ndarray, network: tuple[int, int]) -> np.ndarray:
    """Frames that carry the address or the name of the protected access point."""
    bssid, ssid = network
    return (f["bssid"] == bssid) | (f["ta"] == bssid) | ((f["ssid"] != 0) & (f["ssid"] == ssid))


class _Transmitter:
    """What is remembered about one sender. The signal level survives a gap in the reception, the rest does not."""

    __slots__ = ("fast", "median", "rx_us", "seq", "slow", "tsf_us", "visit")

    def __init__(self):
        self.visit = -1
        self.median = None


class Extractor:
    """Follow the protected network frame by frame and add up every window."""

    def __init__(self):
        self.tables = [{} for _ in range(TABLE_SETS)]
        self.known: dict[int, list] = {}  # BSSID: [element length, PMF votes, SSID]
        self.packets = np.zeros(RING)
        self.beacons = np.zeros(RING)
        self.hann = np.hanning(RING)
        self.visit = 0
        self.new_visit = True

    def start_visit(self) -> None:
        """Call after a gap in the reception. Counters and clocks are compared again from here on."""
        self.visit += 1
        self.new_visit = True

    def _transmitter(self, address: int) -> _Transmitter:
        """Find a sender. In a full set the one that has been silent longest makes room."""
        ways = self.tables[address & (TABLE_SETS - 1)]
        state = ways.pop(address, None)
        if state is None:
            if len(ways) == TABLE_WAYS:
                del ways[next(iter(ways))]
            state = _Transmitter()
        ways[address] = state  # the last key is the most recently heard
        if state.visit != self.visit:
            state.visit = self.visit
            state.seq = -1
            state.tsf_us = 0
        return state

    def _stranger(self, frame, learning: bool) -> float:
        """Compare a beacon with the known access point of the same address.

        An unknown address under the name of the network is a second access point that was not there while
        learning: one, plus its difference from the known one. A lost PMF bit adds one more.
        """
        length, pmf = int(frame["ie_len"]), bool(frame["flags"] & PMF)
        bssid, ssid = int(frame["bssid"]), int(frame["ssid"])
        own = self.known.get(bssid)
        value = 0.0
        if own is None and learning and len(self.known) < KNOWN_APS:
            own = self.known[bssid] = [length, 0, ssid]
        elif like := own or next((r for r in self.known.values() if ssid and r[2] == ssid), None):
            value = (own is None) + abs(length - like[0]) / max(like[0], 20) + (like[1] > 0 and not pmf)
        if learning and own is not None:  # one step towards the median
            own[0] += int(np.sign(length - own[0]))
            own[1] = max(-32767, min(32767, own[1] + (1 if pmf else -1)))
        return value

    def window(self, f: np.ndarray, start_us: int, learning: bool = False) -> np.ndarray | None:
        """Sums over the frames of one window, or None when it is empty. Access points are learned on request."""
        bins = np.minimum((f["t_us"].astype(np.int64) - start_us) // BIN_US, BINS - 1)
        kind = f["kind"].astype(np.int64)
        beacon_like = (kind == 0x08) | (kind == 0x05)
        for ring, chosen in ((self.packets, bins), (self.beacons, bins[beacon_like])):
            ring[:-BINS] = ring[BINS:]
            ring[-BINS:] = np.bincount(chosen, minlength=BINS)
            if self.new_visit:
                ring[:-BINS] = ring[-BINS:].mean()
        self.new_visit = False
        if len(f) == 0:
            return None

        s = np.zeros((), SUMS)
        flags = f["flags"]
        farewell = (kind == 0x0C) | (kind == 0x0A)
        data = (kind >= 32) & (kind < KINDS) & (kind & NO_CONTENT == 0) & (f["eapol"] == 0)
        s["kinds"] = np.bincount(kind, minlength=KINDS)[:KINDS]
        s["data"], s["open"] = data.sum(), (data & (flags & PROTECTED == 0)).sum()
        s["retries"] = (np.isin(kind, CONNECTION) & (flags & RETRY != 0)).sum()
        s["farewell_all"] = (farewell & (flags & BROADCAST != 0)).sum()
        s["message1"], s["message2"] = (f["eapol"] == 1).sum(), (f["eapol"] == 2).sum()
        distinct = [min(UNIQUE_MAX, len(np.unique(f[c][f[c] != 0]))) for c in ("ta", "bssid", "ssid")]
        s["addresses"] = np.log1p(distinct[0]) + 0.5 * np.log1p(distinct[1] + distinct[2])
        s["nav"] = min(2.0, f["nav"].astype(np.int64).sum() / WINDOW_US)
        s["airtime"] = min(2.0, np.sum(20 + 80 * f["len"].astype(np.float64) / f["rate"]) / WINDOW_US)

        gaps = checked = 0
        residual = skew = stranger = 0.0
        heard = f["ta"] != 0
        columns = ("ta", "bssid", "kind", "flags", "seq", "rssi", "tsf_us", "mac_us")
        for i, ta, bssid, k, flag, seq, rssi, tsf, rx in zip(
            np.flatnonzero(heard).tolist(), *(f[c][heard].tolist() for c in columns), strict=True
        ):
            t = self._transmitter(ta)
            if k >= 16:
                continue
            # A station counts all its frames together, so its numbers also jump when it transfers data.
            if seq >= 0 and (ta == bssid or k in CONNECTION):
                if t.seq >= 0:
                    step = (seq - t.seq) & 4095
                    checked += 1
                    gaps += (step == 0 and not flag & RETRY) or 8 < step < 4090
                t.seq = seq
            if ta == bssid:  # sent by an access point: follow its signal level
                if t.median is None:
                    t.median, t.fast, t.slow = [rssi, rssi], float(rssi), float(rssi)
                middle = sorted((*t.median, rssi))[1]
                t.median = [t.median[1], rssi]
                t.fast = 0.2 * middle + 0.8 * t.fast
                residual = max(residual, abs(middle - t.slow), abs(t.fast - t.slow))
                t.slow = 0.02 * middle + 0.98 * t.slow
            if k == 8:
                if tsf:
                    if t.tsf_us:
                        elapsed = (rx - t.rx_us) & 0xFFFFFFFF
                        step = tsf - t.tsf_us
                        if step < -500:
                            skew = max(skew, np.log10(1 - step))
                        elif 1000 < elapsed <= 1_500_000:
                            skew = max(skew, np.log10(1 + abs(step - elapsed) / 100))
                    t.tsf_us, t.rx_us = tsf, rx
                if flag & ELEMENTS:
                    stranger = max(stranger, self._stranger(f[i], learning))
        s["checked"], s["gaps"] = checked, gaps
        s["stranger"], s["clock"], s["level"] = stranger, skew, residual

        beacon_power, packet_power = self._spectrum(self.beacons), self._spectrum(self.packets)
        s["beacons"], s["packets"] = self.beacons.sum(), self.packets.sum()
        if beacon_power.sum() > 1e-9:
            s["comb"] = beacon_power[COMB_BINS].sum() / beacon_power.sum()
        s["haar"] = haar_detail_ratio(self.packets)
        mean_power = packet_power.mean()
        if mean_power > 1e-9:
            floor = 1e-6 * mean_power
            s["flatness"] = np.exp(np.log(packet_power + floor).mean()) / (mean_power + floor)
        return s

    def _spectrum(self, ring: np.ndarray) -> np.ndarray:
        """Power of the bins 1 to 32 after mean removal and a Hann window."""
        spectrum = np.fft.rfft((ring - ring.mean()) * self.hann)[1:]
        return spectrum.real**2 + spectrum.imag**2


def haar_detail_ratio(ring: np.ndarray) -> float:
    """Share of the signal energy in the first two levels of Haar detail."""
    x = ring - ring.mean()
    energy = float(x @ x)
    if energy <= 1e-9:
        return 0.0
    a = (x[0::2] + x[1::2]) / np.sqrt(2)
    d1 = (x[0::2] - x[1::2]) / np.sqrt(2)
    d2 = (a[0::2] - a[1::2]) / np.sqrt(2)
    return float(min(1.0, (d1 @ d1 + d2 @ d2) / energy))


@dataclass(frozen=True)
class Usual:
    """Habits of the protected network: the mix of its connection frames and the usual value of six ratios."""

    kinds: np.ndarray
    open: float
    gaps: float
    retries: float
    comb: float
    haar: float
    flatness: float


def usual(s: np.ndarray) -> Usual:
    """Learn the habits from the sums of the learning windows. Every frame counts the same."""

    def ratio(part, whole):
        return part.sum(dtype=np.float64) / max(1.0, whole.sum(dtype=np.float64))

    kinds = s["kinds"][:, CONNECTION].sum(axis=0, dtype=np.float64)
    seen = kinds + 0.1  # a type that never came must not count as impossible
    return Usual(
        kinds=seen / seen.sum(),
        open=ratio(s["open"], s["data"]),
        gaps=ratio(s["gaps"], s["checked"]),
        retries=ratio(s["retries"], kinds),
        comb=ratio(s["comb"] * s["beacons"].astype(np.float64), s["beacons"]),
        haar=ratio(s["haar"] * s["packets"].astype(np.float64), s["packets"]),
        flatness=ratio(s["flatness"] * s["packets"].astype(np.float64), s["packets"]),
    )


def features(s: np.ndarray, u: Usual) -> np.ndarray:
    """The 16 features of every window, one row each.

    A ratio of two frames says little: one retry is already 50%. Therefore `PULL` imaginary frames with the usual
    value are added to every ratio. They decide while a window is nearly empty and vanish in a busy one.

    F2, F3 and F15 look at beacons and connection frames only (`CONNECTION`). How much the owners use their network
    changes from hour to hour and is no sign of an attack, so it must not move these features.
    """

    def steady(part, whole, value):
        return (part + PULL * value) / (whole + PULL)

    kinds = s["kinds"][:, CONNECTION].astype(np.float64)
    n = kinds.sum(axis=1)
    p = steady(kinds, n[:, None], u.kinds)
    middle = (p + u.kinds) / 2
    divergence = (p * np.log2(p / middle) + u.kinds * np.log2(u.kinds / middle)).sum(axis=1) / 2
    farewell = s["kinds"][:, [0x0A, 0x0C]].sum(axis=1, dtype=np.float64)
    asked = s["kinds"][:, [0x00, 0x02]].sum(axis=1, dtype=np.float64) + s["message1"]
    return np.column_stack(
        [
            farewell / WINDOW_SEC,
            -(p * np.log2(p)).sum(axis=1) / np.log2(len(CONNECTION)),
            np.clip(divergence, 0, 1),
            steady(s["open"], s["data"], u.open) + s["farewell_all"] / (farewell + PULL),
            steady(s["gaps"], s["checked"], u.gaps),
            s["stranger"],
            s["clock"],
            s["addresses"],
            s["level"],
            steady(s["comb"] * s["beacons"], s["beacons"], u.comb),
            steady(s["haar"] * s["packets"], s["packets"], u.haar),
            steady(s["flatness"] * s["packets"], s["packets"], u.flatness),
            s["nav"],
            s["airtime"],
            steady(s["retries"], n, u.retries),
            asked / (s["message2"] + 1.0),
        ]
    ).astype(np.float64)
