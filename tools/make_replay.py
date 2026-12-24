"""Rebuild AWID3 frames around each attack onset as MAC bytes for the measurement build of the firmware.

The CSV files hold dissected fields, not raw frames. Each frame gets the header, SSID, element lengths, PMF
bit, TSF and handshake message that the CSV reports, and zeros elsewhere. The C parser must turn these bytes
back into the record that Python built from the CSV. The expected features go to a second file."""

import argparse
import struct
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ewids import model as ewids
from ewids.benchmark import recordings
from ewids.capture import TIME_COLUMN, TRAIN_WINDOWS, discover_captures
from ewids.features import (
    FRAME,
    RAW_CSV_COLUMNS,
    SUMS,
    WINDOW_US,
    Extractor,
    Usual,
    belongs,
    features,
    frames_from_csv,
    protected_network,
)
from verify_features import FACTORY, KNOWN, MODEL, build, python_side, run

PARTITION = 12 << 20
SEGMENT = np.dtype(
    [("name", "S16"), ("frames", "<u4"), ("bytes", "<u4"), ("whitening", "<f4", 256), ("network", "<u4", 2)]
    + [("model", MODEL), ("known", KNOWN), ("tail", "V12")]
)
if SEGMENT.itemsize != 1792:  # segment_t in firmware/main/replay.c
    raise ValueError("The segment header no longer matches the firmware")
KEY_INFO = {1: 0x008A, 2: 0x010A, 3: 0x13CA, 4: 0x030A}
BROADCAST = b"\xff" * 6


def address(text) -> bytes:
    """Six bytes of an address, zeros when the CSV holds none."""
    text = str(text)
    return bytes.fromhex(text.replace(":", "")) if len(text) == 17 else bytes(6)


def mac_bytes(row, f) -> bytes:
    """One frame as sent on air, without the FCS and cut after the last byte that the parser reads."""
    kind, subtype = f["kind"] >> 4, f["kind"] & 15
    ds = int(row.ds, 16) & 3 if isinstance(row.ds, str) else 0
    flags = (ds if kind == 2 else 0) | sum(
        bit for bit, field in ((0x08, 1), (0x10, 2), (0x40, 4)) if f["flags"] & field
    )
    header = bytes([kind << 2 | subtype << 4, flags]) + struct.pack("<H", f["nav"]) + address(row.ra)
    if kind == 1:
        return header + (address(row.ta) if f["ta"] else b"")
    header += address(row.ta)
    header += address(row.bssid) if kind == 0 or ds == 0 else bytes(6)
    header += struct.pack("<H", max(0, int(f["seq"])) << 4)
    if kind == 2:
        header += (bytes(6) if ds == 3 else b"") + (bytes(2) if subtype & 8 else b"")
        if f["eapol"] and not f["flags"] & 4:
            body = b"\xaa\xaa\x03\0\0\0\x88\x8e" + bytes([2, 3 if f["eapol"] < 5 else 0]) + bytes(3)
            return header + body + struct.pack(">H", KEY_INFO.get(int(f["eapol"]), 0))
        return header
    if f["flags"] & 4:
        return header
    ssid = b"" if pd.isna(row.ssid) else str(row.ssid).encode()
    if subtype in (0, 2, 4):
        return header + bytes({0: 4, 2: 10, 4: 0}[subtype]) + bytes([0, len(ssid)]) + ssid
    if subtype not in (5, 8):
        return header
    elements, left = [(0, ssid)], int(f["ie_len"]) - len(ssid)
    if f["flags"] & 16:
        rsn = struct.pack("<H4sH4sH4sH", 1, bytes(4), 1, bytes(4), 1, bytes(4), 0x00C0)
        elements.append((48, rsn))
        left -= len(rsn)
    if left < 0:
        raise ValueError("The element lengths do not hold the SSID and RSN elements")
    while left:
        elements.append((221, bytes(min(255, left))))
        left -= len(elements[-1][1])
    body = b"".join(bytes([i, len(e)]) + e for i, e in elements) if f["ie_len"] else b""
    return header + struct.pack("<QHH", f["tsf_us"], 100, 0x0011) + body


def read_segment(files, first_us, last_us):
    """Rows and frame records with first_us <= t < last_us, in the time order of `read_capture`."""
    columns = [*RAW_CSV_COLUMNS, "wlan.fc.ds"]
    starts = [pd.read_csv(p, usecols=[TIME_COLUMN], nrows=1).iloc[0, 0] for p in files]
    origin = pd.read_csv(files[0], usecols=[TIME_COLUMN])[TIME_COLUMN].min()
    parts = []
    for i, path in enumerate(files):
        if (starts[i] - origin) * 1e6 > last_us + 1e6:
            break
        if i + 1 < len(files) and (starts[i + 1] - origin) * 1e6 < first_us - 1e6:
            continue
        parts.append(pd.read_csv(path, usecols=columns, low_memory=False))
    df = pd.concat(parts, ignore_index=True)
    df = df[pd.to_numeric(df[TIME_COLUMN], errors="coerce").notna()]
    f = frames_from_csv(df, int(np.rint(origin * 1e6)))
    order = np.argsort(f["t_us"], kind="stable")
    keep = order[(f["t_us"][order] >= first_us) & (f["t_us"][order] < last_us)]
    return df.iloc[keep], f[keep]


def build_segment(job):
    """The frames around the first attack of one recording as MAC bytes, and the features Python expects."""
    capture, onset_window, before, after, whitening, network, model, known = job
    first = (onset_window - before) * WINDOW_US
    df, f = read_segment(capture.files, first, first + (before + after) * WINDOW_US)
    f["t_us"] -= first
    f["mac_us"] = f["t_us"]
    f = f[f["kind"] < 48]  # reserved frame types are never delivered by the radio
    rows = df.rename(columns={"wlan.fc.ds": "ds", "wlan.ra": "ra", "wlan.ta": "ta"})
    rows = rows.rename(columns={"wlan.bssid": "bssid", "wlan.ssid": "ssid"})[
        ["ds", "ra", "ta", "bssid", "ssid"]
    ]
    records = []
    for row, frame in zip(rows.itertuples(), f, strict=True):
        mac = mac_bytes(row, frame)
        head = struct.pack("<IHHhH", frame["t_us"], frame["len"], frame["rate"], frame["rssi"], len(mac))
        records.append(head + mac + bytes(-len(mac) % 4))
    data = b"".join(records)

    head = np.zeros(1, SEGMENT)
    head["name"], head["frames"], head["bytes"] = capture.scenario.encode(), len(f), len(data)
    head["whitening"], head["network"] = whitening, network
    head["model"], head["known"] = model, known

    # The same start state as on the board: known access points, everything else empty.
    extractor = Extractor()
    extractor.known = {
        int(a["bssid"]): [int(a["ie_len"]), int(a["pmf"]), int(a["ssid"])]
        for a in known["ap"][: known["count"]]
    }
    ours = f[belongs(f, network)]
    window = (ours["t_us"] // WINDOW_US).astype(int)
    sums = [extractor.window(ours[window == w], w * WINDOW_US) for w in range(before + after)]
    if any(s is None for s in sums):
        raise ValueError(f"An empty window in {capture.scenario}")
    expected = features(
        np.array(sums, SUMS), Usual(model["kinds"].astype(float), *model["usual"].astype(float))
    )
    return capture.scenario, head.tobytes() + data, data, f, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("build/replay"))
    parser.add_argument("--before", type=int, default=20, help="windows before the first attack window")
    parser.add_argument("--after", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    captures = {c.scenario: c for c in discover_captures(args.csv_root)}
    with tempfile.TemporaryDirectory() as d:
        engine, reader = build(Path(d)), build(Path(d), "run_parser")
        jobs, detectors = [], {}
        factory = ewids.Factory.load(FACTORY)
        for r in recordings(args.data):
            name = r.name
            frames = args.data / "frames" / f"{name}.npy"
            network = protected_network(np.load(frames, mmap_mode="r"), TRAIN_WINDOWS * WINDOW_US)
            model, known, _ = run(engine, frames, Path(d) / "model.bin")
            learned, _ = ewids.learn(r.sums[:TRAIN_WINDOWS], factory)
            factor = learned.whitening.T.astype("f4").ravel()
            detectors[name] = learned.quantized(8)[0], python_side(r.sums, factory)[2]
            onset_window = int(r.onset * 1e6 // WINDOW_US)
            span = (onset_window, args.before, args.after)
            jobs.append((captures[name], *span, factor, network, model, known))
        with ProcessPoolExecutor(len(jobs)) as pool:
            results = list(pool.map(build_segment, jobs))
        for name, _, data, f, _ in results:
            out = subprocess.run([str(reader)], input=data, capture_output=True, check=True).stdout
            parsed = np.frombuffer(out, FRAME)
            wrong = {c: int((parsed[c] != f[c]).sum()) for c in FRAME.names}
            print(
                name,
                len(f),
                "frames,",
                len(data),
                "bytes, fields that differ:",
                {k: v for k, v in wrong.items() if v},
            )
    image = b"EWR1" + struct.pack("<I", len(results)) + b"".join(r[1] for r in results)
    if len(image) > PARTITION:
        raise SystemExit(f"{len(image)} bytes do not fit the partition")
    (args.output / "replay.bin").write_bytes(image)
    expected = {}
    for name, _, _, _, x in results:
        predict, tau = detectors[name]
        score = predict(x)
        expected[name] = np.column_stack([x, score, score > tau])
    np.savez(args.output / "expected.npz", **expected)
    print(len(image), "bytes written")


if __name__ == "__main__":
    main()
