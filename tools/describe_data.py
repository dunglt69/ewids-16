"""Describe the AWID3 CSV files: frame types, missing fields, and the files damaged by a spreadsheet."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ewids.capture import discover_captures
from ewids.features import ELEMENTS, NO_CONTENT, PMF

FIELDS = [
    "frame.time_epoch",
    "frame.time_relative",
    "Label",
    "wlan.fc.type",
    "wlan.fc.subtype",
    "radiotap.dbm_antsignal",
    "wlan_radio.signal_dbm",
    "wlan.seq",
    "wlan.bssid",
    "wlan.rsn.capabilities.mfpc",
]
TYPES = {"management": 0, "control": 1, "data": 2}


def describe(path):
    """Counts of one CSV file."""
    a = pd.read_csv(path, usecols=FIELDS, dtype={"frame.time_epoch": str, "radiotap.dbm_antsignal": str})
    kind = pd.to_numeric(a["wlan.fc.type"], errors="coerce")
    signal, epoch = a["radiotap.dbm_antsignal"].dropna(), a["frame.time_epoch"].dropna()
    row = {
        "files": 1,
        # Three antennas are stored as `-36-41-36`. A spreadsheet reads that as a formula and keeps -113.
        "files_with_summed_rssi": int(not signal.str.contains(r"\d-").any()),
        "files_with_whole_second_epoch": int(not epoch.str.contains(r"\.").any()),
        "frames": len(a),
        "attack_frames": int((a.Label.notna() & (a.Label != "Normal")).sum()),
    }
    farewell = (kind == 0) & a["wlan.fc.subtype"].isin([10, 12])
    row["deauth_and_disassoc_frames"] = int(farewell.sum())
    row["deauth_and_disassoc_labelled_normal"] = int((farewell & (a.Label == "Normal")).sum())
    row |= {name: int((kind == value).sum()) for name, value in TYPES.items()}
    row["data_without_content"] = int(((kind == 2) & (a["wlan.fc.subtype"] % 8 >= NO_CONTENT)).sum())
    row["other"] = int((~kind.isin(TYPES.values())).sum())
    return row | {f"missing {c}": int(a[c].isna().sum()) for c in FIELDS}


def first_second(path):
    """Frames and beacons in 10 ms bins, the input of the FFT and Haar checks."""
    a = pd.read_csv(path, usecols=["frame.time_relative", "wlan.fc.type", "wlan.fc.subtype"])
    t = a["frame.time_relative"].to_numpy(float)
    edges = np.arange(101) * 0.01 + t[0]
    beacon = (a["wlan.fc.type"] == 0) & (a["wlan.fc.subtype"] == 8)
    inside = t < edges[-1]
    return {
        "all": np.histogram(t[inside], edges)[0].tolist(),
        "beacon": np.histogram(t[beacon & inside], edges)[0].tolist(),
    }


def traces(data):
    """Frames per second in the minute before and after the first attack frame, for the frames each attack uses."""
    kinds = {
        "association request": 0,
        "reassociation request": 2,
        "disassociation": 10,
        "deauthentication": 12,
    }
    rows = []
    for c in json.loads((data / "windows_manifest.json").read_text())["captures"]:
        f = np.load(data / "frames" / f"{c['scenario']}.npy", mmap_mode="r")
        t = f["t_us"] / 1e6 - c["first_labelled_attack_s"]
        near = f[(t >= -60) & (t < 60)]
        after = near["t_us"] / 1e6 >= c["first_labelled_attack_s"]
        beacon = (near["kind"] == 8) & (near["flags"] & ELEMENTS > 0)
        address, count = np.unique(near["bssid"][beacon & ~after], return_counts=True)
        own = address[count.argmax()]  # the access point with the most beacons
        name = near["ssid"][beacon & (near["bssid"] == own)][0]
        from_own, pmf = beacon & (near["bssid"] == own), near["flags"] & PMF > 0
        chosen = {label: near["kind"] == kind for label, kind in kinds.items()} | {
            "beacon with the name": beacon & (near["ssid"] == name),
            "beacon with the address and PMF": from_own & pmf,
            "beacon with the address, no PMF": from_own & ~pmf,
        }
        for label, m in chosen.items():
            lengths = near["ie_len"][m]
            size = int(np.median(lengths)) if "beacon" in label and len(lengths) else ""
            rows.append((c["scenario"], label, (m & ~after).sum() / 60, (m & after).sum() / 60, size))
    return pd.DataFrame(rows, columns=["capture", "frames", "before", "after", "median_element_bytes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"), help="folder written by ewids-extract")
    parser.add_argument("--output", type=Path, default=Path("results/eda"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    captures = discover_captures(args.root)
    files = [(c.scenario, p) for c in captures for p in c.files]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = pd.DataFrame(pool.map(describe, [p for _, p in files], chunksize=4))
    table = rows.groupby(pd.Series([c for c, _ in files], name="capture"), sort=False).sum()
    table.to_csv(args.output / "frames.csv")
    print(table.T.to_string())
    traces(args.data).to_csv(args.output / "attack_traces.csv", index=False, float_format="%.3f")
    deauth = next(c for c in captures if c.scenario == "Deauth")
    (args.output / "first_second.json").write_text(json.dumps(first_second(deauth.files[0])))


if __name__ == "__main__":
    main()
