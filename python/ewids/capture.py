"""Read the AWID3 CSV recordings and write one row per window of 250 ms.

Each scenario folder (for example `1.Deauth`) holds one continuous recording cut into numbered CSV files. The parts
are joined in index order and converted to the frame record of the firmware. The frames of the protected network then
pass once, in time order, through a single `Extractor`. A window is an attack when any frame in it carries an attack
label, also one of another network.

Two files hold the result: `windows.npy` with the sums of every window, from which the experiments start, and
`windows.parquet` with the 16 features and the label, for reading with other tools.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ewids.features import (
    AWID3_SCENARIOS,
    EWIDS_16_FEATURES,
    RAW_CSV_COLUMNS,
    SUMS,
    WINDOW_SEC,
    WINDOW_US,
    Extractor,
    belongs,
    features,
    frames_from_csv,
    protected_network,
    usual,
)

TRAIN_WINDOWS = 1200
FILE_INDEX_RE = re.compile(r"(\d+)\.csv$")
# `frame.time_epoch` is written in whole seconds in 167 of the 227 files. This column is not.
TIME_COLUMN = "frame.time_relative"
SIGNAL_COLUMN = "wlan_radio.signal_dbm"
SCOPE = "one network"


@dataclass(frozen=True)
class Capture:
    """One continuous recording and its CSV parts in the right order."""

    scenario: str
    files: tuple[Path, ...]


def discover_captures(csv_root: Path) -> list[Capture]:
    """Find one recording per scenario folder (`<n>.<Scenario>`), parts sorted by index."""
    found = {}
    for folder in Path(csv_root).iterdir():
        scenario = folder.name.split(".", 1)[-1]
        parts = [p for p in folder.glob("*.csv") if FILE_INDEX_RE.search(p.name)] if folder.is_dir() else []
        if scenario in AWID3_SCENARIOS and parts:
            parts.sort(key=lambda p: int(FILE_INDEX_RE.search(p.name)[1]))
            found[scenario] = Capture(scenario, tuple(parts))
    return [found[name] for name in AWID3_SCENARIOS if name in found]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Hash of a file, read in pieces of one megabyte."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def read_capture(capture: Capture) -> tuple[np.ndarray, np.ndarray, int]:
    """Frame records, labels (1 attack, 0 normal, -1 missing) and the number of undated rows."""
    frames, labels, undated = [], [], 0
    for path in capture.files:
        df = pd.read_csv(path, usecols=lambda c: c in RAW_CSV_COLUMNS, low_memory=False)
        if missing := set(RAW_CSV_COLUMNS) - set(df.columns):
            raise ValueError(f"{path.name} lacks columns {sorted(missing)}")
        dated = pd.to_numeric(df[TIME_COLUMN], errors="coerce").notna()
        undated += int((~dated).sum())
        df = df[dated]
        frames.append(frames_from_csv(df))
        labels.append(np.where(df.Label.isna(), -1, df.Label != "Normal").astype(np.int8))
    f, y = np.concatenate(frames), np.concatenate(labels)
    order = np.argsort(f["t_us"], kind="stable")
    f, y = f[order], y[order]
    f["t_us"] -= f["t_us"][0]
    f["mac_us"] = f["t_us"] & 0xFFFFFFFF
    return f, y, undated


def split_windows(frames: np.ndarray):
    """Yield (window number, slice) for every window from the first to the last, empty ones included."""
    number = (frames["t_us"] // WINDOW_US).astype(np.int64)
    edges = np.searchsorted(number, np.arange(number[-1] + 2))
    for w, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        yield w, slice(int(a), int(b))


def build_capture_windows(
    capture: Capture, frame_dir: Path | None = None
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Features with labels, sums, and a summary of one recording. The first 300 s teach the usual values."""
    start = time.perf_counter()
    frames, labels, undated = read_capture(capture)
    read_s = time.perf_counter() - start
    if frame_dir is not None:
        np.save(frame_dir / f"{capture.scenario}.npy", frames)

    start = time.perf_counter()
    network = protected_network(frames, TRAIN_WINDOWS * WINDOW_US)
    ours = belongs(frames, network)
    extractor = Extractor()
    rows, kept, ambiguous = [], [], []
    for w, part in split_windows(frames):
        sums = extractor.window(frames[part][ours[part]], w * WINDOW_US, learning=len(kept) < TRAIN_WINDOWS)
        if sums is None:
            continue
        kept.append(sums)
        y = labels[part]
        attack = bool((y == 1).any())
        if not attack and (y < 0).any():
            ambiguous.append(w)
        rows.append([w, w * WINDOW_SEC, int(ours[part].sum()), int(attack), float((y == 1).mean())])
    sums = np.array(kept, SUMS)
    extract_s = time.perf_counter() - start

    windows = pd.DataFrame(rows, columns=["win_id", "rel_time_s", "n_pkts", "is_attack", "attack_pkt_frac"])
    windows[EWIDS_16_FEATURES] = features(sums, usual(sums[:TRAIN_WINDOWS]))
    windows.insert(0, "Scenario", capture.scenario)
    attacks = frames["t_us"][labels == 1]
    stats = {
        "scenario": capture.scenario,
        "files": len(capture.files),
        "frames": len(frames) + undated,
        "frames_of_the_network": int(ours.sum()),
        "network": network,
        "frames_without_time": undated,
        "frames_without_label": int((labels < 0).sum()),
        "ambiguous_windows": ambiguous,
        "windows": len(windows),
        "attack_windows": int(windows.is_attack.sum()),
        "duration_s": float(windows.rel_time_s.max() + WINDOW_SEC),
        "first_labelled_attack_s": float(attacks[0] / 1e6) if len(attacks) else None,
        "read_s": round(read_s, 3),
        "extract_s": round(extract_s, 3),
    }
    return windows, sums, stats


def build_all(csv_root: Path, out_dir: Path, jobs: int = 2) -> Path:
    """Write the windows, the frame records and a manifest with source hashes and settings."""
    out_dir = Path(out_dir)
    frame_dir = out_dir / "frames"
    frame_dir.mkdir(parents=True, exist_ok=True)
    captures = discover_captures(csv_root)
    if len(captures) != len(AWID3_SCENARIOS):
        raise FileNotFoundError(f"Expected {len(AWID3_SCENARIOS)} scenario folders under {csv_root}")
    parts = [p for c in captures for p in c.files]
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        results = list(pool.map(build_capture_windows, captures, [frame_dir] * len(captures)))
        hashes = list(pool.map(sha256_file, parts))
    path = out_dir / "windows.parquet"
    pd.concat([w for w, _, _ in results], ignore_index=True).to_parquet(path, index=False)
    np.save(out_dir / "windows.npy", np.concatenate([s for _, s, _ in results]))
    manifest = {
        "window_s": WINDOW_SEC,
        "time_column": TIME_COLUMN,
        "signal_column": SIGNAL_COLUMN,
        "learning_windows": TRAIN_WINDOWS,
        "scope": SCOPE,
        "captures": [s for _, _, s in results],
        "files": [
            {
                "scenario": p.parent.name.split(".", 1)[-1],
                "file": p.name,
                "bytes": p.stat().st_size,
                "sha256": h,
            }
            for p, h in zip(parts, hashes, strict=True)
        ],
        "windows_sha256": sha256_file(path),
        "sums_sha256": sha256_file(out_dir / "windows.npy"),
    }
    (out_dir / "windows_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    print(build_all(args.csv_root, args.output, args.jobs))


if __name__ == "__main__":
    main()
