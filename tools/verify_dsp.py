"""Compare the FFT and Haar code of the firmware with NumPy, and with MATLAB when its output is present."""

import argparse
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from ewids.features import haar_detail_ratio


def reference(x):
    """The same quantities with NumPy."""
    spectrum = np.fft.fft((x - x.mean(axis=1, keepdims=True)) * np.hanning(64))
    return np.column_stack([spectrum.real, spectrum.imag, [haar_detail_ratio(r) for r in x]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("results/eda"))
    args = parser.parse_args()
    counts = json.loads((args.folder / "first_second.json").read_text())
    recorded = np.array([counts[k][-64:] for k in ("all", "beacon")], dtype=float)
    random = np.random.default_rng(42).poisson(3, size=(1000, 64)).astype(float)
    signals = {
        "awid3 all frames": recorded[:1],
        "awid3 beacons": recorded[1:],
        "1000 Poisson signals": random,
    }
    core = Path("firmware/components/ewids_core")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "run_dsp.exe"
        flags = ["-std=c17", "-Wall", "-Wextra", "-Werror", "-O3", "-I", str(core / "include")]
        sources = ["firmware/tests/run_dsp.c", str(core / "src/ewids_dsp.c")]
        subprocess.run([os.getenv("CC", "gcc"), *flags, *sources, "-lm", "-o", str(exe)], check=True)
        text = " ".join(map(str, np.concatenate(list(signals.values())).ravel()))
        out = subprocess.run([str(exe)], input=text, text=True, capture_output=True, check=True).stdout
    values = {"C": np.loadtxt(io.StringIO(out))}
    expected = reference(np.concatenate(list(signals.values())))
    matlab = args.folder / "matlab.csv"
    if matlab.exists():
        values["MATLAB"] = np.loadtxt(matlab, delimiter=",").T
    rows = []
    for source, v in values.items():
        start = 0
        for name, x in signals.items():
            part = slice(start, start + len(x))
            start += len(x)
            if start > len(v):
                break
            error = np.abs(v[part] - expected[part])
            # Single precision keeps about seven digits of the largest component of each spectrum.
            relative = (error[:, :-1].max(axis=1) / np.abs(expected[part, :-1]).max(axis=1)).max()
            rows.append(
                {
                    "source": source,
                    "signal": name,
                    "fft_relative": relative,
                    "haar_absolute": error[:, -1].max(),
                }
            )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    if (table[["fft_relative", "haar_absolute"]] > 1e-5).any(axis=None):
        raise SystemExit("The implementations disagree")
    table.to_csv(args.folder / "errors.csv", index=False)


if __name__ == "__main__":
    main()
