"""Run every AWID3 window through the firmware engine on this computer and compare it with Python.

Both sides start from the same frame records, learn the same 1,200 windows with the factory knowledge of
`make_factory.py` and score all windows. The features must agree within one thousandth and every decision must be the
same.
"""

import argparse
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ewids import model as ewids
from ewids.benchmark import DEFAULT_OUT, recordings, threshold
from ewids.capture import TRAIN_WINDOWS, WINDOW_US
from ewids.features import CONNECTION, KNOWN_APS, features, protected_network
from ewids.features import EWIDS_16_FEATURES as F

CORE = Path("firmware/components/ewids_core")
FACTORY = DEFAULT_OUT / "factory.json"
TOLERANCE = 1e-3  # absolute, or relative for values above one
MODEL = np.dtype(  # `ewids_model_t`
    [("kinds", "<f4", len(CONNECTION)), ("usual", "<f4", 6), ("median", "<f4", 16), ("scale", "<f4", 16)]
    + [("step", "<f4", 16), ("pad", "V8"), ("weights", "i1", 256), ("threshold", "<f4"), ("end", "V12")]
)
AP = [("bssid", "<u4"), ("ssid", "<u4"), ("ie_len", "<u2"), ("pmf", "<i2")]
KNOWN = np.dtype([("ap", AP, KNOWN_APS), ("count", "<u4")])  # `ewids_known_t`
ROW = np.dtype([("window", "<u4"), ("x", "<f4", 16), ("score", "<f4"), ("cause", "<i4")])


def build(folder: Path, program: str = "run_engine") -> Path:
    """Compile a test program together with the engine of the firmware."""
    binary = folder / (program + (".exe" if os.name == "nt" else ""))
    sources = [f"firmware/tests/{program}.c", *map(str, sorted((CORE / "src").glob("*.c")))]
    flags = ["-std=c17", "-Wall", "-Wextra", "-Werror", "-O3", "-I", str(CORE / "include")]
    subprocess.run([os.environ.get("CC", "gcc"), *flags, *sources, "-lm", "-o", str(binary)], check=True)
    return binary


def run(binary: Path, frames: Path, output: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The model that the engine learned, the access points it knows, and one row per window."""
    f = np.load(frames, mmap_mode="r")
    network = protected_network(f, TRAIN_WINDOWS * WINDOW_US)
    command = [binary, frames, f.offset, *network, TRAIN_WINDOWS, output]
    subprocess.run(list(map(str, command)), check=True)
    raw = output.read_bytes()
    head = MODEL.itemsize
    known = np.frombuffer(raw, KNOWN, 1, head)[0]
    return np.frombuffer(raw, MODEL, 1)[0], known, np.frombuffer(raw, ROW, offset=head + KNOWN.itemsize)


def python_side(sums, factory):
    """The same steps in Python: float64 learning, INT8 score, threshold on the windows used."""
    m, used = ewids.learn(sums[:TRAIN_WINDOWS], factory)
    x = features(sums, m.usual)
    score = m.quantized(8)[0](x)
    return x, score, max(factory.limit, threshold(score[:TRAIN_WINDOWS][used]))


def compare(r, factory, model, _, rows):
    """One line of the summary, and the largest error of every feature."""
    x, score, tau = python_side(r.sums, factory)
    np.testing.assert_array_equal(rows["window"], np.arange(len(x)))
    error = np.abs(rows["x"] - x) / np.maximum(1, np.abs(x))
    outside = np.argwhere(error > TOLERANCE)
    for w, k in outside[:10]:
        print(f"  {r.name} window {w} {F[k]}: C {rows['x'][w, k]:.6g}, Python {x[w, k]:.6g}")
    different = ((score > tau) != (rows["score"] > model["threshold"]))[TRAIN_WINDOWS:]
    return {
        "capture": r.name,
        "windows": len(x),
        "features_outside_tolerance": len(outside),
        "threshold_python": tau,
        "threshold_c": float(model["threshold"]),
        "score_error_max": float(np.abs(rows["score"] - score).max()),
        "decisions_different": int(different.sum()),
    }, error.max(axis=0)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    found, factory = recordings(args.data), ewids.Factory.load(FACTORY)
    with tempfile.TemporaryDirectory() as d:
        binary = build(Path(d))
        with ThreadPoolExecutor(len(found)) as pool:
            jobs = [
                pool.submit(run, binary, args.data / "frames" / f"{r.name}.npy", Path(d) / f"{i}.bin")
                for i, r in enumerate(found)
            ]
            results = [compare(r, factory, *job.result()) for r, job in zip(found, jobs, strict=True)]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([row for row, _ in results])
    errors = pd.DataFrame({row["capture"]: e for row, e in results}, index=F)
    summary.to_csv(args.output / "host_c.csv", index=False)
    errors.to_csv(args.output / "host_c_features.csv", index_label="feature")
    print(summary.to_string(index=False))
    print(errors.to_string(float_format="{:.1e}".format))
    if summary[["features_outside_tolerance", "decisions_different"]].to_numpy().any():
        raise SystemExit("The two implementations disagree")


if __name__ == "__main__":
    main()
