"""Turn a log of `record_device.py` into tables: a replay is compared with Python, live monitoring is summarized."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ewids.features import EWIDS_16_FEATURES as F
from ewids.features import WINDOW_SEC

MHZ = 240
FORMATS = ["fp32", "int16", "int16_pie", "int8", "int8_pie"]
RAW = ["capture", "window", "frames", "parse", "add", "end"]
RAW += [f"{name}_{part}" for name in FORMATS for part in ("score", "product")]
RAW += ["kernels_agree", "score_fp32", "score_int8", "alert", *F]
LIVE = "window channel received frames dropped parse features score_cycles heap heap_min display".split()
LIVE += ["awake", "temp", "learning", "score", "above", "cause", "evidence", *F]
DONE = ["capture", "frames", "kept", "rejected"]
TASK = ["task", "core", "priority", "cpu_percent", "stack_left_B"]
TOLERANCE = 1e-3  # as tools/verify_features.py


def rows(path, tag, columns):
    """All messages of one kind, with the time at which the computer received them."""
    found = []
    for line in Path(path).read_text(encoding="ascii").splitlines():
        seconds, _, message = line.partition(" ")
        if message.startswith(f"@{tag},"):
            fields = message.split(",")[1:]
            if len(fields) != len(columns):
                raise ValueError(f"Incomplete {tag} message at {seconds} s")
            found.append([float(seconds), *fields])
    table = pd.DataFrame(found, columns=["seconds", *columns])
    return table.apply(lambda c: c if c.name in ("capture", "task", "state") else pd.to_numeric(c))


def check_replay(raw, done, expected):
    """Every frame parsed, every window present, the same features and decisions as Python."""
    if set(raw.capture) != set(expected) or done.set_index("capture").rejected.any():
        raise ValueError("Incomplete replay or rejected frames")
    checks = []
    for name, g in raw.groupby("capture"):
        want = expected[name]
        if len(g) != len(want) or g.frames.sum() != done.set_index("capture").kept[name]:
            raise ValueError(f"Missing windows or frames in {name}")
        x = g[F].to_numpy()
        error = np.abs(x - want[:, :16]) / np.maximum(1, np.abs(want[:, :16]))
        received = int(done.set_index("capture").frames[name])
        checks.append(
            {
                "capture": name,
                "windows": len(g),
                "frames": received,
                "frames_of_the_network": int(g.frames.sum()),
                "parse_us_per_frame": g.parse.sum() / MHZ / received,
                "add_us_per_frame_of_the_network": g["add"].sum() / MHZ / g.frames.sum(),
                "alerts": int(g.alert.sum()),
                "feature_error_max": error.max(),
                "features_outside_tolerance": int((error > TOLERANCE).sum()),
                "score_error_max": np.abs(g.score_int8 - want[:, 16]).max(),
                "decisions_different": int((g.alert != want[:, 17]).sum()),
                "kernels_disagree": int((g.kernels_agree != 1).sum()),
            }
        )
    return pd.DataFrame(checks)


def replay_times(raw):
    """Time of every step: median, 95th percentile and maximum in microseconds."""
    t = (
        raw[["parse", "add", "end", *(f"{n}_{part}" for n in FORMATS for part in ("score", "product"))]]
        / MHZ
    )
    t["whole_window"] = t.parse + t["add"] + t.end + t.int8_pie_score
    return t.quantile([0.5, 0.95, 1]).T.set_axis(["median_us", "p95_us", "max_us"], axis=1)


def summarize_live(live):
    """Totals of a monitoring session. An alarm lasts while the evidence is at least one (100%)."""
    monitoring = live[live.learning == 0]
    monitored_hours = len(monitoring) * WINDOW_SEC / 3600
    spent = (live.parse + live.features + live.score_cycles) / MHZ
    on = monitoring.evidence.to_numpy() >= 1
    alarms = int((on & ~np.append(False, on[:-1])).sum())
    return pd.Series(
        {
            "hours": (live.seconds.iloc[-1] - live.seconds.iloc[0]) / 3600,
            "windows": len(live),
            "learning_windows": int(live.learning.sum()),
            "monitoring_windows": len(monitoring),
            "frames_received": int(live.received.sum()),
            "frames_of_the_network": int(live.frames.sum()),
            "frames_per_window_mean": monitoring.frames.mean(),
            "frames_per_window_max": live.frames.max(),
            "dropped": int(live.dropped.max()),
            "empty_windows": int((live.frames == 0).sum()),
            "windows_above_threshold": int(monitoring.above.sum()),
            "fraction_above_threshold": monitoring.above.mean(),
            "largest_evidence": monitoring.evidence.max(),
            "alarms": alarms,
            "alarms_per_hour": alarms / monitored_hours if monitored_hours else np.nan,
            "processing_us_median": spent.median(),
            "processing_us_p95": spent.quantile(0.95),
            "processing_us_max": spent.max(),
            "score_us_median": (monitoring[monitoring.frames > 0].score_cycles / MHZ).median(),
            "heap_min_B": live.heap_min.min(),
            "temperature_median_C": live.temp.median(),
            "temperature_max_C": live.temp.max(),
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--expected", type=Path, help="expected.npz of make_replay.py, for a replay log")
    args = parser.parse_args()
    base = args.log.with_suffix("")
    if args.expected:
        raw = rows(args.log, "RAW", RAW)
        done = rows(args.log, "DONE", DONE)
        checks = check_replay(raw, done, np.load(args.expected))
        times = replay_times(raw)
        raw.drop(columns="seconds").to_csv(f"{base}.windows.csv", index=False)
        checks.to_csv(f"{base}.check.csv", index=False)
        times.to_csv(f"{base}.times.csv", index_label="step")
        print(checks.to_string(index=False), times.round(2).to_string(), sep="\n")
        if (
            checks[["features_outside_tolerance", "decisions_different", "kernels_disagree"]]
            .to_numpy()
            .any()
        ):
            raise SystemExit("The board and Python disagree")
        return
    live = rows(args.log, "LIVE", LIVE)
    tasks = rows(args.log, "TASK", TASK)
    summary = summarize_live(live)
    live.to_csv(f"{base}.windows.csv.gz", index=False)
    summary.to_csv(f"{base}.summary.csv", header=False)
    if len(tasks):
        latest = tasks.drop_duplicates("task", keep="last")
        latest.drop(columns="seconds").to_csv(f"{base}.tasks.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()
