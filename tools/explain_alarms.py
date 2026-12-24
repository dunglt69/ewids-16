"""Look inside the windows that EWIDS flagged although no frame in them carries an attack label.

AWID3 labels only part of the attacker's traffic. Two traces can be recognized without the labels:
deauthentication or disassociation frames, and beacons that differ from the only access point of the
learning period, either by address or by a missing PMF bit. Also writes how far each feature moves."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ewids import model as ewids
from ewids.benchmark import DEFAULT_OUT, recordings
from ewids.capture import TRAIN_WINDOWS
from ewids.features import ELEMENTS, PMF, WINDOW_US, belongs, features, protected_network
from ewids.features import EWIDS_16_FEATURES as F

DEAUTH, DISASSOC, BEACON = 0x0C, 0x0A, 0x08


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    every = pd.read_parquet(args.output / "cpu" / "scores.parquet")
    scores = every[every.model == "EWIDS"]
    alarms, farewells, shift = [], [], {}
    for r in recordings(args.data):
        name, truth = r.name, r.truth
        g = scores[scores.capture == name].sort_values("win_id")
        window, alert = g.win_id.to_numpy(), g.alert.to_numpy() == 1
        f = np.load(args.data / "frames" / f"{name}.npy")
        network = protected_network(f, TRAIN_WINDOWS * WINDOW_US)
        f = f[belongs(f, network)]
        number = (f["t_us"] // WINDOW_US).astype(int)
        beacon = (f["kind"] == BEACON) & (f["flags"] & ELEMENTS != 0)
        if (f["bssid"][beacon & (number < TRAIN_WINDOWS)] != network[0]).any():
            raise SystemExit(f"{name}: expected one access point in the learning period")
        foreign = beacon & ((f["bssid"] != network[0]) | (f["flags"] & PMF == 0))
        has_foreign = np.isin(window, number[foreign])
        has_farewell = np.isin(window, number[(f["kind"] == DEAUTH) | (f["kind"] == DISASSOC)])
        normal = truth == 0
        before = window < int(r.onset * 1e6 // WINDOW_US)
        flagged = normal & alert
        alarms.append(
            {
                "capture": name,
                "normal_windows": normal.sum(),
                "false_positives": flagged.sum(),
                "before_first_label": (flagged & before).sum(),
                "with_foreign_beacon": (flagged & has_foreign).sum(),
                "with_deauth_only": (flagged & has_farewell & ~has_foreign).sum(),
                "with_neither": (flagged & ~has_farewell & ~has_foreign).sum(),
                "clean_normal_windows": (normal & ~has_farewell & ~has_foreign).sum(),
                "missed_attack_windows": (~normal & ~alert).sum(),
            }
        )
        # Deauthentication and disassociation frames that AWID3 labels as normal, for every detector.
        silent = window[normal & has_farewell]
        for model, g in every[(every.capture == name) & every.win_id.isin(silent)].groupby("model"):
            flagged_mean = g.alert.sum() / g.seed.nunique()
            row = {"capture": name, "model": model, "windows": len(silent), "flagged": flagged_mean}
            farewells.append(row)
        m, _ = ewids.learn(r.sums[:TRAIN_WINDOWS], r.factory)
        attack = features(r.sums[TRAIN_WINDOWS:][truth == 1], m.usual)
        shift[name] = np.median(np.abs(ewids.slog(attack) - m.median) / m.scale, axis=0)
    table = pd.DataFrame(alarms).set_index("capture")
    table.loc["total"] = table.sum()
    table.to_csv(args.output / "false_alarms.csv")
    pd.DataFrame(farewells).to_csv(args.output / "deauth_labelled_normal.csv", index=False)
    pd.DataFrame(shift, index=F).to_csv(args.output / "feature_shift.csv", index_label="feature")
    print(table.T.to_string())


if __name__ == "__main__":
    main()
