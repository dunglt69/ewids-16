"""False alarms and simulated events on a recording of real networks. Protocol: PROTOCOL.md, run 5.

The input is a file of `record_frames.py`: every frame on one channel for about an hour, addresses already hashed.
Three tables are written:

- `home_quiet.csv`: every network that is heard well enough is learned for 1, 5, 10 and 15 minutes, starting at every
  fifth minute, and the rest of the recording is watched. Nobody attacked, so every alarm is false. All twelve
  detectors are compared.
- `home_unused.csv`: the same with five minutes in which nobody used the network, or nobody was even near. Only its
  management frames, or only its beacons, are left in the learning time. The rest is watched as recorded.
- `home_events.csv`: everyday events and attacks are inserted into the traffic of one weak network. The copy of the
  network consists of real frames of the strongest access point under the name of the weak one. All other frames are
  written by hand after the standard. This is a simulation, no frame was sent.
"""

import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ewids import model as ewids
from ewids.benchmark import DEFAULT_OUT, configure, count_alarms, train
from ewids.detectors import MODELS
from ewids.features import (
    BROADCAST,
    FRAME,
    NO_CONTENT,
    PROTECTED,
    SUMS,
    WINDOW_US,
    Extractor,
    belongs,
    features,
)

MINUTE = 240  # windows
LEARN = (1, 5, 10, 15)  # minutes
START_EVERY = 5  # minutes
UNUSED = 5  # minutes of learning in which nobody used the network, and what was still on air
LEFT = {"management frames": range(16), "beacons": [8]}
FEWEST_WINDOWS = 120  # the board goes on learning until so many windows held a frame
BLOCK = 5 * 60 * 1_000_000  # a network must be heard in every five minutes of the recording ...
FEWEST_BEACONS = 0.5  # ... with this many beacons per second. An access point sends ten
SECOND = 1_000_000
STATION = 123456789  # hash of an invented telephone


def networks(f):
    """Access points with a name that were on air all the time, strongest first: address, name, level, beacons/s."""
    beacons, found = f[(f["kind"] == 8) & (f["ssid"] != 0)], []
    blocks = max(1, int((f["t_us"][-1] - f["t_us"][0]) // BLOCK))
    for address in np.unique(beacons["bssid"]):
        own = beacons[beacons["bssid"] == address]
        block = (own["t_us"] - f["t_us"][0]) // BLOCK
        rate = np.bincount(block.astype(int), minlength=blocks)[:blocks] / (BLOCK / SECOND)
        if rate.min() >= FEWEST_BEACONS:
            found.append((int(address), int(own["ssid"][0]), float(np.median(own["rssi"])), rate.mean()))
    return sorted(found, key=lambda n: -n[2])


def window_sums(f, start_us, learning_until=0):
    """Sums of every window with frames, and the window numbers. Access points are learned up to a window number."""
    extractor, rows, numbers = Extractor(), [], []
    number = ((f["t_us"] - np.uint64(start_us)) // np.uint64(WINDOW_US)).astype(np.int64)
    edges = np.searchsorted(number, np.arange(number[-1] + 2))
    for w, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        s = extractor.window(f[a:b], start_us + w * WINDOW_US, learning=w < learning_until)
        if s is not None:
            rows.append(s)
            numbers.append(w)
    return np.array(rows, SUMS), np.array(numbers)


def without_users(f, start_us, first, minutes, left):
    """Sums of the recording when for some minutes nothing was on air but the given kinds of frames."""
    number = (f["t_us"] - np.uint64(start_us)) // np.uint64(WINDOW_US)
    quiet = (number >= first * MINUTE) & (number < (first + minutes) * MINUTE)
    return window_sums(f[~quiet | np.isin(f["kind"], left)], start_us)


def quiet_job(job):
    """One detector, one network, one learning period."""
    configure()
    warnings.filterwarnings("ignore", message="max_samples")  # fewer windows than the forest would like
    model, minutes, start, sums, numbers, factory = job
    first, last = start * MINUTE, (start + minutes) * MINUTE
    learn = (numbers >= first) & (numbers < last)
    watched, when = sums[~learn], numbers[~learn]
    row = {"model": model, "learn_minutes": minutes, "start_minute": start, "watched_windows": len(when)}
    with threadpool_limits(1):
        _, tau, score = train(model, 42, sums[learn], factory)
    excess = np.full(numbers[-1] + 1, -1.0)  # a window without frames is quiet
    excess[when] = score(watched) - tau
    return row | {
        "above": (excess[when] > 0).mean(),
        "alarms": count_alarms(model, excess),
        "hours": (numbers[-1] + 1 - minutes * MINUTE) / 60 / MINUTE,
    }


class Events:
    """Frames of everyday events and of attacks around one access point, written after IEEE 802.11."""

    def __init__(self, access_point, channel):
        self.ap, self.channel, self.rng = access_point, channel, np.random.default_rng(0)

    def frames(self, times, **fields):
        """Frame records at the given times, sent by nobody in particular."""
        f = np.zeros(np.size(times), FRAME)
        f["t_us"], f["mac_us"] = times, np.asarray(times, np.uint64) & np.uint64(0xFFFFFFFF)
        f["rate"], f["len"], f["seq"], f["channel"], f["bssid"] = 10, 30, -1, self.channel, self.ap
        for name, value in fields.items():
            f[name] = value
        return f

    def deauth(self, t, count, gap_s):
        """Forged deauthentication frames to everybody, as sent by `aireplay-ng` or an ESP8266 deauther."""
        times = t + (np.arange(count) * gap_s * SECOND).astype(np.uint64)
        return self.frames(
            times, kind=12, ta=self.ap, seq=np.arange(count) * 37 % 4096, rssi=-60, flags=BROADCAST
        )

    def join(self, t, right_password=True):
        """Authentication, association and handshake. A wrong password ends with a goodbye after four attempts."""
        number = int(self.rng.integers(0, 4000))
        parts = [
            self.frames(t, kind=11, ta=STATION, seq=number, rssi=-55),
            self.frames(t + 3000, kind=11, ta=self.ap, rssi=-80),
            self.frames(t + 6000, kind=0, ta=STATION, seq=number + 1, rssi=-55, len=150),
            self.frames(t + 9000, kind=1, ta=self.ap, rssi=-80, len=150),
        ]
        rounds = np.arange(4, dtype=np.uint64)
        if right_password:
            sender = np.array([self.ap, STATION] * 2)
            parts.append(
                self.frames(t + 20000 + rounds * 15000, kind=40, ta=sender, eapol=rounds + 1, len=150)
            )
        else:
            first = t + 20000 + rounds * SECOND
            parts += [
                self.frames(first, kind=40, ta=self.ap, eapol=1, rssi=-80, len=130),
                self.frames(first + 12000, kind=40, ta=STATION, eapol=2, rssi=-55, len=150),
                self.frames(t + 4100000, kind=12, ta=self.ap, rssi=-80),
            ]
        return np.concatenate(parts)

    def leave(self, t):
        """The telephone says goodbye."""
        return self.frames(t, kind=12, ta=STATION, seq=int(self.rng.integers(0, 4000)), rssi=-55)

    def traffic(self, t, seconds, per_second=20):
        """Encrypted data of a telephone that uses the network."""
        n = int(seconds * per_second)
        times = t + np.sort(self.rng.integers(0, int(seconds * SECOND), n)).astype(np.uint64)
        return self.frames(times, kind=40, ta=STATION, flags=PROTECTED, rssi=-55, len=300, rate=540)

    def visit(self, t, seconds):
        """Join, use the network, leave."""
        end = np.uint64(int(seconds * SECOND))
        return np.concatenate([self.join(t), self.traffic(t + 100000, seconds - 0.2), self.leave(t + end)])

    def repeat(self, make, t, every_s, count):
        """The same event again and again."""
        return np.concatenate([make(t + np.uint64(i * every_s * SECOND)) for i in range(count)])


def renamed(f, source, target, first, seconds):
    """Real frames of one access point under the name of another: a copy of the network."""
    own = (
        (f["bssid"] == source[0]) & (f["t_us"] >= first) & (f["t_us"] < first + np.uint64(seconds * SECOND))
    )
    copy = f[own].copy()
    copy["ssid"][copy["ssid"] == source[1]] = target[1]
    return copy


def event_rows(f, found, factory, minutes=5):
    """Learn a weak network, quietly or during a disturbance, then let one thing at a time happen."""
    strong, weak = found[0], found[1]
    own, start = f[belongs(f, weak[:2])], f["t_us"][0]
    e = Events(weak[0], int(f["channel"][0]))
    t = start + np.uint64((minutes + 1) * 60 * SECOND)
    minute = start + np.uint64(60 * SECOND)
    happens = {
        "nothing": own[:0],
        "a telephone joins": np.concatenate([e.join(t), e.traffic(t + 100000, 20)]),
        "a telephone leaves": e.leave(t),
        "one wrong password": e.join(t, False),
        "wrong password every 6 s": e.repeat(lambda s: e.join(s, False), t, 6, 10),
        "joins and leaves every 10 s": e.repeat(lambda s: e.visit(s, 5), t, 10, 9),
        "deauthentication, 100 per second": e.deauth(t, 3000, 0.01),
        "deauthentication, 1 per second": e.deauth(t, 60, 1),
        "deauthentication, 5 every 5 s": e.repeat(lambda s: e.deauth(s, 5, 0.002), t, 5, 18),
        "copy of the network": renamed(f, strong, weak, t, 60),
    }
    learning = {
        "quiet": own[:0],
        "deauthentication for 90 s": e.deauth(minute, 9000, 0.01),
        "deauthentication, 1 per second for 60 s": e.deauth(minute, 60, 1),
        "a telephone joins and leaves 20 times": e.repeat(lambda s: e.visit(s, 6), start, 14, 20),
        "wrong password 20 times": e.repeat(lambda s: e.join(s, False), start, 14, 20),
    }
    rows = []
    for disturbance, before in learning.items():
        for event, frames in happens.items():
            mixed = np.concatenate([own, before, frames])
            mixed = mixed[np.argsort(mixed["t_us"], kind="stable")]
            mixed = mixed[mixed["t_us"] < t + np.uint64(180 * SECOND)]
            sums, numbers = window_sums(mixed, int(start), minutes * MINUTE)
            learn = numbers < minutes * MINUTE
            m, used = ewids.learn(sums[learn], factory)
            excess = np.full(numbers[-1] + 1, -1.0)
            excess[numbers] = m.score(features(sums, m.usual)) - m.threshold
            after = (minutes + 1) * MINUTE
            level, alarm = (a[MINUTE:] for a in ewids.watch(excess[minutes * MINUTE :]))
            on = np.flatnonzero(alarm)
            last = int(frames["t_us"][-1] - t) / SECOND if len(frames) else 0.0
            rows.append(
                {
                    "while_learning": disturbance,
                    "event": event,
                    "left_out": 1 - used.mean(),
                    "windows_above": int((excess[after:] > 0).sum()),
                    "most_evidence": level.max(),
                    "alarm_after_s": (on[0] + 1) / 4 if len(on) else np.nan,
                    "alarms": int((alarm & ~np.append(False, alarm[:-1])).sum()),
                    # The alarm goes out when the first window after it has been judged.
                    "ends_after_s": max(0.0, (on[-1] + 2) / 4 - last) if len(on) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/home"))
    parser.add_argument("--name", default="home", help="start of the file names")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    factory = ewids.Factory.load(DEFAULT_OUT / "factory.json")
    f = np.fromfile(args.recording, FRAME)
    f = f[np.argsort(f["t_us"], kind="stable")]
    found, start = networks(f), int(f["t_us"][0])
    jobs, unused, about = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        # No access point is learned here, so F6 stays zero in the quiet test. `event_rows` learns them.
        waiting = [pool.submit(window_sums, f[belongs(f, n[:2])], start) for n in found]
        for i, (network, job) in enumerate(zip(found, waiting, strict=True)):
            sums, numbers = job.result()
            total = (numbers[-1] + 1) / MINUTE
            own = f[belongs(f, network[:2])]
            data = own["kind"][(own["kind"] >= 32) & (own["eapol"] == 0)]
            about.append(
                {
                    "network": i + 1,
                    "level_dbm": network[2],
                    "beacons_per_s": network[3],
                    "frames_per_window": sums["kinds"].sum() / (numbers[-1] + 1),
                    "data_without_content": (data & NO_CONTENT > 0).mean() if len(data) else 0.0,
                    "minutes": total,
                }
            )
            np.savez_compressed(args.output / f"{args.name}_network{i + 1}.npz", sums=sums, numbers=numbers)
            for minutes in LEARN:
                for begin in range(0, int(total) - minutes + 1, START_EVERY):
                    heard = (numbers >= begin * MINUTE) & (numbers < (begin + minutes) * MINUTE)
                    if heard.sum() >= FEWEST_WINDOWS:
                        job = (minutes, begin, sums, numbers, factory)
                        jobs += [(i + 1, (model, *job)) for model in MODELS]
            for left, kinds in LEFT.items():
                for begin in range(0, int(total) - UNUSED + 1, START_EVERY):
                    job = pool.submit(without_users, own, start, begin, UNUSED, list(kinds))
                    unused.append((i + 1, left, begin, job))
        unused = [
            ((i, left), (model, UNUSED, begin, *job.result(), factory))
            for i, left, begin, job in unused
            for model in MODELS
        ]
        quiet, without = (
            pd.DataFrame(pool.map(quiet_job, [j for _, j in part], chunksize=8)) for part in (jobs, unused)
        )
    quiet.insert(0, "network", [i for i, _ in jobs])
    quiet.to_csv(args.output / f"{args.name}_quiet.csv", index=False)
    without.insert(0, "network", [i for (i, _), _ in unused])
    without.insert(1, "on_air", [left for (_, left), _ in unused])
    without.to_csv(args.output / f"{args.name}_unused.csv", index=False)
    networks_table = pd.DataFrame(about)
    networks_table.to_csv(args.output / f"{args.name}_networks.csv", index=False)
    print(networks_table.round(2).to_string(index=False))
    for table, condition in ((quiet, "learn_minutes"), (without, "on_air")):
        groups = table.groupby(["model", condition])
        print((100 * groups.above.mean().unstack()).round(2).to_string())
        total = groups[["alarms", "hours"]].sum()
        print((total.alarms / total.hours).unstack().round(2).to_string())
    if len(found) > 1:
        events = event_rows(f, found, factory)
        events.to_csv(args.output / f"{args.name}_events.csv", index=False)
        print(events.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
