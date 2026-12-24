"""Function test of a connected board, two minutes or longer with a weak signal. Writes one row per case.

The board learns the network it already protects, or else the strongest one, for one minute. Run this before
the final learning period. The case "log kept" needs an alert in the log. On the DevKitC the DTR line pulls
GPIO0 low, which is the same as pressing BOOT. Sound and light have to be checked by a person.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import serial

from record_device import without_name


class Board:
    """The serial connection to the board, with a log of everything it says."""

    def __init__(self, port, log):
        self.port = serial.Serial(port=None, baudrate=115200, timeout=0.2, write_timeout=2)
        self.port.dtr = self.port.rts = False
        self.port.port = port
        self.port.open()
        self.log = log
        self.start = time.monotonic()

    def listen(self, seconds, until=None):
        """Lines received within the time, or up to the first one that contains `until`."""
        end, lines = time.monotonic() + seconds, []
        while time.monotonic() < end:
            line = self.port.readline().decode("ascii", errors="replace").strip()
            line = without_name(line)
            # Messages of ESP-IDF may hold the address of the board, and the rest of a cut line a network name.
            if line.startswith(("@", "[EWIDS]", "[OLED]")):
                self.log.write(f"{time.monotonic() - self.start:.2f} {line[:240]}\n")
                lines.append(line)
                if until and until in line:
                    break
        return lines

    def send(self, *commands):
        """Send commands, one per line."""
        for c in commands:
            self.port.write(c.encode() + b"\n")

    def ask(self, command, until, seconds=3):
        """Send a command and return the first line that contains `until`."""
        self.send(command)
        return next((x for x in self.listen(seconds, until) if until in x), "")

    def status(self):
        """The fields of the STATUS answer by name."""
        names = "display awake buzzer state learned threshold channel to_learn muted version".split()
        answer = self.ask("STATUS", "@STATUS").split(",")[2:]
        return dict.fromkeys(names, "") | dict(zip(names, answer, strict=False))

    def restart(self):
        """Pull the reset line."""
        self.port.rts = True
        time.sleep(0.2)
        self.port.rts = False
        return self.listen(3)

    def press(self, seconds):
        """Hold the BOOT button through the DTR line."""
        self.port.dtr = True
        lines = self.listen(seconds)
        self.port.dtr = False
        return lines


def journal(line):
    """The JSON part of a message of the alarm log."""
    try:
        return json.loads(line.split(":", 1)[1])
    except (IndexError, json.JSONDecodeError):  # no answer, or a line that was cut
        return {}


def cases(b):
    """Yield case, action, expected result, observation, passed."""
    b.send("", "TELEM:0")
    b.listen(1)
    s = b.status()
    drivers = s["display"] + s["buzzer"]
    yield "status", "STATUS", "Display and buzzer drivers ready", drivers, drivers == "11"

    about = journal(b.ask("DEVICE", "@DEVICE"))
    ok = about.get("cores") == 2 and about.get("mhz") == 240 and about.get("ram_free", 0) > 100_000
    seen = f"{about.get('mhz')} MHz, {about.get('ram_free')} bytes of RAM free"
    yield "device", "DEVICE", "Chip, clock, memory, load and firmware", seen, ok

    # A minute holds about 211 windows besides the visits to other channels. Only windows with a frame
    # count, and at least 120 are needed, so a weak network takes longer.
    line = b.ask("LEARN:1", "@LEARNED", 180)
    f = line.split(",")
    ok = len(f) == 9 and f[1] == "1" and 120 <= int(f[2]) <= 240 and f[5] == "1" and f[6] == f[2]
    yield "learn", "LEARN:1", "A model from 120 to 240 windows, stored in flash", line, ok
    model = b.status()
    yield "monitor", "STATUS", "State is monitoring", model["state"], model["state"] == "monitoring"

    b.send("TELEM:1")
    lines = b.listen(5)
    live = [x.split(",") for x in lines if x.startswith("@LIVE")]
    channels = sorted({x[2] for x in live})
    ok = 16 <= len(live) <= 21 and all(len(x) == 35 for x in live) and channels == [model["channel"]]
    yield (
        "telemetry",
        "TELEM:1 for 5 s",
        "About four lines per second, 16 features, one channel",
        f"{len(live)} lines, channels {channels}",
        ok,
    )
    b.send("TELEM:0")
    b.listen(1)
    late = [x for x in b.listen(2) if x.startswith("@LIVE")]
    yield "telemetry off", "TELEM:0", "No more lines", f"{len(late)} lines", not late

    tasks = [x.split(",") for x in (b.send("TASKS"), b.listen(1.5))[1] if x.startswith("@TASK")]
    stack = {x[1]: int(x[5]) for x in tasks}
    left = stack.get("monitor", 0)
    yield (
        "tasks",
        "TASKS",
        "At least 1 KB of stack left in the monitoring task",
        f"{left} bytes",
        left >= 1024,
    )

    b.listen(11)
    s = b.status()
    yield "sleep", "Wait 11 s", "The display is off", f"display on: {s['awake']}", s["awake"] == "0"
    b.press(0.3)
    s = b.status()
    ok = s["awake"] == "1" and s["state"] == "monitoring"
    yield (
        "wake",
        "Press BOOT shortly",
        "The display is on, monitoring continues",
        f"display on: {s['awake']}",
        ok,
    )

    b.port.write(b"A" * 5000 + b"\n")
    b.listen(1)
    s = b.status()
    ok = s.get("threshold") == model["threshold"]
    yield "long line", "Send 5,000 characters", "Ignored, the console still answers", s.get("state", ""), ok
    wrong = [
        "LEARN:0",
        "LEARN:1441",
        "LEARN:abc",
        "PROTECT:",
        "PROTECT:5:",
        "PROTECT:x:y",
        "TELEM:9",
        "TIME:abc",
        "XYZ",
    ]
    b.send(*wrong)
    b.listen(1.5)
    s = b.status()
    ok = s["state"] == "monitoring" and s["threshold"] == model["threshold"]
    yield "wrong commands", f"Send {len(wrong)} wrong commands", "Nothing changes", s["state"], ok

    b.send("SCAN")
    lines = b.listen(6, "@SCAN")
    count = int(lines[-1].split(",")[1]) if lines and "@SCAN" in lines[-1] else 0
    b.listen(1)
    s = b.status()
    ok = count >= 1 and count == sum(x.startswith("@AP,") for x in lines) and s["state"] == "monitoring"
    yield "scan", "SCAN", "Lists the networks, monitoring goes on", f"{count} networks", ok
    b.send("MUTE:1")
    b.listen(0.5)
    muted = b.status()["muted"]
    b.send("MUTE:0")
    b.listen(0.5)
    ok = (muted, b.status()["muted"]) == ("1", "0")
    yield "mute", "MUTE:1, MUTE:0", "The sound is switched off and on", f"muted: {muted}, then 0", ok
    line = b.ask("PROTECT:5:no such network 0123456789", "not found", 6)
    b.listen(1)
    s = b.status()
    ok = "not found" in line and s["state"] == "monitoring" and s["threshold"] == model["threshold"]
    yield "unknown network", "PROTECT: with a wrong name", "Reported, monitoring goes on", s["state"], ok

    log = journal(b.ask("LOG:STATUS", "LOG_STATUS"))
    ok = log.get("slots") == 28672 and log.get("writable") == 1 and log.get("errors") == 0
    yield "alert log", "LOG:STATUS", "28,672 slots, writable, no errors", f"{log.get('slots')} slots", ok
    newest = journal(b.ask(f"LOG:READ:{log.get('newest', 0)}", "LOG_"))

    b.restart()
    s = b.status()
    ok = s["state"] == "monitoring" and s["threshold"] == model["threshold"]
    yield (
        "restart",
        "Restart the board",
        "Same model, monitoring at once",
        f"threshold {s['threshold']}",
        ok,
    )
    again = journal(b.ask(f"LOG:READ:{log.get('newest', 0)}", "LOG_"))
    ok = newest.get("evt") == "LOG_RECORD" and newest == again
    seen = f"alert {again.get('id')}" if again.get("evt") == "LOG_RECORD" else "no alert in the log yet"
    yield "log kept", "Read the same alert again", "Identical after the restart", seen, ok

    lines = b.press(3.4) + b.listen(5, "@NETWORK")
    s = b.status()
    ok = any("Learning for" in x for x in lines) and s["state"] == "learning"
    yield "long press", "Hold BOOT for 3 s", "Learning starts", s["state"], ok
    b.restart()
    s = b.status()
    ok = s["state"] == "monitoring" and s["threshold"] == model["threshold"]
    yield "learning cut off", "Restart while learning", "The previous model is kept", s["state"], ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="CSV file, the console log goes next to it")
    parser.add_argument("--port", required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".log").open("w", encoding="ascii", errors="replace") as log:
        rows = []
        for row in cases(Board(args.port, log)):
            rows.append(row)
            print("PASS" if row[4] else "FAIL", row[0], "|", row[3], flush=True)
    table = pd.DataFrame(rows, columns=["case", "action", "expected", "observed", "passed"])
    table.to_csv(args.output, index=False)
    if not table.passed.all():
        raise SystemExit("Some cases failed")


if __name__ == "__main__":
    main()
