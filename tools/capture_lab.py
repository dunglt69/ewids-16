"""Collect the thermal-equilibrium synthetic receive-path matrix from a prepared lab board."""

import argparse
import json
import time
from pathlib import Path

import serial


def capture(port, dest, case_cmd, name, count, reset_hold_s=0.25):
    with (dest / f"{name}.log").open("x", buffering=1) as log:
        port.rts = True
        try:
            print(
                f"{name}: reset pulse ({reset_hold_s:.2f} s), target {count} measured windows ({count * 0.25:.0f} s)",
                time.ctime(),
                flush=True,
            )
            time.sleep(max(0.25, reset_hold_s))
            port.reset_input_buffer()
        finally:
            port.rts = False
        deadline = time.monotonic() + 25
        selected = False
        received = 0
        while time.monotonic() < deadline:
            raw = port.readline().decode(errors="replace").strip()
            if not raw:
                continue
            print(raw, file=log)
            if raw == "@LAB_READY":
                if selected:
                    raise RuntimeError("Unexpected board reset")
                port.write(str(case_cmd).encode())
                selected = True
            elif raw.startswith("@LAB_CASE:"):
                if raw != f"@LAB_CASE:{case_cmd}":
                    raise RuntimeError(f"Wrong profile: {raw}")
                deadline = time.monotonic() + (count + 40) / 4 + 60
            elif raw.startswith("@EWIDS_TELEM:"):
                row = json.loads(raw.split(":", 1)[1])
                if row["win"] != received or row["ch"] != 6 or row["hop"]:
                    raise RuntimeError(f"Bad sequence at window {received}")
                if received == 40 or (received > 40 and (received - 40) % 240 == 0):
                    print(
                        f"{name} win={received - 40}/{count} ({(received - 40) / 240:.1f} min) "
                        f"cal={row['cal']} temp={row['temp_c']}C cpu1={row['cpu1_pct']}% heap={row['sram_kb']}KiB",
                        flush=True,
                    )
                received += 1
            elif raw.startswith("@LAB_END:"):
                if received != count + 40:
                    raise RuntimeError(f"Incomplete run ({received} != {count + 40})")
                print(name, received, raw, flush=True)
                return
        raise TimeoutError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("port")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--windows", type=int, default=1200)
    parser.add_argument("--prewarm-windows", type=int, default=2880)
    parser.add_argument("--reset-hold-s", type=float, default=0.25)
    args = parser.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    schedule = []
    if args.prewarm_windows > 0:
        schedule.append(("p", "prewarm", args.prewarm_windows))
    schedule.extend(
        [
            ("0", "idle", args.windows),
            ("1", "mixed", args.windows),
            ("2", "stress", args.windows),
        ]
    )
    with serial.Serial(baudrate=115200, timeout=1) as port:
        port.port = args.port
        port.rts = port.dtr = False
        port.open()
        for case_cmd, name, count in schedule:
            capture(port, args.destination, case_cmd, name, count, reset_hold_s=args.reset_hold_s)


if __name__ == "__main__":
    main()
