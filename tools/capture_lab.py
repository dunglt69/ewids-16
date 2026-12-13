"""Collect the synthetic receive-path matrix from a prepared lab board."""

import argparse
import json
import time
from pathlib import Path

import serial


def capture(port, dest, case, name, count):
    with (dest / f"{name}.log").open("x", buffering=1) as log:
        port.rts = True
        try:
            print(name, "cooling for 10 seconds", time.ctime(), flush=True)
            time.sleep(10)
            port.reset_input_buffer()
        finally:
            port.rts = False
        deadline = time.monotonic() + 20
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
                port.write(str(case).encode())
                selected = True
            elif raw.startswith("@LAB_CASE:"):
                if raw != f"@LAB_CASE:{case}":
                    raise RuntimeError("Wrong profile")
                deadline = time.monotonic() + count / 4 + 40
            elif raw.startswith("@EWIDS_TELEM:"):
                row = json.loads(raw.split(":", 1)[1])
                if row["win"] != received or row["ch"] != 6 or row["hop"]:
                    raise RuntimeError(f"Bad sequence at window {received}")
                if received % 240 == 40:
                    print(name, received - 40, row["cal"], row["temp_c"], flush=True)
                received += 1
            elif raw.startswith("@LAB_END:"):
                if received != count + 40:
                    raise RuntimeError(f"Incomplete run ({received})")
                print(name, received, raw, flush=True)
                return
        raise TimeoutError(name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("port")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    with serial.Serial(baudrate=115200, timeout=1) as port:
        port.port = args.port
        port.rts = port.dtr = False
        port.open()
        for idx, (name, count) in enumerate([("idle", 300), ("mixed", 300), ("stress", 300)]):
            capture(port, args.destination, idx, name, count)


if __name__ == "__main__":
    main()
