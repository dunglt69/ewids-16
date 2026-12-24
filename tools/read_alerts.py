"""Print the stored alarms of a board, newest first, one JSON object per line. Changes nothing on the board."""

import argparse
import json
import sys
import time
from collections.abc import Iterator
from typing import Any

import serial

PREFIX = b"@EWIDS_EVT:"


def request(port: serial.Serial, command: str, timeout: float = 4.0) -> dict[str, Any]:
    """Send one command and wait for its answer."""
    port.write((command + "\n").encode("ascii"))
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = port.read_until(b"\n", size=4096)
        if not line.startswith(PREFIX):
            continue
        try:
            event = json.loads(line[len(PREFIX) :])
        except (UnicodeError, ValueError):
            continue
        if not isinstance(event, dict):
            continue
        name = event.get("evt")
        if name in ("LOG_BUSY", "LOG_UNAVAILABLE"):
            raise RuntimeError(f"{command}: {name}")
        if command == "LOG:STATUS":
            if name == "LOG_STATUS":
                return event
        elif name == "LOG_MISSING" or (
            name == "LOG_RECORD" and event.get("id") == int(command.split(":")[-1])
        ):
            return event
    raise TimeoutError(f"No response to {command}. Check the port and firmware support for LOG:STATUS.")


def records(port: serial.Serial, status: dict[str, Any], limit: int | None) -> Iterator[dict[str, Any]]:
    """Stored alarms, newest first."""
    newest, slots = status.get("newest"), status.get("slots")
    if (
        type(newest) is not int
        or not 0 <= newest < 2**64
        or type(slots) is not int
        or not 0 < slots < 2**32
    ):
        raise ValueError("Invalid journal bounds")
    count = 0
    for sequence in range(newest, max(0, newest - slots), -1):
        event = request(port, f"LOG:READ:{sequence}")
        if event["evt"] == "LOG_MISSING":
            continue  # Erased sectors and interrupted header writes leave holes.
        yield event
        count += 1
        if limit is not None and count >= limit:
            break


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="USB serial port")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--status", action="store_true", help="Print only the journal status")
    group.add_argument("--limit", type=int, default=10, help="Newest records to return (default 10)")
    group.add_argument("--all", action="store_true", help="Scan all retained slots, newest first")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        port = serial.Serial(port=None, baudrate=115200, timeout=0.25, write_timeout=1)
        port.dtr = False
        port.rts = False
        port.port = args.port
        with port:
            port.reset_input_buffer()
            status = request(port, "LOG:STATUS")
            if args.status:
                print(json.dumps(status))
                return 0
            if not status.get("writable") or status.get("errors") or status.get("dropped"):
                print("Journal may be incomplete. Check --status.", file=sys.stderr)
            for row in records(port, status, None if args.all else args.limit):
                print(json.dumps(row, allow_nan=False), flush=True)
    except (OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
