"""Record the frame records of one Wi-Fi channel with the capture build of the firmware.

The board sends one 48-byte record per frame. Addresses and names are already hashed on the board. The records are
written one after the other to a binary file, `numpy.fromfile(NAME, ewids.features.FRAME)` reads it, also while the
recording is still running.

Keep these files private. A 32-bit hash is a pseudonym: whoever has a list of names or addresses can try which one fits.
"""

import argparse
import base64
import time
from pathlib import Path

import serial

LINE = 67  # "@F," and 64 Base64 characters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", required=True)
    parser.add_argument("--channel", type=int, required=True, choices=range(1, 14))
    parser.add_argument("--minutes", type=float, required=True)
    args = parser.parse_args()
    frames = lost = damaged = 0
    port = serial.Serial()
    port.port, port.baudrate, port.timeout = args.port, 921600, 0.5
    port.dtr = port.rts = False
    with args.output.open("xb") as out, port:
        port.write(f"\nCHANNEL:{args.channel}\n".encode())
        time.sleep(0.3)
        port.reset_input_buffer()
        port.readline()  # the rest of a line
        end = time.monotonic() + 60 * args.minutes
        while time.monotonic() < end:
            line = port.readline().strip()
            if line.startswith(b"@F,") and len(line) == LINE:
                out.write(base64.b64decode(line[3:]))
                frames += 1
            elif line.startswith(
                b"@C,"
            ):  # once per second: channel, frames received, frames lost in the queue
                lost = int(line.split(b",")[3])
                out.flush()
            elif line:
                damaged += 1
    print(f"{frames} frames in {args.output}, {lost} lost in the queue, {damaged} damaged lines")


if __name__ == "__main__":
    main()
