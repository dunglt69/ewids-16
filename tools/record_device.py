"""Record what the board prints: the replay of the measurement build, or live monitoring."""

import argparse
import time
from pathlib import Path

import serial


def without_name(line):
    """The names of networks are the last field of these messages. A log may be published, so drop them."""
    fields = {"@NETWORK": 3, "@AP": 4}.get(line.split(",", 1)[0])
    return ",".join(line.split(",", fields)[:fields]) if fields else line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", required=True)
    parser.add_argument("--baud", type=int, default=115200, help="921600 for the measurement build")
    parser.add_argument("--seconds", type=float, default=600, help="longest time to record")
    parser.add_argument("--monitor", type=float, metavar="MINUTES", help="stop after this much monitoring")
    parser.add_argument("--until", help="stop after a line that starts with this text, for example @END")
    parser.add_argument("--reset", action="store_true", help="restart the board first")
    parser.add_argument("--learn", type=int, metavar="MINUTES", help="ask the board to learn first")
    parser.add_argument("--network", help="protect the network with this name. The name is not recorded")
    args = parser.parse_args()
    commands = "\nTELEM:1\nSTATUS\nTASKS\n"
    if args.network:
        commands += f"PROTECT:{args.learn or 5}:{args.network}\n"
    elif args.learn:
        commands += f"LEARN:{args.learn}\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)

    port = serial.Serial(port=None, baudrate=args.baud, timeout=0.5, write_timeout=1)
    port.dtr = port.rts = False  # opening the port must not restart the board
    port.port = args.port
    lines = monitored = 0
    learned = not (args.learn or args.network)  # count only what follows the learning period
    with args.output.open("x", encoding="ascii") as out, port:
        if args.reset:
            port.rts = True
            time.sleep(0.2)
            port.rts = False
        elif not args.until:
            port.reset_input_buffer()
        start = time.monotonic()
        asked = args.until is not None
        while time.monotonic() - start < args.seconds:
            if not asked and time.monotonic() - start > (3 if args.reset else 0):
                port.write(commands.encode())
                asked = True
            line = port.readline().decode("ascii", errors="replace").strip()
            line = without_name(line)
            if line.startswith(("@", "[EWIDS]", "[OLED]")):
                out.write(f"{time.monotonic() - start:.3f} {line}\n")
                out.flush()
                lines += 1
                if args.until and line.startswith(args.until):
                    break
                learned = learned or line.startswith("@LEARNED")
                f = line.split(",")
                monitored += learned and f[0] == "@LIVE" and len(f) == 35 and f[14] == "0"
                if args.monitor and monitored >= 240 * args.monitor:
                    break
        if not args.until:
            port.write(b"\nTELEM:0\nSTATUS\nTASKS\nLOG:STATUS\n")
            end = time.monotonic() + 3
            while time.monotonic() < end:
                line = without_name(port.readline().decode("ascii", errors="replace").strip())
                if line.startswith("@"):
                    out.write(f"{time.monotonic() - start:.3f} {line}\n")
    if not lines:
        raise SystemExit("The board sent nothing. Check the port and the baud rate.")
    print(lines, "lines written to", args.output)


if __name__ == "__main__":
    main()
