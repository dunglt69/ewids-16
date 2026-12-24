"""Compare the frame parser of the firmware with frames built by scapy, an independent 802.11 implementation."""

import argparse
import random
import struct
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scapy.layers.dot11 import (
    AKMSuite,
    Dot11,
    Dot11AssoReq,
    Dot11Beacon,
    Dot11Deauth,
    Dot11Disas,
    Dot11Elt,
    Dot11EltRSN,
    Dot11ProbeReq,
    Dot11ProbeResp,
    Dot11QoS,
    Dot11ReassoReq,
    RSNCipherSuite,
)
from scapy.layers.eap import EAPOL
from scapy.layers.l2 import LLC, SNAP
from scapy.packet import Raw

from ewids.features import ELEMENTS, FRAME, PMF, POWER_SAVE, PROTECTED, RETRY, fnv1a
from verify_features import build

ANY = "ff:ff:ff:ff:ff:ff"
KEY_INFO = {1: 0x008A, 2: 0x010A, 3: 0x13CA, 4: 0x030A}  # the four messages of the WPA2 handshake


def name(address: str) -> int:
    """Hash of an address, as the parser stores it."""
    return fnv1a(bytes.fromhex(address.replace(":", "")))


def frames(rounds: int, rng: random.Random):
    """Pairs of a scapy frame and the fields that the parser has to report for it."""

    def address():
        """A random hardware address."""
        return ":".join(f"{rng.randrange(256):02x}" for _ in range(6))

    for _ in range(rounds):
        ap, sta, far = address(), address(), address()
        seq, nav, tsf = rng.randrange(4096), rng.randrange(32768), rng.randrange(2**50)
        ssid = "".join(rng.choice("abcXYZ 09") for _ in range(rng.randrange(1, 33))).encode()
        retry, sleep, pmf = (rng.random() < 0.5 for _ in range(3))
        cipher, channel = RSNCipherSuite(cipher=4), rng.randrange(1, 14)
        elements = [
            Dot11Elt(ID="SSID", info=ssid),
            Dot11Elt(ID="Rates", info=bytes(8)),
            Dot11Elt(ID=3, info=bytes([channel])),
            Dot11EltRSN(
                group_cipher_suite=cipher,
                pairwise_cipher_suites=[cipher] * rng.randrange(1, 3),
                akm_suites=[AKMSuite(suite=2)] * rng.randrange(1, 3),
                mfp_capable=pmf,
            ),
            Dot11Elt(ID=221, info=bytes(rng.randrange(200))),
        ]
        body = elements[0]
        for element in elements[1:]:
            body = body / element
        control, flags = 8 * retry | 16 * sleep, RETRY * retry | POWER_SAVE * sleep
        of_ap = {"ta": name(ap), "bssid": name(ap), "seq": seq}
        of_sta = {"ta": name(sta), "bssid": name(ap), "seq": seq}
        named = {"ssid": fnv1a(ssid)}
        length = len(bytes(body)) - 2 * len(elements)

        def mac(kind, to, by, of=ap, control=0, seq=seq, **more):
            """The header of a frame with these fields."""
            fields = {"type": kind >> 4, "subtype": kind & 15, "FCfield": control, "SC": seq << 4}
            return Dot11(**fields, addr1=to, addr2=by, addr3=of, **more)

        for kind, head in ((0x08, Dot11Beacon), (0x05, Dot11ProbeResp)):
            seen = flags | ELEMENTS | PMF * pmf
            yield (
                mac(kind, ANY, ap, control=control, ID=nav) / head(timestamp=tsf, cap=0x1111) / body,
                of_ap
                | named
                | {"tsf_us": tsf, "ie_len": length, "nav": nav, "eapol": 0, "kind": kind, "home": channel},
                (seen, RETRY | POWER_SAVE | ELEMENTS | PMF),
            )
        yield mac(0x00, ap, sta) / Dot11AssoReq() / body, of_sta | named | {"kind": 0x00, "ie_len": 0}, None
        yield mac(0x02, ap, sta) / Dot11ReassoReq() / body, of_sta | named | {"kind": 0x02}, None
        probe = {"kind": 0x04, "ta": name(sta), "seq": seq}
        yield mac(0x04, ANY, sta, ANY) / Dot11ProbeReq() / body, probe | named, None
        yield mac(0x0C, sta, ap) / Dot11Deauth(reason=7), of_ap | {"kind": 0x0C}, None
        yield mac(0x0A, sta, ap) / Dot11Disas(reason=8), of_ap | {"kind": 0x0A}, None

        data = {"eapol": 0}
        qos = Dot11QoS() / Raw(bytes(40))
        yield mac(0x28, ap, sta, far, 0x41) / qos, of_sta | data | {"kind": 0x28}, (PROTECTED, ~0)
        plain = LLC() / SNAP() / Raw(bytes(40))
        yield mac(0x20, sta, ap, far, 2) / plain, of_ap | data | {"kind": 0x20}, (0, ~0)
        yield mac(0x28, sta, ap, far, 3, addr4=far) / qos, of_ap | {"kind": 0x28, "bssid": 0}, None
        for message, info in KEY_INFO.items():
            up = message in (2, 4)
            key = Raw(struct.pack(">BH", 2, info) + bytes(92))
            shake = Dot11QoS() / LLC() / SNAP(code=0x888E) / EAPOL(version=2, type=3) / key
            ends = (ap, sta, ap, 1) if up else (sta, ap, ap, 2)
            yield (
                mac(0x28, *ends) / shake,
                (of_sta if up else of_ap) | {"kind": 0x28, "eapol": message},
                None,
            )

        yield (
            Dot11(type=1, subtype=11, ID=nav, addr1=ap, addr2=sta),
            {"kind": 27, "ta": name(sta), "nav": nav},
            None,
        )
        yield (
            Dot11(type=1, subtype=12, ID=nav, addr1=ap),
            {"kind": 28, "ta": 0, "nav": nav, "seq": -1},
            None,
        )
        yield Dot11(type=1, subtype=13, addr1=ap), {"kind": 29, "ta": 0, "seq": -1}, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=400)
    parser.add_argument("--output", type=Path, default=Path("results/eda/parser.csv"))
    args = parser.parse_args()
    built = [(bytes(p), want, flags) for p, want, flags in frames(args.rounds, random.Random(3))]
    data = b"".join(
        struct.pack("<IHHhH", i, len(p) + 4, 60, -50, len(p)) + p + bytes(-len(p) % 4)
        for i, (p, _, _) in enumerate(built)
    )
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp), "run_parser")
        got = np.frombuffer(
            subprocess.run([exe], input=data, capture_output=True, check=True).stdout, FRAME
        )
    checked, wrong = Counter(), Counter()
    for row, (_, want, flags) in zip(got, built, strict=True):
        for field, value in want.items():
            checked[field] += 1
            wrong[field] += int(row[field]) != value
        if flags:
            value, mask = flags
            checked["flags"] += 1
            wrong["flags"] += (int(row["flags"]) & mask) != value
    table = pd.DataFrame({"values_compared": checked, "different": wrong}).rename_axis("field")
    table.to_csv(args.output, lineterminator="\n")
    print(table.to_string())
    print(f"{len(built)} frames, {checked.total()} values, {wrong.total()} different")
    raise SystemExit(wrong.total() > 0)


if __name__ == "__main__":
    main()
