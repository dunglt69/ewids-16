"""Learn the factory knowledge from the normal part of AWID3 and write it for Python and for the firmware.

The first 300 s of the five recordings hold no attack. `model.make_factory` turns them into the spread of normal
traffic and the limit that normal traffic stays below. Run this again whenever a feature changes.
"""

import argparse
from pathlib import Path

from ewids.benchmark import learning_features, recordings
from ewids.model import make_factory

HEADER = Path("firmware/components/ewids_core/include/ewids_factory.h")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmark/factory.json"))
    args = parser.parse_args()
    factory = make_factory([learning_features(r.sums) for r in recordings(args.data)])
    factory.save(args.output)
    size = len(factory.spread)
    rows = "\n".join(
        "    " + " ".join(f"{factory.spread[i, j]:.8e}f," for j in range(i + 1)) + f" /* F{i + 1} */"
        for i in range(size)
    )
    HEADER.write_bytes(
        f"""/* Written by tools/make_factory.py from the attack-free part of AWID3. Do not edit. */
#pragma once

/* A score that 99.5% of the normal windows of an unseen recording stay below. */
#define EWIDS_FACTORY_LIMIT {factory.limit:.8e}f

/* Lower half of the covariance of the features after the logarithm, row by row. */
/* clang-format off */
static const float EWIDS_FACTORY_SPREAD[{size * (size + 1) // 2}] = {{
{rows}
}};
/* clang-format on */
""".encode()
    )
    print(f"limit {factory.limit:.4f}, spread of {size} features in {args.output} and {HEADER}")


if __name__ == "__main__":
    main()
