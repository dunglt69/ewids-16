"""Validate the complete locked grid and report paired protocol means."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from normal_only import BASE, ORIGINAL, specs

METRICS = ["f1", "pr_auc", "recall_at_1pct_fpr", "fpr"]
KEY = ["protocol", "fold", "seed", "model"]


def unique_grid(frame):
    indexed = frame.set_index(KEY).sort_index()
    if not indexed.index.is_unique:
        raise ValueError("Duplicate run and model")
    return indexed


def audit(out, *, check=False):
    frozen = pd.DataFrame(json.loads((out / "lock.json").read_text())["rows"])
    # Binary64 thresholds can sit just one step above a tied score.
    data = pd.read_csv(
        out / "metrics.csv", converters=dict.fromkeys(["tau", *METRICS], float)
    )
    if not np.isfinite(data.select_dtypes("number")).all().all():
        raise ValueError("Missing or non-finite metric")
    if set(zip(frozen.protocol, frozen.seed, frozen.fold, strict=True)) != set(specs()):
        raise ValueError("Incorrect seed or fold coverage")
    auto = frozen[frozen.model != ORIGINAL]
    if (auto.cal_fp > auto.n_cal // 100).any():
        raise ValueError("Calibration budget exceeded")
    locked = unique_grid(frozen)
    if (
        frozen.model.nunique() != 26
        or len(locked) != 26 * len(specs())
        or len(data) != 3 * len(locked)
    ):
        raise ValueError("Incomplete grid")
    parts = []
    for split in ("Dev", "Test", "Pooled"):
        frame = unique_grid(data[data.split == split])
        pd.testing.assert_series_equal(frame.tau, locked.tau, check_exact=True)
        parts.append(frame[["n", "fp", "fn"]])
    pd.testing.assert_frame_equal(parts[0] + parts[1], parts[2])
    groups = ["protocol", "split", "model"]
    rebuilt = (
        data.groupby(groups).mean(numeric_only=True).drop(columns=["seed", "fold"])
    )
    published = pd.read_csv(out / "summary.csv").set_index(groups).sort_index()
    pd.testing.assert_frame_equal(rebuilt, published, rtol=1e-12, atol=1e-14)
    means = rebuilt[METRICS]
    primary = means.loc[(["A", "B"], ["Dev", "Test"], slice(None)), :]
    output = []
    for ref in (BASE, ORIGINAL):
        baseline = primary.xs(ref, level="model")
        for model in sorted(data.model.unique()):
            delta = primary.xs(model, level="model") - baseline
            for (protocol, split), d in delta.iterrows():
                output.append(
                    {
                        "model": model,
                        "reference": ref,
                        "protocol": protocol,
                        "split": split,
                        **d.add_prefix("delta_").to_dict(),
                        "pass_cell": d.f1 > 0
                        and d.pr_auc >= 0
                        and d.recall_at_1pct_fpr >= 0
                        and d.fpr <= 0,
                    }
                )
    result = pd.DataFrame(output)
    result["pass_all"] = result.groupby(["reference", "model"]).pass_cell.transform(
        "all"
    )
    differences = out / "differences.csv"
    if check:
        pd.testing.assert_frame_equal(
            result, pd.read_csv(differences), rtol=1e-12, atol=1e-14
        )
    else:
        result.to_csv(differences, index=False)
    print(
        "Qualifying models:",
        result[result.pass_all][["reference", "model"]]
        .drop_duplicates()
        .to_dict("records"),
    )
    print("Verified", len(locked), "locks,", len(data), "evaluations")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--check",
        action="store_true",
        help="Verify existing differences without writing.",
    )
    args = p.parse_args()
    audit(args.out, check=args.check)
