"""Rebuild the deployed detector from one normal-only training file."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from ewids.export_c import export_portable_model_bundle, export_weights_header
from ewids.features import EWIDS_16_FEATURES, load_window_parquet
from ewids.model import EWIDSDetector
from ewids.robustness import chronological_split


def verify(train_path):
    root = Path(__file__).resolve().parents[1]
    normal = load_window_parquet(train_path)
    if normal.is_attack.any() or not normal.Label.eq("Normal").all():
        raise ValueError("Expected only normal windows")
    fit, val = chronological_split(normal)
    model = EWIDSDetector(seed=42, qat_int16=True).fit(
        fit[EWIDS_16_FEATURES].to_numpy(), val, EWIDS_16_FEATURES
    )
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        export_portable_model_bundle(model, out)
        export_weights_header(model, out / "ewids_model_weights.h")
        artifacts = root / "artifacts/models"
        header = root / "firmware/components/ewids_core/include/ewids_model_weights.h"
        blob = (out / "ewids16_v1.ewids").read_bytes()
        with (
            np.load(out / "ewids16_v1.npz") as a,
            np.load(artifacts / "ewids16_v1.npz") as b,
        ):
            matches = sorted(a.files) == sorted(b.files) and all(
                a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k]) for k in a.files
            )
            count = len(a.files)
        return {
            "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
            "fit": len(fit),
            "validation": len(val),
            "purge": len(normal) - len(fit) - len(val),
            "tau": model.tau_int16_,
            "binary_sha256": hashlib.sha256(blob).hexdigest(),
            "binary_match": blob == (artifacts / "ewids16_v1.ewids").read_bytes(),
            "header_match": header.read_text() == (out / header.name).read_text(),
            "array_count": count,
            "arrays_match": matches,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    result = verify(parser.parse_args().train)
    print(json.dumps(result, indent=2))
    if not all(result[k] for k in ("binary_match", "header_match", "arrays_match")):
        raise SystemExit("Training-only reproduction mismatch")
