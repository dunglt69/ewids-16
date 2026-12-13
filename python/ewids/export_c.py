"""Portable model serialization (.npz, .ewids binary + CRC-32, manifest JSON) and C17 header codegen."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from ewids.features import AWID3_SCENARIOS, EWIDS_16_FEATURES
from ewids.model import EWIDSDetector

EWIDS_BIN_MAGIC = b"EW16"
EWIDS_BIN_VERSION = 1


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def export_portable_model_bundle(
    model: EWIDSDetector,
    out_dir: Path,
    stem: str = "ewids16_v1",
) -> dict[str, object]:
    """Export EWIDS-16 as portable .npz, self-verifying .ewids binary, and manifest JSON.

    Binary `.ewids` layout (little-endian, IEEE CRC-32 footer):
      Header (16 B): magic[4]="EW16", version(u16), d_in(u16), d_h1(u16), d_bn(u16), flags(u32)
      Scalars (36 B): 9 x float32 (nu, mE, sE, mR, sR, tau_fp32, tau_int16, tau_int8, cal_gate)
      Scaler (192 B): feat_med[16], feat_scale[16], mu_z[16] (float32)
      Weights S16 (2,048 B): P[256], W1[256], W2[128], W3[128], W4[256] (int16)
      Biases Q20 (224 B): b1[16], b2[8], b3[16], b4[16] (int32)
      Footer (4 B): CRC-32 over all preceding bytes.
      Total = 2,520 bytes (2.46 KB).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{stem}.npz"
    bin_path = out_dir / f"{stem}.ewids"
    manifest_path = out_dir / f"{stem}_manifest.json"

    np.savez_compressed(
        npz_path,
        feature_names=np.array(EWIDS_16_FEATURES, dtype="<U32"),
        feat_med=model.scaler.med_.astype(np.float32),
        feat_scale=model.scaler.scale_.astype(np.float32),
        mu_z=model.mu_z_.astype(np.float32),
        nu=np.float32(model.nu),
        mE=np.float32(model.energy_med_),
        sE=np.float32(model.energy_scale_),
        mR=np.float32(model.recon_med_),
        sR=np.float32(model.recon_scale_),
        tau_fp32=np.float32(model.tau_fp32_),
        tau_int16=np.float32(model.tau_int16_),
        tau_int8=np.float32(model.tau_int8_),
        cal_gate_int16=np.float32(model.cal_gate_int16_),
        P_fp32=model.whiten_mat_.astype(np.float32),
        W1_fp32=model.dae_["W1"].T.astype(np.float32),
        b1_fp32=model.dae_["b1"].astype(np.float32),
        W2_fp32=model.dae_["W2"].T.astype(np.float32),
        b2_fp32=model.dae_["b2"].astype(np.float32),
        W3_fp32=model.dae_["W3"].T.astype(np.float32),
        b3_fp32=model.dae_["b3"].astype(np.float32),
        W4_fp32=model.dae_["W4"].T.astype(np.float32),
        b4_fp32=model.dae_["b4"].astype(np.float32),
        P_s16=model.whiten_s16_.astype(np.int16),
        W1_s16=model.w1_s16_.astype(np.int16),
        b1_q20=model.b1_q20_.astype(np.int32),
        W2_s16=model.w2_s16_.astype(np.int16),
        b2_q20=model.b2_q20_.astype(np.int32),
        W3_s16=model.w3_s16_.astype(np.int16),
        b3_q20=model.b3_q20_.astype(np.int32),
        W4_s16=model.w4_s16_.astype(np.int16),
        b4_q20=model.b4_q20_.astype(np.int32),
        P_s8=model.whiten_s8_.astype(np.int8),
        P_s8_scale=np.float32(model.whiten_s8_scale_),
        W1_s8=model.w1_s8_.astype(np.int8),
        W1_s8_scale=np.float32(model.w1_s8_scale_),
        W2_s8=model.w2_s8_.astype(np.int8),
        W2_s8_scale=np.float32(model.w2_s8_scale_),
        W3_s8_pad16=model.w3_s8_.astype(np.int8),
        W3_s8_scale=np.float32(model.w3_s8_scale_),
        W4_s8=model.w4_s8_.astype(np.int8),
        W4_s8_scale=np.float32(model.w4_s8_scale_),
    )

    chunks = [
        struct.pack("<4sHHHHI", EWIDS_BIN_MAGIC, EWIDS_BIN_VERSION, 16, 16, 8, 1),
        struct.pack(
            "<9f",
            float(model.nu),
            float(model.energy_med_),
            float(model.energy_scale_),
            float(model.recon_med_),
            float(model.recon_scale_),
            float(model.tau_fp32_),
            float(model.tau_int16_),
            float(model.tau_int8_),
            float(model.cal_gate_int16_),
        ),
        model.scaler.med_.astype("<f4").tobytes(),
        model.scaler.scale_.astype("<f4").tobytes(),
        model.mu_z_.astype("<f4").tobytes(),
        model.whiten_s16_.astype("<i2").tobytes(),
        model.w1_s16_.astype("<i2").tobytes(),
        model.w2_s16_.astype("<i2").tobytes(),
        model.w3_s16_.astype("<i2").tobytes(),
        model.w4_s16_.astype("<i2").tobytes(),
        model.b1_q20_.astype("<i4").tobytes(),
        model.b2_q20_.astype("<i4").tobytes(),
        model.b3_q20_.astype("<i4").tobytes(),
        model.b4_q20_.astype("<i4").tobytes(),
    ]
    body = b"".join(chunks)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    blob = body + struct.pack("<I", crc)
    bin_path.write_bytes(blob)

    manifest = {
        "model_name": "EWIDS-16",
        "format_version": EWIDS_BIN_VERSION,
        "architecture": {
            "input_dim": 16,
            "hidden_dim": 16,
            "bottleneck_dim": 8,
            "branches": [
                "Ledoit-Wolf Shrinkage-Whitened Student-t Subspace Energy",
                "QAT 16-16-8-16-16 Heavy-Tailed Denoising Autoencoder",
            ],
            "quantization": {
                "production_mode": "QAT_INT16",
                "activation_format": "Q6.9 (scale=512)",
                "weight_format": "Q4.11 (scale=2048)",
                "accumulator_format": "Q10.20 (40-bit Xtensa ACCX / int64_t)",
                "rounding": "round-half-up (+1024 >> 11)",
            },
        },
        "features": list(EWIDS_16_FEATURES),
        "thresholds": {
            "tau_fp32": float(model.tau_fp32_),
            "tau_int16": float(model.tau_int16_),
            "tau_int8": float(model.tau_int8_),
            "cal_gate_int16": float(model.cal_gate_int16_),
        },
        "artifacts": {
            "ewids_binary": {
                "filename": bin_path.name,
                "size_bytes": len(blob),
                "crc32_hex": f"0x{crc:08X}",
                "sha256": _sha256_bytes(blob),
            },
            "npz_bundle": {
                "filename": npz_path.name,
                "size_bytes": npz_path.stat().st_size,
                "sha256": _sha256_bytes(npz_path.read_bytes()),
            },
        },
        "exact_weight_bytes": {
            "fp32": 4548,
            "int16": 2500,
            "int8_per_tensor": 1624,
            "int8_per_channel": 1892,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def export_c_headers(
    model: EWIDSDetector,
    df_dev: pd.DataFrame,
    weights_header: Path,
    test_vectors_header: Path,
) -> None:
    """Emit deterministic, 16-byte aligned C17 headers for ewids_core and host/QEMU verification."""

    export_weights_header(model, weights_header)
    export_test_vectors(model, df_dev, test_vectors_header)


def export_weights_header(model: EWIDSDetector, weights_header: Path) -> None:
    """The deployable C tables depend only on the fitted detector."""
    def fmt_f32(name: str, arr: np.ndarray, hot: bool = False) -> str:
        vals = ", ".join(f"{float(v):.8e}f" for v in arr.ravel())
        attr = "EWIDS_HOT_DATA " if hot else ""
        return f"static const float {attr}{name}[{arr.size}] __attribute__((aligned(16))) = {{ {vals} }};\n"

    def fmt_int(ctype: str, name: str, arr: np.ndarray, hot: bool = False) -> str:
        vals = ", ".join(str(int(v)) for v in arr.ravel())
        attr = "EWIDS_HOT_DATA " if hot else ""
        return f"static const {ctype} {attr}{name}[{arr.size}] __attribute__((aligned(16))) = {{ {vals} }};\n"

    hdr_lines = [
        "#ifndef EWIDS_MODEL_WEIGHTS_H",
        "#define EWIDS_MODEL_WEIGHTS_H",
        "",
        "#include <stdint.h>",
        "#include \"ewids_attr.h\"",
        "",
        "/* Auto-generated deterministically from Fit_Normal (0% attack labels) by ewids.export_c */",
        "#define EWIDS_D_IN   16",
        "#define EWIDS_D_H1   16",
        "#define EWIDS_D_BN    8",
        f"#define EWIDS_NU_F            {model.nu:.6f}f",
        f"#define EWIDS_ME_F            {model.energy_med_:.8e}f",
        f"#define EWIDS_SE_F            {model.energy_scale_:.8e}f",
        f"#define EWIDS_MR_F            {model.recon_med_:.8e}f",
        f"#define EWIDS_SR_F            {model.recon_scale_:.8e}f",
        f"#define EWIDS_TAU_FP32_F      {model.tau_fp32_:.8e}f",
        f"#define EWIDS_TAU_INT16_F     {model.tau_int16_:.8e}f",
        f"#define EWIDS_TAU_INT8_F      {model.tau_int8_:.8e}f",
        f"#define EWIDS_CAL_GATE_F      {model.cal_gate_int16_:.8e}f",
        f"#define EWIDS_P_S8_SCALE_F    {model.whiten_s8_scale_:.8e}f",
        f"#define EWIDS_W1_S8_SCALE_F   {model.w1_s8_scale_:.8e}f",
        f"#define EWIDS_W2_S8_SCALE_F   {model.w2_s8_scale_:.8e}f",
        f"#define EWIDS_W3_S8_SCALE_F   {model.w3_s8_scale_:.8e}f",
        f"#define EWIDS_W4_S8_SCALE_F   {model.w4_s8_scale_:.8e}f",
        "",
        fmt_f32("EWIDS_FEAT_MED", model.scaler.med_),
        fmt_f32("EWIDS_FEAT_SCALE", model.scaler.scale_),
        fmt_f32("EWIDS_MU_Z", model.mu_z_, hot=True),
        fmt_f32("EWIDS_P_FP32", model.whiten_mat_),
        fmt_f32("EWIDS_W1_FP32", model.dae_["W1"].T),
        fmt_f32("EWIDS_B1_FP32", model.dae_["b1"]),
        fmt_f32("EWIDS_W2_FP32", model.dae_["W2"].T),
        fmt_f32("EWIDS_B2_FP32", model.dae_["b2"]),
        fmt_f32("EWIDS_W3_FP32", model.dae_["W3"].T),
        fmt_f32("EWIDS_B3_FP32", model.dae_["b3"]),
        fmt_f32("EWIDS_W4_FP32", model.dae_["W4"].T),
        fmt_f32("EWIDS_B4_FP32", model.dae_["b4"]),
        fmt_int("int16_t", "EWIDS_P_S16", model.whiten_s16_, hot=True),
        fmt_int("int16_t", "EWIDS_W1_S16", model.w1_s16_, hot=True),
        fmt_int("int32_t", "EWIDS_B1_Q20", model.b1_q20_, hot=True),
        fmt_int("int16_t", "EWIDS_W2_S16", model.w2_s16_, hot=True),
        fmt_int("int32_t", "EWIDS_B2_Q20", model.b2_q20_, hot=True),
        fmt_int("int16_t", "EWIDS_W3_S16", model.w3_s16_, hot=True),
        fmt_int("int32_t", "EWIDS_B3_Q20", model.b3_q20_, hot=True),
        fmt_int("int16_t", "EWIDS_W4_S16", model.w4_s16_, hot=True),
        fmt_int("int32_t", "EWIDS_B4_Q20", model.b4_q20_, hot=True),
        fmt_int("int8_t", "EWIDS_P_S8", model.whiten_s8_),
        fmt_int("int8_t", "EWIDS_W1_S8", model.w1_s8_),
        fmt_int("int8_t", "EWIDS_W2_S8", model.w2_s8_),
        fmt_int("int8_t", "EWIDS_W3_S8_PAD16", model.w3_s8_),
        fmt_int("int8_t", "EWIDS_W4_S8", model.w4_s8_),
        "#endif /* EWIDS_MODEL_WEIGHTS_H */",
        "",
    ]
    weights_header.parent.mkdir(parents=True, exist_ok=True)
    weights_header.write_text("\n".join(hdr_lines), encoding="utf-8")


def export_test_vectors(model: EWIDSDetector, df_dev: pd.DataFrame, test_vectors_header: Path) -> None:
    """Use labeled Dev windows only for host/emulator verification."""
    # 120 stratified chronological windows from Sandbox_Dev (0% Blind_Vault data)
    samples: list[pd.DataFrame] = []
    for scen in AWID3_SCENARIOS:
        sub_norm = (
            df_dev[(df_dev["Scenario"] == scen) & (df_dev["is_attack"] == 0)]
            .sort_values("seq_idx")
            .head(12)
        )
        sub_atk = (
            df_dev[(df_dev["Scenario"] == scen) & (df_dev["is_attack"] == 1)]
            .sort_values("seq_idx")
            .head(12)
        )
        samples.extend([sub_norm, sub_atk])
    df_tv = pd.concat(samples, ignore_index=True)

    x_tv = df_tv[EWIDS_16_FEATURES].to_numpy(dtype=np.float32)
    xl_tv = np.sign(x_tv) * np.log1p(np.abs(x_tv))
    z_tv = np.clip(
        (xl_tv - model.scaler.med_.astype(np.float32)) / model.scaler.scale_.astype(np.float32),
        np.float32(-32.0),
        np.float32(32.0),
    )
    ref_fp32 = model.raw_window_score(z_tv.astype(np.float64), mode="fp32")
    ref_s16 = model.raw_window_score(z_tv.astype(np.float64), mode="int16")
    ref_s8 = model.raw_window_score(z_tv.astype(np.float64), mode="int8")
    y_tv = df_tv["is_attack"].to_numpy(dtype=int)
    scen_map = {name: idx + 1 for idx, name in enumerate(AWID3_SCENARIOS)}
    scen_ids = np.array([scen_map[str(s)] for s in df_tv["Scenario"].to_numpy()], dtype=np.uint8)

    tv_lines = [
        "#ifndef EWIDS_TEST_VECTORS_H",
        "#define EWIDS_TEST_VECTORS_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define EWIDS_TV_COUNT {len(df_tv)}",
        "static const float EWIDS_TV_X[EWIDS_TV_COUNT][16] = {",
    ]
    for row in x_tv:
        tv_lines.append("    { " + ", ".join(f"{float(v):.8e}f" for v in row) + " },")
    tv_lines.append("};")
    tv_lines.append(
        "static const uint8_t EWIDS_TV_LABEL[EWIDS_TV_COUNT] = { "
        + ", ".join(map(str, y_tv))
        + " };"
    )
    tv_lines.append(
        "static const uint8_t EWIDS_TV_SCENARIO[EWIDS_TV_COUNT] = { "
        + ", ".join(map(str, scen_ids))
        + " };"
    )
    tv_lines.append(
        "static const float EWIDS_TV_REF_FP32[EWIDS_TV_COUNT] = { "
        + ", ".join(f"{float(v):.8e}f" for v in ref_fp32)
        + " };"
    )
    tv_lines.append(
        "static const float EWIDS_TV_REF_S16[EWIDS_TV_COUNT] = { "
        + ", ".join(f"{float(v):.8e}f" for v in ref_s16)
        + " };"
    )
    tv_lines.append(
        "static const float EWIDS_TV_REF_S8[EWIDS_TV_COUNT] = { "
        + ", ".join(f"{float(v):.8e}f" for v in ref_s8)
        + " };"
    )
    tv_lines.append("#endif /* EWIDS_TEST_VECTORS_H */\n")
    test_vectors_header.parent.mkdir(parents=True, exist_ok=True)
    test_vectors_header.write_text("\n".join(tv_lines), encoding="utf-8")
