# Model Compression, Quantization, and Format

EWIDS-16 uses a two-row IEEE-754 FP32 kernel with 4,548 B of parameters. In the original isolated ESP32-S3 comparison, integer weights reduced parameter storage by 45% to 64% and increased latency by 48% to 62%. The comparison applies to these implementations and clock settings.

## 1. Weight savings versus measured ESP32-S3 latency

The detector has 1,024 matrix coefficients across the `16 x 16` whitening matrix $P$ and the four autoencoder weight matrices (`16-16-8-16-16`). Those coefficients take 4,096 bytes in FP32, 2,048 bytes in INT16, and 1,024 bytes in INT8. Adding the biases, preprocessing medians/scales, and branch normalization constants (`452 B` for FP32 and INT16, `600 B` for per-tensor INT8, `868 B` for per-channel INT8) yields total model sizes of **4,548 B** (FP32), **2,500 B** (INT16, saving 2,048 B or 45.03%), **1,624 B** (INT8 per-tensor, saving 2,924 B or 64.29%), and **1,892 B** (INT8 per-channel).

All kernels were timed on an ESP32-S3 at 240 MHz over the same 1,544 normalized Dev windows (median of seven passes after two warm-ups, rotating kernel order). Two-row tiling maintains independent FP32 accumulators while keeping identical per-row summation order, cutting kernel latency by 21.61% relative to single-row FP32 (`38.03 µs` to **`29.81 µs`**) with zero decision changes.

![ESP32-S3 hardware kernel latency and memory headroom](../figures/fig06_esp32s3_cycles_simd_and_memory.png)

| Kernel | Weight bytes | ESP32-S3 latency (µs/window) | Relative to FP32 2-row | Source |
| :--- | ---: | ---: | ---: | :--- |
| **FP32 (2-row tiled, deployed)** | **4,548** | **29.81** | **1.00x** | [tiles.csv](../results/robustness/dev_only/tiles.csv) |
| FP32 (8-row tiled) | 4,548 | 31.63 | 1.06x | [tiles.csv](../results/robustness/dev_only/tiles.csv) |
| FP32 (4-row tiled) | 4,548 | 35.61 | 1.19x | [tiles.csv](../results/robustness/dev_only/tiles.csv) |
| FP32 (1-row scalar FPU) | 4,548 | 38.03 | 1.28x | [tiles.csv](../results/robustness/dev_only/tiles.csv) |
| QAT INT16 PIE 128-bit SIMD | 2,500 | 44.06 | 1.48x | [tiles.csv](../results/robustness/dev_only/tiles.csv) |
| INT8 per-tensor PIE 128-bit SIMD | 1,624 | 48.20 | 1.62x | [board-scores105.csv](../results/device/board-scores105.csv) |
| INT8 per-tensor scalar | 1,624 | 74.53 | 2.50x | [board-scores105.csv](../results/device/board-scores105.csv) |
| QAT INT16 scalar | 2,500 | 77.30 | 2.59x | [board-scores105.csv](../results/device/board-scores105.csv) |

In the separate nine-kernel sweep ([board-scores105.csv](../results/device/board-scores105.csv)), single-row FP32 measured `37.98 µs` and QAT INT16 PIE measured `44.14 µs`, confirming the same ordering. Although 128-bit Xtensa PIE SIMD speeds up INT16 by 1.75x over scalar INT16 and speeds up INT8 by 1.55x over scalar INT8, quantized inference is still slower than the Xtensa single-precision FPU on this small network. With layer widths of only 16 and 8, per-layer fixed-point scaling, 128-bit vector load/pack overhead, 40-bit `ACCX` rounding shifts (`+1024 >> 11`), and conversion back to float32 before the `logf` branch heads cost more cycles than direct two-row FP32 multiply-accumulate loops.

Memory headroom confirms that compressing 4,548 bytes of read-only weights brings no system benefit on ESP32-S3-DevKitC-1U (N16R8):

- The application used for the kernel comparison occupies **809,056 B** (790.09 KiB). It uses 41.15% of the 1,920 KiB factory partition and leaves 1,129.9 KiB free.
- Static DIRAM in that build was **243,383 / 341,760 B** (71.21%, leaving 98,377 B before dynamic allocation). The earlier synthetic workload run recorded a minimum free internal heap of 130.4 KiB. [Build](../results/fp32/verification.json) and [workload](../results/fp32/raw_matrix.csv).
- All 4,548 bytes of FP32 parameters occupy **0.23%** of the app partition. Switching to QAT INT16 saves 2,048 bytes (**0.10%** of the app slot), and INT8 saves 2,924 bytes (**0.15%**), at a latency penalty of +48% to +62%.

## 2. Empirical quantization fidelity and detection accuracy

Source: [results/ewids_quantization_study.csv](../results/ewids_quantization_study.csv) and 20-seed Protocol A runs ([results/robustness/runs_long.csv](../results/robustness/runs_long.csv)).

![Quantization SQNR fidelity and weight-latency Pareto trade-off](../figures/fig07_quantization_pareto_and_sqnr.png)

| Variant | Numeric format | Backend | Weights (B) | SQNR vs FP32 (dB) | Max score error | Test F1 (seed 42) | Test FN (seed 42) | Test AP (20 seeds) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **FP32 (deployed)** | **IEEE-754 binary32** | **Xtensa FPU (2-row)** | **4,548** | **∞** | **0** | **0.9754** | **3** | **0.9900 ± 0.0021** |
| PTQ INT16 | Q6.9 x Q4.11 (no QAT) | Reference | 2,500 | 65.58 | 0.0245 | 0.9754 | 3 | 0.9899 ± 0.0019 |
| QAT INT16 | Q6.9 x Q4.11 (QAT) | PIE 128-bit | 2,500 | 66.16 | 0.0232 | 0.9754 | 3 | 0.9900 ± 0.0021 |
| INT8 per-tensor | Symmetric INT8 | PIE 128-bit | 1,624 | 35.27 | 0.8574 | 0.9746 | 4 | 0.9903 ± 0.0023 |
| INT8 per-channel | Row-wise INT8 | Reference | 1,892 | 37.11 | 0.9019 | 0.9737 | 5 | 0.9898 ± 0.0022 |

SQNR compares raw Test anomaly scores against the FP32 model. QAT INT16 holds 66.16 dB fidelity and matches FP32 on every seed-42 Test confusion count (`614 TP, 833 TN, 28 FP, 3 FN`), because its Q6.9 activation grid (`1/512`) is 128 times finer than the INT8 input grid (`1/4`). INT8 drops roughly 30 dB of score fidelity (maximum score deviation `0.86` to `0.90`) and misses one to two extra attack windows on seed 42 (4 FN for per-tensor, 5 FN for per-channel versus 3 FN for FP32 and INT16). Across 20 Protocol A seeds, mean F1 is 0.9757 for FP32, QAT INT16, PTQ INT16, and INT8 per-tensor, and 0.9754 for INT8 per-channel.

PTQ INT16 and per-channel INT8 are benchmarked using standalone reference C kernels (`355.87 µs` and `396.23 µs` in [ablation.csv](../results/device/ablation.csv)); those timings reflect unoptimized generic loops rather than SIMD implementations.

## 3. Production header and offline reference formats

Production firmware compiles only [ewids_fp32.h](../firmware/components/ewids_core/include/ewids_fp32.h), generated deterministically from Train Normal by [tools/export_fp32.py](../tools/export_fp32.py). No runtime model interpreter or tensor arena is linked.

The integer reference kernels (`ewids_simd.c` and `ewids_model_weights.h`) stay isolated behind `-DEWIDS_REFERENCE_KERNELS`. They compile only for host C17 parity tests and the ESP32-S3 QEMU verification target, contributing zero bytes of code or data to the production binary.

For offline quantization studies and portable serialization, `python/ewids/export_c.py` also defines the 2,520-byte `.ewids` binary container (`EW16` header + 2,500-byte INT16 payload + CRC-32) and the 15,544-byte `.npz` multi-precision archive (`FP32 + INT16 + INT8 + scaler`):

| Offset (bytes) | Length | Little-endian field (`.ewids` reference container) |
| ---: | ---: | :--- |
| 0 | 16 | Header: magic `EW16`, version 1, dimensions `16, 16, 8`, flags 1 |
| 16 | 36 | Nine FP32 scalars: $\nu$, energy median/scale, reconstruction median/scale, FP32/INT16/INT8 thresholds, calibration gate |
| 52 | 192 | Feature medians, scales, and center (16 FP32 values each) |
| 244 | 2,048 | Matrices $P$ and $W_1$ to $W_4$ as signed INT16 (`Q4.11`) |
| 2,292 | 224 | Biases $b_1$ to $b_4$ as signed INT32 (`Q20`) |
| 2,516 | 4 | CRC-32 over the preceding 2,516 bytes (`0x8A820E0B` for seed-42 export) |

The 2,400-byte runtime NVS calibration record (`profile_fp32`) is a separate device structure described in [docs/ARCHITECTURE.md](ARCHITECTURE.md#4-local-calibration-and-nvs-storage).

For the subsequent build with a Flash journal, see [resource usage and validation](BENCHMARKS.md#build-with-local-alert-history).

### Ranking and operating point

On the same held-out windows, the per-tensor INT8 model has the highest average precision (0.989582) and ROC-AUC (0.993720). The FP32 model reaches 0.988374 and 0.993073. These metrics summarize rankings over thresholds. Each numeric mode has its own threshold estimated from normal training data.

At those thresholds the INT8 model detects 613 of 617 positive windows. FP32 and QAT INT16 detect 614. All three flag 28 of 861 normal windows. The resulting F1 scores are 0.974563 and 0.975377 respectively. One additional missed window on these traces gives little evidence of a general advantage. The FP32 kernel was also faster in the isolated device benchmark. [Numeric variants](../results/ewids_quantization_study.csv)
