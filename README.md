# EWIDS-16: A Passive Dual-Branch Edge Intrusion Detection System for 2.4 GHz Wi-Fi on ESP32-S3

**Le Tri Dung** · School of Electrical and Electronic Engineering, Hanoi University of Science and Technology

[![CI](https://github.com/dunglt69/ewids-16/actions/workflows/ci.yml/badge.svg)](https://github.com/dunglt69/ewids-16/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/dunglt69/ewids-16?logo=github&label=Release)](https://github.com/dunglt69/ewids-16/releases)
[![ESP32-S3](https://img.shields.io/badge/Target-ESP32--S3-E7352C?logo=espressif&logoColor=white)](docs/HARDWARE.md)
[![ESP-IDF](https://img.shields.io/badge/ESP--IDF-FreeRTOS%20SMP-F57C00?logo=espressif&logoColor=white)](docs/REPRODUCING.md)
[![License](https://img.shields.io/github/license/dunglt69/ewids-16?label=License)](LICENSE)

EWIDS-16 is a standalone passive 2.4 GHz IEEE 802.11 Layer-2 intrusion detection sensor built for the dual-core ESP32-S3. It parses frame headers in receive-only promiscuous mode (`WIFI_MODE_NULL`), extracts 16 protocol and time-frequency DSP features every 250 ms, scores each window with a normal-only dual-branch FP32 detector (`16-16-8-16-16`), and drives local OLED, RGB LED, and buzzer alerts without requiring cloud connectivity or attack labels during training.

[Architecture](#architecture) · [Quantization Trade-Off](#why-fp32-outperforms-int16int8-on-esp32-s3) · [Benchmarks](#multi-model-benchmarks) · [Hardware Verification](#esp32-s3-hardware-verification) · [Quick Start](#quick-start) · [Documentation](#documentation) · [Citation](#author-and-citation)

---

## Architecture

![EWIDS-16 System Architecture](figures/fig00_system_architecture.png)

- **Core 0 (`PRO_CPU`) passive capture:** Sniffs 2.4 GHz channels 1 to 13 in `WIFI_MODE_NULL`, inspects Layer-2 headers only (up to 512 B for management/RSN frames, 64 B for control/data), rate-limits floods with a token bucket, and passes compact events across a 512-slot lock-free SPSC ring buffer.
- **Core 1 (`APP_CPU`) DSP front end:** Groups events into timestamp-aligned 250 ms windows per channel, maintains a 32-BSSID state table, and computes 16 features across four planes (management dynamics, BSSID/RSN/TSF integrity, RSSI 3-pt Median + gated Dual-IIR / 64-pt Hann-FFT / level-2 Haar DWT / Wiener SFM, and airtime/EAPOL asymmetry).
- **Dual-branch normal-only detector:** Combines whitened Student-t subspace energy (Ledoit-Wolf shrinkage, $\nu = 3$) and a `16-16-8-16-16` denoising autoencoder trained exclusively on normal traffic, followed by a causal spike suppressor $s[t] = 0.75\,a[t] + 0.25\,\min(a[t], a[t-1])$ and threshold `tau = 9.604947` (`FP32_TAU = 9.604947090f`).
- **Poison-resistant site calibration & local UI:** Re-centers only the 9 ambient traffic features when a clean-window risk gate (`FP32_GATE = 13.020349`) passes, persists a CRC-32 checked 2,400-byte profile in NVS (`profile_fp32`), and drives an I2C OLED (8 s auto-sleep with awake-hold on events), WS2812B LED, and active-low PNP buzzer.

---

## Why FP32 Outperforms INT16/INT8 on ESP32-S3

> [!NOTE]
> Integer quantization shrinks EWIDS-16's 1,024 matrix coefficients by 2 to 3 KiB, but runs **48% to 62% slower** than two-row tiled FP32 on ESP32-S3 at 240 MHz. With `1,132.7 KiB` of free app Flash (`41.0%` used) and `130.4 KiB` of free internal heap, deploying FP32 gives lower latency and exact floating-point score fidelity.

![ESP32-S3 Kernel Latency and Memory Headroom](figures/fig06_esp32s3_cycles_simd_and_memory.png)

| Kernel (ESP32-S3, 240 MHz, 1,544 Dev vectors) | Weight bytes | Latency (µs/window) | Relative latency | SQNR vs FP32 | Test F1 (seed 42) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **FP32 (2-row tiled, deployed)** | **4,548** | **29.81** | **1.00x** | **∞** | **0.9754** |
| FP32 (1-row scalar FPU) | 4,548 | 38.03 | 1.28x | ∞ | 0.9754 |
| QAT INT16 (Xtensa PIE 128-bit SIMD) | 2,500 | 44.06 | 1.48x | 66.16 dB | 0.9754 |
| INT8 per-tensor (Xtensa PIE 128-bit SIMD) | 1,624 | 48.20 | 1.62x | 35.27 dB | 0.9746 |
| QAT INT16 (scalar C reference) | 2,500 | 77.30 | 2.59x | 66.16 dB | 0.9754 |

Full Pareto plots, SQNR analysis, and offline container formats are documented in [docs/QUANTIZATION.md](docs/QUANTIZATION.md).

---

## Multi-Model Benchmarks

Evaluated on Held-Out AWID3 Test (`1,478` windows across `Deauth`, `Disas`, `(Re)Assoc`, `Rogue_AP`, `Evil_Twin`) against 15 normal-only baselines and 6 supervised classifiers under leakage-controlled splits (**Protocol A**: 20 chronological seeds; **Protocol B**: 5 purged folds x 4 seeds; [results/robustness/fullbench_runs_long.csv](results/robustness/fullbench_runs_long.csv)):

<table>
  <tr>
    <td width="50%"><img src="figures/fig02a_metric_pr_auc.png" alt="Held-Out Test PR-AUC"></td>
    <td width="50%"><img src="figures/fig02b_metric_roc_auc.png" alt="Held-Out Test ROC-AUC"></td>
  </tr>
  <tr>
    <td width="50%"><img src="figures/fig02c_metric_recall_at_1pct_fpr.png" alt="Held-Out Test Recall at 1% FPR"></td>
    <td width="50%"><img src="figures/fig02d_metric_f1_operating.png" alt="Held-Out Test Operating F1"></td>
  </tr>
</table>

- **Threshold-free ranking:** EWIDS-16 ranks first across all 16 normal-only detectors in both protocols on **PR-AUC (`0.9900` A / `0.9885` B)**, **ROC-AUC (`0.9938` A / `0.9931` B)**, and **Recall at FPR <= 1% (`74.2%` A / `71.9%` B)**.
- **Operating-F1 trade-off (transparent comparison):** Under a single Dev-selected operating rule (`rule=selected`), Gaussian Mahalanobis (`0.9778`) and PCA (`0.9762`) sit `0.0018` and `0.0002` above EWIDS-16 (`0.9760`) in Protocol A (overlapping 95% CIs in Protocol B), while Gaussian Mahalanobis drops `30.9` percentage points on Recall at 1% FPR (`43.3%` vs `74.2%`).
- **Zero-day generalization:** Supervised tree/MLP models drop sharply when an attack family is held out (`XGBoost` F1 `0.5528`, `ExtraTrees` PR-AUC `0.9409`), whereas normal-only EWIDS-16 retains `F1 = 0.9754` and `PR-AUC = 0.9884`.

Complete 22-model tables, per-attack recall, DSP/component ablations, and CPU/GPU/ESP32-S3 timings are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## ESP32-S3 Hardware Verification

### Deterministic UART feature parity

Replaying all 3,720 AWID3 calibration, Dev, and Test feature vectors over UART to an ESP32-S3-DevKitC-1U (no labels sent to the MCU) matched Python on **every decision** (`0` mismatches, max score difference `3.76e-6`; [results/fp32/parity.json](results/fp32/parity.json)):

| Split | Windows | TP | TN | FP | FN | F1 | Recall | Python mismatches |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibration (Train Normal) | 698 | 0 | 697 | 1 | 0 | - | - | 0 |
| Dev | 1,544 | 629 | 894 | 16 | 5 | 0.9836 | 99.21% | 0 |
| Test | 1,478 | 614 | 833 | 28 | 3 | 0.9754 | 99.51% | 0 |

### Receive-path load & resource footprint

- **Binary & memory ([verification.json](results/fp32/verification.json)):** `806,160 B` (`787.27 KiB`, `41.0%` of the 1,920 KiB app slot), `243,335 / 341,760 B` (`71.2%`) static DIRAM, flat **`130.4 KiB`** minimum free internal heap (`39.6%` RAM used).
- **Pre-warmed 3 x 5 min isolated synthetic frame replays ([raw_matrix.csv](results/fp32/raw_matrix.csv)):** After a 12-minute thermal pre-warm (`42.1 -> 47.1 °C`), all **`3,600 / 3,600`** measured windows stayed `LOCKED_CLEAN` at steady **`47.1 °C`** median across `idle` (`47.1 °C`), `mixed` (`47.1 °C`), and `stress` (`47.1-48.1 °C`), with zero SPSC drops/sheds/overflows and `win_us` p95 of **`1.828 ms`** (idle), **`1.315 ms`** (mixed), and **`1.328 ms`** (stress; max `2.345 ms` vs 250 ms deadline).
- **Separated timing regimes:** Isolated UART-free kernel **`29.81 µs`** (`tiles.csv`); 250 ms receive-pipeline inference **`30.09 µs`** (idle) / **`30.02 µs`** (mixed; stress reuses the `29.49 µs` gate pass); per-row UART replay **`67.83 µs`** median (`printf`/`strtof` evicts `logf` from Flash I-cache between rows).

![ESP32-S3 Isolated Synthetic Frame Replay Load Matrix](results/fp32/fig11_raw_matrix.png)

---

## Hardware & Local Interface

| Module | ESP32-S3 Connection |
| :--- | :--- |
| ESP32-S3-DevKitC-1U (N16R8) + 2.4 GHz IPEX1 antenna | USB-C power & 115200-baud UART |
| 0.96" I2C OLED (`SSD1306` / `SSD1315`, `0x3C`) | `SDA GPIO8`, `SCL GPIO9`, `+3.3 V` |
| 3-pin passive buzzer module (active-low PNP) | `I/O GPIO4`, `+3.3 V` |
| Onboard WS2812B RGB LED & `BOOT` button | `GPIO48`, `GPIO0` |

<details>
<summary>OLED layout and button behavior</summary>

```text
EWIDS-16  CH: 6
STATUS: IDLE            (or ABNORMAL)

BSSID:                  (shown during a confirmed live alert)
AA:BB:CC:DD:EE:FF
SSID: Lab-WiFi          (when observed in beacons or probes)

CPU:11.1% RAM:32.1%
TEMPERATURE: 42 C
```

- **Short `BOOT` press:** wakes the OLED for 8 s or mutes an active alarm.
- **Hold `BOOT` >= 2.5 s:** triggers clean-window baseline recalibration (saved to NVS on pass; auto-rollback on contamination).
- Network identity lines remain blank while idle; die temperature rounds to whole degrees on OLED while UART preserves calibrated fractional readings.

</details>

Full KiCad schematic, BOM, pinout, and 0-error ERC report are in [docs/HARDWARE.md](docs/HARDWARE.md).

---

## Quick Start

### 1. Flash prebuilt firmware (no ESP-IDF required)

Download `ewids16-esp32s3-v1.0.0-merged.bin` and `SHA256SUMS` from [Releases](https://github.com/dunglt69/ewids-16/releases) and flash at offset `0x0`:

```sh
esptool --chip esp32s3 -p PORT -b 460800 --before default_reset --after hard_reset \
  write_flash --flash_mode dio --flash_freq 80m --flash_size 16MB \
  0x0 ewids16-esp32s3-v1.0.0-merged.bin
```

Or build from source with ESP-IDF (`v5.x`):

```sh
cd firmware
idf.py set-target esp32s3
idf.py build
idf.py -p PORT flash monitor
```

After initial cold calibration (24 clean windows), sending `STATUS` at 115200 baud returns `fw="1.0.0"`, `model="EWIDS-16 FP32"`, and `mode=0` (`LIVE`).

### 2. Python environment & offline verification

```sh
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e .

python -m unittest discover -s tests -v
make host-test
make rx-trace
```

### 3. Reproduce benchmarks, figures, and board profiling

```sh
export EWIDS_DATA_DIR=/path/to/derived_awid3_parquet
make benchmark
make figures
```

Full step-by-step instructions for AWID3 feature extraction, 22-model multi-seed protocols, QEMU verification, pre-warmed `3 x 5 min` receive-path replay, and UART parity checks are documented in [docs/REPRODUCING.md](docs/REPRODUCING.md).

---

## Repository Layout & Documentation

```text
ewids-16/
├── firmware/          # ESP-IDF C17 dual-core firmware, ewids_core DSP/FP32 engine, host & QEMU tests
├── python/ewids/      # Feature extraction, detector training, 22-model benchmarks, figure generation
├── tools/             # Deterministic FP32 export, UART hardware replay, synthetic lab harness, RX scorer
├── tests/             # Regression tests for splits, calibration locks, exports, and release evidence
├── hardware/          # KiCad schematic, BOM, netlist, and ERC report (0 errors)
├── results/           # Locked hardware parity, 3x5 min load matrix, and multi-seed benchmark CSV/JSONs
├── figures/           # Publication-ready PNG/PDF figures (reproducible via `make figures`)
└── docs/              # Technical documentation
```

| Document | Contents |
| :--- | :--- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Dual-core FreeRTOS design, 16 DSP features, detector equations, NVS schema, UART CLI, offline RX scorer |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | ESP32-S3 verification, 22-model Protocols A/B comparisons, ablations, CPU/GPU/MCU timings |
| [docs/QUANTIZATION.md](docs/QUANTIZATION.md) | Measured ESP32-S3 latency vs weight-size trade-off (FP32 vs QAT INT16 vs INT8), SQNR, binary formats |
| [docs/HARDWARE.md](docs/HARDWARE.md) | KiCad schematic, pinout, power rail notes, 0-error ERC report, and BOM |
| [docs/REPRODUCING.md](docs/REPRODUCING.md) | Step-by-step software, QEMU, synthetic lab matrix, and UART parity reproduction commands |
| [SECURITY.md](SECURITY.md) | Trust boundaries, passive operation notice, and responsible disclosure |

---

## Author and Citation

**Le Tri Dung**  
School of Electrical and Electronic Engineering, Hanoi University of Science and Technology

Citation metadata is provided in [CITATION.cff](CITATION.cff).

```bibtex
@software{le2026ewids16,
  author      = {Le, Tri Dung},
  title       = {{EWIDS-16: A Passive Dual-Branch Edge Intrusion Detection System for 2.4 GHz Wi-Fi on ESP32-S3}},
  version     = {1.0.0},
  year        = {2026},
  institution = {School of Electrical and Electronic Engineering, Hanoi University of Science and Technology},
  url         = {https://github.com/dunglt69/ewids-16},
  license     = {Apache-2.0}
}
```

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for full terms.
