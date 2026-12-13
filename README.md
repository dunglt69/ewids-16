# EWIDS-16: A Passive Dual-Branch Edge Intrusion Detection System for 2.4 GHz Wi-Fi on ESP32-S3

**Le Tri Dung** · School of Electrical and Electronic Engineering, Hanoi University of Science and Technology

[![Release](https://img.shields.io/badge/Release-v1.0.0-2EA043?logo=github&logoColor=white)](https://github.com/dunglt69/ewids-16/releases)
[![ESP32-S3](https://img.shields.io/badge/ESP32--S3-Dual--Core%20Xtensa%20LX7-E7352C?logo=espressif&logoColor=white)](docs/HARDWARE.md)
[![ESP-IDF](https://img.shields.io/badge/ESP--IDF-v5.x%20FreeRTOS-F57C00?logo=espressif&logoColor=white)](docs/REPRODUCING.md)
[![C17](https://img.shields.io/badge/C-C17-3B82F6?logo=c&logoColor=white)](docs/ARCHITECTURE.md)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![KiCad](https://img.shields.io/badge/KiCad-0%20ERC%20Errors-314CB0?logo=kicad&logoColor=white)](docs/HARDWARE.md)  
[![Detector](https://img.shields.io/badge/Detector-2--Row%20FP32%20%7C%2029.81%20%C2%B5s-00897B)](docs/QUANTIZATION.md)
[![AWID3 Test](https://img.shields.io/badge/AWID3%20Test-F1%200.9754%20%7C%20AP%200.9884-7C3AED)](docs/BENCHMARKS.md)
[![Board Parity](https://img.shields.io/badge/Board%20Parity-0%20%2F%203%2C720%20Mismatches-2EA043)](results/fp32/parity.json)
[![License](https://img.shields.io/badge/License-Apache--2.0-2EA043)](LICENSE)

**EWIDS-16 v1.0.0** is a standalone passive 2.4 GHz IEEE 802.11 Layer-2 intrusion detection sensor implemented on a dual-core ESP32-S3 microcontroller. Core 0 parses management, control, and data frame headers in receive-only promiscuous mode (`WIFI_MODE_NULL`), while Core 1 extracts 16 protocol and time-frequency DSP features every 250 ms, evaluates a two-row IEEE-754 FP32 unsupervised detector (`16-16-8-16-16`), and drives local alerts after two consecutive eligible detections.

![System architecture](figures/fig00_system_architecture.png)

## Detector and precision choice

EWIDS-16 combines two normal-only anomaly branches: whitened Student-t subspace energy (Ledoit-Wolf shrinkage covariance, $\nu = 3$) and a `16-16-8-16-16` denoising autoencoder. The two standardized branch scores are averaged and passed through a causal spike suppressor $s[t] = 0.75\,a[t] + 0.25\,\min(a[t], a[t-1])$. Training uses normal traffic only. [tools/export_fp32.py](tools/export_fp32.py) verifies the frozen Train Normal calibration hash and writes [ewids_fp32.h](firmware/components/ewids_core/include/ewids_fp32.h) with operating threshold **`tau = 9.604947`** (`FP32_TAU = 9.604947090f`) and raw calibration gate **`13.020349`** (`FP32_GATE = 13.02034855f`).

> [!NOTE]
> **Why FP32 instead of INT16/INT8?** On ESP32-S3 at 240 MHz, QAT INT16 PIE (`2,500 B`) and INT8 PIE (`1,624 B`) reduce model weight bytes by 2,048 to 2,924 bytes relative to FP32 (`4,548 B`), but execute **48% to 62% slower** (`44.06 µs` and `48.20 µs` vs **`29.81 µs`** for two-row tiled FP32). Because `v1.0.0` occupies 41.0% of its 1,920 KiB factory Flash slot (`1,132.7 KiB` free) and maintains `130.6 KiB` of free internal heap, trading latency and score fidelity for 2 to 3 KiB of Flash is counterproductive. Full hardware measurements and Pareto plots are in [docs/QUANTIZATION.md](docs/QUANTIZATION.md).

## ESP32-S3 hardware verification

All 3,720 calibration, Dev, and Test feature vectors replayed over UART to an ESP32-S3-DevKitC-1U matched Python on every decision (`0` mismatches, max score difference `3.76e-6`).

| Split | Windows | TP | TN | FP | FN | F1 | Python mismatches |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibration (Train Normal) | 698 | 0 | 697 | 1 | 0 | - | 0 |
| Dev | 1,544 | 629 | 894 | 16 | 5 | 0.9836 | 0 |
| Test | 1,478 | 614 | 833 | 28 | 3 | 0.9754 | 0 |

On Test, recall is 99.51%, specificity is 96.75%, and Python average precision is 0.9884 (`ROC-AUC 0.9931`). These counts measure single-window decisions on studied AWID3 recordings; live alerts add two-window debounce and frame-validity checks, and UART feature replay does not exercise RF reception. Evidence: [results/fp32/parity.json](results/fp32/parity.json) and [results/fp32/calibration.json](results/fp32/calibration.json).

The `v1.0.0` binary occupies **806,160 bytes** (`787.27 KiB`, 41.0% of the 1,920 KiB app partition) and **243,335 / 341,760 bytes** (71.2%) of static DIRAM. Three isolated 75-second synthetic frame replays (300 measured windows each after 40 warm-up windows, radio off) completed with zero ring drops, zero window overflows, flat `130.6 KiB` minimum free internal heap (`39.5%` RAM used), and Core 1 compute `win_us` p95 of **1.102 ms** (idle), **1.283 ms** (mixed), and **1.327 ms** (stress), with a single RX discard in stress and maximum compute time `2.324 ms` against the 250 ms window deadline.

Timing depends on execution context and should not be mixed across regimes: the isolated UART-free kernel runs in **29.81 µs** (`tiles.csv`), live receive-pipeline inference runs in **30.09 µs** (idle) and **30.02 µs** (mixed, reusing the `30.36 µs` gate pass in stress), and per-row UART replay runs in **67.83 µs** median (`67.89 µs` p95) because serial `printf`/`strtof` between vectors evicts `logf` from the Flash instruction cache. Evidence: [results/fp32/raw_matrix.csv](results/fp32/raw_matrix.csv) and [results/fp32/verification.json](results/fp32/verification.json).

![Isolated synthetic frame replay load matrix](results/fp32/fig11_raw_matrix.png)

## Multi-model comparison

Across 16 normal-only detectors and 6 supervised baselines on Held-Out Test (Protocol A: 20 chronological seeds; Protocol B: 5 purged folds x 4 seeds; [results/robustness/fullbench_runs_long.csv](results/robustness/fullbench_runs_long.csv)), EWIDS-16 leads all normal-only models on threshold-free ranking metrics: **PR-AUC `0.9900` (A) / `0.9885` (B)**, **ROC-AUC `0.9938` (A) / `0.9931` (B)**, and **Recall at FPR <= 1% of `74.2%` (A) / `71.9%` (B)**. At a single Dev-selected operating threshold, Gaussian Mahalanobis (`0.9778`) and PCA (`0.9762`) edge EWIDS-16 (`0.9760`) by `0.0018` and `0.0002` F1 in Protocol A (overlapping 95% CIs in Protocol B), while Gaussian Mahalanobis drops by `30.9` percentage points on Recall at 1% FPR (`43.3%` vs `74.2%`) and `0.0148` on PR-AUC (`0.9752` vs `0.9900`). Supervised classifiers collapse under zero-day family holdout (`XGBoost` F1 `0.5528`, `ExtraTrees` PR-AUC `0.9409`).

Standalone per-metric plots: [PR-AUC](figures/fig02a_metric_pr_auc.png) | [ROC-AUC](figures/fig02b_metric_roc_auc.png) | [Recall at 1% FPR](figures/fig02c_metric_recall_at_1pct_fpr.png) | [Operating F1](figures/fig02d_metric_f1_operating.png). Full tables and ablations are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Build and verify

Use ESP-IDF (v5.x) for the `esp32s3` target:

```sh
cd firmware
idf.py set-target esp32s3
idf.py build
idf.py -p PORT flash monitor
```

After initial cold calibration (24 clean windows), sending `STATUS` at 115200 baud reports `fw="1.0.0"`, `model="EWIDS-16 FP32"`, and `mode=0` (`LIVE`). The OLED auto-sleeps 8 s after idle periods or completed activity, and a short `BOOT` press wakes it or mutes an active alarm.

Documentation: [Architecture and UART](docs/ARCHITECTURE.md) | [Benchmarks and Ablations](docs/BENCHMARKS.md) | [Quantization Trade-off](docs/QUANTIZATION.md) | [Reproducing Results](docs/REPRODUCING.md) | [Hardware and BOM](docs/HARDWARE.md) | [Security](SECURITY.md)

## Hardware

| Part | Connection |
| :--- | :--- |
| ESP32-S3-DevKitC-1U (N16R8) with 2.4 GHz IPEX1 antenna | USB-C power and 115200-baud UART |
| 0.96" I2C OLED (SSD1306 / SSD1315, `0x3C`) | SDA GPIO8, SCL GPIO9, +3.3 V |
| 3-pin passive buzzer module (active-low PNP) | I/O GPIO4, +3.3 V |
| Onboard WS2812B RGB LED and `BOOT` button | GPIO48, GPIO0 |

Full schematic, pinout, ERC report, and BOM are in [docs/HARDWARE.md](docs/HARDWARE.md).

### Display and storage

At boot, the OLED displays a startup progress bar and loads the CRC-32 verified NVS profile (`profile_fp32`), or runs 6 s of clean-window learning (24 windows) when no profile is stored. During monitoring it renders:

```text
EWIDS-16  CH: 6
STATUS: IDLE            (or ABNORMAL)

BSSID:                  (shown during a confirmed live alert)
AA:BB:CC:DD:EE:FF
SSID: Lab-WiFi          (when observed in beacons or probes)

CPU:11.1% RAM:32.1%
TEMPERATURE: 42 C
```

Network identity rows stay blank while idle. During a confirmed live alert, the display holds the inferred victim BSSID (or candidate AP BSSID for a rogue AP tag) and rounds die temperature to the nearest degree while UART preserves the calibrated fractional reading. NVS stores only the 2,400-byte calibration profile; event logs are captured externally over UART when a host is attached.

## Author and citation

**Author:** Le Tri Dung, School of Electrical and Electronic Engineering, Hanoi University of Science and Technology.

Structured citation metadata is provided in [CITATION.cff](CITATION.cff).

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

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).
