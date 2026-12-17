# EWIDS-16 Evaluation and Benchmarks

The current FP32 build uses the 16–16–8–16–16 detector, seed 42 and threshold 9.604947. The original build snapshot covers v1.0.2. The [journal build](#build-with-local-alert-history) has separate host, QEMU and size checks. The physical board recorded the UART and site calibration data on v1.0.1. No physical rerun is claimed for v1.0.3. The model comparisons, isolated kernel timings and synthetic workload matrix retain their original measurement conditions.

## 1. ESP32-S3 hardware verification

### Deterministic UART feature parity

Production firmware `v1.0.1` was flashed onto an ESP32-S3-DevKitC-1U and exercised across all 3,720 AWID3 feature vectors (698 Train Normal calibration windows, 1,544 Dev windows, and 1,478 Test windows) without sending labels over UART. Every window decision matched the Python FP32 reference (`0` mismatches; max absolute score deviation `3.76e-6`). Sources: [results/fp32/parity.json](../results/fp32/parity.json) and [results/fp32/calibration.json](../results/fp32/calibration.json).

| Split | Windows | TP | TN | FP | FN | F1 | Max abs score err | Mismatches |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibration | 698 | 0 | 697 | 1 | 0 | - | 2.09e-6 | 0 |
| Dev | 1,544 | 629 | 894 | 16 | 5 | 0.9836 | 3.59e-6 | 0 |
| Test | 1,478 | 614 | 833 | 28 | 3 | 0.9754 | 3.76e-6 | 0 |

On Test, recall is 99.51% (614/617), precision is 95.64% (614/642), specificity is 96.75% (833/861, FPR 3.25%), Python average precision (AP) is 0.9884 (`0.988374`), and ROC-AUC is 0.9931 (`0.993073`). These counts measure single-window decisions on previously studied AWID3 recordings; live operation adds two-window consecutive debounce and frame-validity gates, and feature replay does not test RF capture.

### Site calibration and rollback

The ESP32-S3 initially rejected three requests with four shared-SSID flags each on channel 6. With bounded deferral enabled, three consecutive `CAL:40` requests each accepted 40 windows and counted zero contaminated windows. They excluded 20 / 20 / 12 shared-SSID windows and 16 / 11 / 11 settling windows. A reboot restored 12 AP references and the last rejection diagnostic. These are sequential observations at one site with varying radio traffic. They do not identify the cause of any earlier unlogged event. The UART test does not exercise the physical button.

A separate `RCAL:24` Dev replay sent 16 normal windows followed by 36 abnormal windows. Calibration stopped on the third contaminated window. Alert counts were TP 34, TN 16, FP 0, FN 2. That rejection limit differs from the four used by a manual 40-window request. [Sanitized run records](../results/fp32/site_calibration.json)

### Earlier lab run with three five-minute synthetic workloads

To measure the full Core 0 parser, SPSC ring buffer, 250 ms window collector, DSP front end, two-row FP32 scorer, OLED task, and UART output at thermal equilibrium without radio variance, the board ran a 12-minute continuous pre-warm (`2,880` normal windows, `42.1 -> 47.1 °C`, radio off) followed immediately by three matched 5-minute profiles (`1,200` measured windows after 40 warm-up windows each, `0.25 s` reset pulse between cases). Source: [results/fp32/raw_matrix.csv](../results/fp32/raw_matrix.csv).

| Profile | Windows | Valid frames | CPU0 med | CPU1 med | Die temp med (range) | Min free heap | `win_us` p95 | `win_us` max | `infer_us` med | RX discards |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| Idle | 1,200 | 22,848 | 1.1% | 24.1% | 47.1 °C (47.1-47.1) | 130.4 KiB | 1.828 ms | 1.933 ms | 30.09 µs | 0 |
| Mixed | 1,200 | 47,796 | 1.2% | 24.8% | 47.1 °C (47.1-47.1) | 130.4 KiB | 1.315 ms | 2.345 ms | 30.02 µs | 0 |
| Stress | 1,200 | 67,044 | 1.4% | 25.2% | 47.1 °C (47.1-48.1) | 130.4 KiB | 1.328 ms | 2.289 ms | 0.00 µs* | 2 |

*\*In stress, the calibration-gate kernel (`29.49 µs` median) already uses the active normalization and its score is reused directly, so the separate `infer_us` stage is skipped (`0.00 µs` median).*

![Pre-warmed 3 x 5 min synthetic frame replay matrix](../results/fp32/fig11_raw_matrix.png)

Across all 3,600 measured windows (`15 min`), firmware stayed `LOCKED_CLEAN` with zero SPSC ring drops, zero token-bucket sheds, zero window overflows, constant `130.4 KiB` minimum free internal heap (`39.6%` RAM utilization), flat `47.1 °C` median die temperature across all three workloads (`47.1 °C` constant during Idle and Mixed; `47.1-48.1 °C` with `p95 = 47.1 °C` during Stress), and maximum total compute time `2.345 ms` (`0.94%` of the 250 ms window deadline). With Core 1 load rising by only `1.1` percentage points from Idle (`24.1%`) to Stress (`25.2%`), attack traffic does not heat the chip once cold-start warm-up is removed. Because Wi-Fi RF reception is disabled and CPU load includes the synthetic feeder and UART logging, this test verifies receive-path thermal and memory stability rather than active RF power draw.

### Timing regimes and binary footprint

Compare measurements within each regime. The per-vector UART test includes different work between calls than the synthetic pipeline. Cache misses were not measured.

- **Isolated kernel loop (UART silent, 1,544 Dev vectors, 240 MHz):** **29.81 µs/window** (`tiles.csv`).
- **Earlier 250 ms synthetic receive pipeline** — 30.09 µs (idle), 30.02 µs (mixed), 29.49 µs for the gate pass (`raw_matrix.csv`).
- **Per-vector UART replay** — 70.43 µs median and 70.50 µs p95 on all three splits, measured around the on-board scoring routine. The previous median was 67.83 µs (+3.84% in this run). No decision changed.

The original benchmark build occupies 809,056 B (790.09 KiB, 41.15% of the factory slot). The build reports 577,616 B Flash code, 113,264 B Flash read-only data and 243,383 / 341,760 B (71.21%) static DIRAM. Strict C17 tests passed all 9 arithmetic checks (max FP32 error 1.907e-6) and 23 edge cases. QEMU verified INT16/INT8 parity, test vectors, SSID tracking and NVS profile and rejection-record isolation. Only board timings are used above. [Verification](../results/fp32/verification.json)

![ESP32-S3 measured kernel latency and memory headroom](../figures/fig06_esp32s3_cycles_simd_and_memory.png)

## 2. Dataset, splits, and evaluation protocols

All offline benchmarks use the five AWID3 802.11 attack recordings (`Deauth`, `Disas`, `(Re)Assoc`, `Rogue_AP`, `Evil_Twin`) segmented into 250 ms windows:

- **Train Normal (3,983 windows):** per trace, the first 75% (`2,985` windows) fit the scaler and detector weights, 60 windows (`15.0 s`, `300` total) are purged to break FFT/DWT/IIR memory, and the final `698` normal windows calibrate the threshold.
- **Dev (1,544 mixed windows):** used for development diagnostics, threshold-rule selection in multi-baseline comparisons, and hardware kernel timing.
- **Test (1,478 mixed windows, 617 attack / 861 normal, SHA-256 locked):** held-out evaluation split.

Multi-run comparisons use two leakage-controlled protocols on the same Test windows: **Protocol A** repeats the chronological Train Normal split across seeds `0-19` (20 runs), and **Protocol B** rotates a purged contiguous validation block across 5 folds x 4 seeds (20 runs, removing 60 windows on each side of the validation block). A third **Protocol R** (random 80/20 split, [random_leakage_reference.csv](../results/robustness/random_leakage_reference.csv)) is kept only as a leakage diagnostic because adjacent 250 ms windows share filter state; it is excluded from model rankings. Deterministic Train-Normal-only rebuild checks are recorded in [train_only.json](../results/robustness/dev_only/train_only.json) and enforced by `tools/export_fp32.py --check`.

## 3. Baseline comparisons

### Zero-day attack transfer (LOASO) versus leaky random splits

Supervised classifiers reach F1 `0.996` under leaky random 80/20 splits where neighboring windows leak across Train and Test, but collapse when an entire attack family is held out in Leave-Attack-Family-Out (LOASO). Because EWIDS-16 trains on normal traffic only, its zero-day Test performance stays unchanged at **F1 = 0.9754**, **PR-AUC = 0.9884**, **ROC-AUC = 0.9931**, and **Recall@1%FPR = 71.3%**, achieving 100% recall on four of five attack scenarios (`Deauth`, `Disas`, `Rogue_AP`, `Evil_Twin`) and 96.9% on `(Re)Assoc` (3 onset FN). Source: [ewids_protocol_comparison_5baselines.csv](../results/ewids_protocol_comparison_5baselines.csv) and [ewids_master_leaderboard.csv](../results/ewids_master_leaderboard.csv).

![Seen-attack vs zero-day LOASO model leaderboard](../figures/fig02_paradigm_leaderboard_seen_vs_zeroday.png)

| Model | Family | Model size (KiB) | Random 80/20 F1 (leaky) | Chrono + 15s F1 | Zero-Day LOASO F1 | LOASO PR-AUC | Recall@1%FPR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EWIDS-16 FP32** | Normal-only AD | 4.44 | 0.9618* | **0.9754** | **0.9754** | **0.9884** | **71.3%** |
| KitNET | Normal-only AE | 6.40 | 0.7282 | 0.9715 | 0.9715 | 0.9832 | 62.7% |
| One-Class SVM (RBF) | Normal-only Kernel | 34.00 | 0.9609 | 0.9714 | 0.9714 | 0.9792 | 50.9% |
| ECOD | Normal-only Tail | 48.00 | 0.7222 | 0.5571 | 0.5571 | 0.9374 | 48.5% |
| Isolation Forest (200) | Normal-only Tree | 68.00 | 0.5348 | 0.5126 | 0.5126 | 0.9444 | 53.8% |
| LightGBM (200 trees) | Supervised | 78.00 | 0.9960 | 0.9346 | 0.5206 | 0.8088 | 13.9% |
| XGBoost (200 trees) | Supervised | 84.00 | 0.9961 | 0.9371 | 0.5746 | 0.8641 | 12.0% |

*\*Random 80/20 diagnostic column comes from the QAT reference run (`ewids_protocol_comparison_5baselines.csv`); Chrono and LOASO Test scores are identical for FP32 (`F1 0.9754`, `PR-AUC 0.9884`, `ROC-AUC 0.9931`, `614 TP / 833 TN / 28 FP / 3 FN`).*

![ROC and Precision-Recall curves on Held-out Test](../figures/fig04a_roc_and_pr_curves.png)

![Per-attack recall across the five AWID3 scenarios](../figures/fig04b_per_attack_recall.png)

### Fixed-configuration 22-model comparison (Protocols A and B)

In the fair multi-seed benchmark ([fullbench_runs_long.csv](../results/robustness/fullbench_runs_long.csv), [fullbench_summary.csv](../results/robustness/fullbench_summary.csv), [fullbench_paired_vs_ewids.csv](../results/robustness/fullbench_paired_vs_ewids.csv)), every normal-only detector picks its own threshold rule across five candidates using Dev F1, and all models in Protocols A and B receive the same causal spike filter. `fullbench_runs_long.csv` logs the QAT-trained `EWIDS-16 QAT INT16` reference; cross-checking [normal_only/summary.csv](../results/robustness/normal_only/summary.csv) confirms that `EWIDS FP32` matches it to `< 0.0001` on PR-AUC and ROC-AUC, `< 0.04 pp` on Recall at 1% FPR, and `0.0000` on F1.

The four standalone plots below separate each evaluation metric across top normal-only models and supervised context baselines so no strong competitor is hidden in aggregate tables:

- **PR-AUC and ROC-AUC:** EWIDS-16 ranks first in both protocols (`PR-AUC 0.9900` A / `0.9885` B; `ROC-AUC 0.9938` A / `0.9931` B), with non-overlapping 95% t-intervals above MCM (`0.9853 / 0.9855` PR-AUC; `0.9908 / 0.9913` ROC-AUC), MSE-DAE, One-Class SVM, Gaussian Mahalanobis, and PCA.
- **Recall at FPR <= 1%:** Under strict low-false-alarm limits, EWIDS-16 reaches `74.2%` (A) and `71.9%` (B), ahead of MCM (`67.8% / 65.9%`, `+6.4 pp` in A), MSE-DAE (`59.2% / 47.6%`, `+14.9 pp` in A), and Gaussian Mahalanobis (`43.3% / 54.4%`, `+30.9 pp` in A and `+17.6 pp` in B).
- **Operating F1 (`rule=selected`):** At a single Dev-chosen threshold, Gaussian Mahalanobis (`0.9778` A / `0.9755` B) and PCA (`0.9762` A / `0.9682` B) sit `0.0018` and `0.0002` above EWIDS-16 (`0.9760` A / `0.9742` B) in Protocol A, while Protocol B 95% CIs overlap (`[0.9711, 0.9772]` for EWIDS-16 vs `[0.9735, 0.9775]` for Mahalanobis). Because Mahalanobis uses a single Gaussian quadratic form, its normal score tail is heavy enough to push Recall at 1% FPR down to `43.3%`, even though a wider operating cutoff near 3.3-3.6% FPR recovers slightly higher F1 on these five recordings. Supervised classifiers drop to `0.9378` F1 (`MLP 64-32`) in chronological early-attack transfer and `0.5528` F1 (`XGBoost`) under zero-day family LOASO.

![Held-Out Test PR-AUC across top 10 normal-only models and best Zero-Day LOASO supervised model](../figures/fig02a_metric_pr_auc.png)

![Held-Out Test ROC-AUC across top 10 normal-only models](../figures/fig02b_metric_roc_auc.png)

![Held-Out Test Recall at 1% FPR across top 10 normal-only models and Gaussian Mahalanobis](../figures/fig02c_metric_recall_at_1pct_fpr.png)

![Held-Out Test Operating F1 across top 10 normal-only models and supervised context](../figures/fig02d_metric_f1_operating.png)

| Normal-only model | PR-AUC A | PR-AUC B | ROC-AUC A | ROC-AUC B | Rec@1% A | Rec@1% B | F1 A | F1 B |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EWIDS-16*** | **0.9900** | **0.9885** | **0.9938** | **0.9931** | **74.2%** | **71.9%** | 0.9760 | 0.9742 |
| MCM | 0.9853 | 0.9855 | 0.9908 | 0.9913 | 67.8% | 65.9% | 0.8908 | 0.9389 |
| MSE-DAE | 0.9812 | 0.9749 | 0.9889 | 0.9868 | 59.2% | 47.6% | 0.9742 | 0.9754 |
| One-Class SVM | 0.9792 | 0.9772 | 0.9880 | 0.9881 | 50.9% | 46.2% | 0.9737 | 0.9757 |
| VIME | 0.9762 | 0.9776 | 0.9873 | 0.9883 | 47.3% | 47.2% | 0.9753 | 0.9683 |
| Gaussian Mahalanobis | 0.9752 | 0.9812 | 0.9878 | 0.9896 | 43.3% | 54.4% | **0.9778** | 0.9755 |
| GMM (K=4) | 0.9739 | 0.9830 | 0.9861 | 0.9905 | 46.2% | 57.4% | 0.9143 | 0.9433 |
| kNN (DTE-NP) | 0.9737 | 0.9754 | 0.9866 | 0.9872 | 42.3% | 45.1% | 0.9754 | 0.9700 |
| PCA (T2+SPE) | 0.9732 | 0.9783 | 0.9863 | 0.9883 | 41.7% | 47.7% | 0.9762 | 0.9682 |
| Isolation Forest | 0.9509 | 0.9483 | 0.9662 | 0.9667 | 53.8% | 49.2% | 0.7239 | 0.8154 |
| KitNET | 0.9452 | 0.9663 | 0.9692 | 0.9822 | 37.8% | 44.7% | 0.7130 | 0.8294 |
| HBOS | 0.9419 | 0.9591 | 0.9597 | 0.9743 | 45.1% | 44.9% | 0.7160 | 0.8008 |
| ECOD | 0.9374 | 0.9571 | 0.9580 | 0.9716 | 48.5% | 53.7% | 0.5957 | 0.8333 |
| LOF | 0.9337 | 0.9375 | 0.9766 | 0.9785 | 12.6% | 18.3% | 0.9738 | 0.9706 |
| COPOD | 0.9306 | 0.9522 | 0.9516 | 0.9681 | 52.0% | 51.4% | 0.6772 | 0.8265 |
| Deep SVDD | 0.8898 | 0.8570 | 0.9108 | 0.8803 | 35.8% | 32.2% | 0.6059 | 0.6010 |

*\*EWIDS-16 row from `fullbench_runs_long.csv` (`EWIDS-16 QAT INT16`); `EWIDS FP32` matches to `< 0.0001` on PR-AUC and ROC-AUC, `< 0.04 pp` on Rec@1%, and `0.0000` on F1 in [normal_only/summary.csv](../results/robustness/normal_only/summary.csv).*

Supervised models trained on labeled Dev attacks (seen-attack setting, probability threshold `0.5`) provide an upper reference when all attack families are known in advance:

| Supervised model (seen attacks) | AP A | AP B | F1 A | F1 B |
| :--- | ---: | ---: | ---: | ---: |
| MLP (64-32) | 0.9907 | 0.9905 | 0.9799 | 0.9801 |
| ExtraTrees | 0.9826 | 0.9825 | 0.9801 | 0.9800 |
| Random Forest | 0.9809 | 0.9819 | 0.9757 | 0.9759 |
| LightGBM | 0.9759 | 0.9776 | 0.9739 | 0.9736 |
| XGBoost | 0.9679 | 0.9648 | 0.9740 | 0.9711 |
| Decision Tree | 0.9352 | 0.9314 | 0.9552 | 0.9514 |

### Equal-budget hyperparameter selection

An exploratory equal-budget sweep evaluated three candidate configurations per model across all 40 run specifications (880 selected results, choosing by selection AP then selection F1 on Dev; [TUNING.md](../results/robustness/TUNING.md), [tuned_runs.csv](../results/robustness/tuned_runs.csv)). EWIDS-16 again ranked first on AP in both protocols (`0.9903` in A, `0.9890` in B) with mean F1 `0.9760` (A) and `0.9772` (B).

| Normal-only model (3-candidate grid) | AP A | AP B | F1 A | F1 B |
| :--- | ---: | ---: | ---: | ---: |
| **EWIDS-16** | **0.9903** | **0.9890** | 0.9760 | 0.9772 |
| MCM | 0.9867 | 0.9865 | 0.9681 | 0.9713 |
| kNN (DTE-NP) | 0.9839 | 0.9762 | 0.9746 | 0.9767 |
| MSE-DAE | 0.9816 | 0.9762 | 0.9752 | 0.9767 |
| PCA (T2+SPE) | 0.9788 | 0.9796 | 0.9778 | 0.9775 |
| VIME | 0.9774 | 0.9773 | 0.9759 | 0.9773 |
| GMM (K=4) | 0.9773 | 0.9819 | 0.9647 | 0.9741 |
| Gaussian Mahalanobis | 0.9751 | 0.9815 | 0.9778 | 0.9778 |
| One-Class SVM | 0.9747 | 0.9771 | 0.9762 | 0.9765 |
| KitNET | 0.9590 | 0.9716 | 0.9504 | 0.9634 |
| Isolation Forest | 0.9530 | 0.9510 | 0.8796 | 0.8907 |
| Deep SVDD | 0.9489 | 0.9399 | 0.9129 | 0.8902 |
| HBOS | 0.9451 | 0.9655 | 0.8889 | 0.9253 |
| ECOD | 0.9378 | 0.9598 | 0.8817 | 0.9001 |
| LOF | 0.9364 | 0.9448 | 0.9746 | 0.9755 |
| COPOD | 0.9299 | 0.9551 | 0.8696 | 0.8890 |

## 4. Threshold sensitivity and calibration resilience

Under the fixed Train Normal calibration rule `q99.5 + 0.75 std`, mean Test F1 is `0.9757` across Protocol A seeds and `0.9212` across Protocol B folds. Fold 1 drives the Protocol B drop because a transient tail spike in that normal block raises the mean threshold to `15.6469`, lowering recall even though AP stays at `0.9875`. Threshold stability therefore depends on the clean reference segment, which AP alone does not show ([threshold_rules.csv](../results/robustness/threshold_rules.csv), [recalibration_length_summary.csv](../results/robustness/recalibration_length_summary.csv)).

| Protocol B Fold | Mean threshold | AP | F1 | FPR |
| :---: | ---: | ---: | ---: | ---: |
| 1 | 15.6469 | 0.9875 | 0.7155 | 0.0061 |
| 2 | 4.0903 | 0.9882 | 0.9774 | 0.0331 |
| 3 | 2.6307 | 0.9903 | 0.9743 | 0.0377 |
| 4 | 3.3910 | 0.9876 | 0.9619 | 0.0569 |
| 5 | 9.5450 | 0.9890 | 0.9770 | 0.0314 |

On-device risk-gated calibration rejects contaminated baselines (`72.5%` attack contamination) where naive ungated calibration collapses, and cleanly separates all five attack types from a 12-AP normal baseline.

![Calibration resilience and per-scenario anomaly scores](../figures/fig05_calibration_resilience.png)

![All 16 DSP feature subsets and threshold rule stability](../figures/fig09_robustness.png)

## 5. Precision, component, and feature ablations

All five precision variants, seven detector stages, and nine feature/plane ablations were refitted from scratch across Protocols A and B under the shared `q99.5 + 0.75 std` rule ([runs_long.csv](../results/robustness/runs_long.csv), [dsp_subsets_summary.csv](../results/robustness/dsp_subsets_summary.csv), [dsp_ablation_block_bootstrap.csv](../results/robustness/dsp_ablation_block_bootstrap.csv)).

### Precision ablation

| Numeric format | AP A | AP B | F1 A | F1 B |
| :--- | ---: | ---: | ---: | ---: |
| **EWIDS-16 FP32 (deployed)** | **0.9900** | **0.9885** | **0.9757** | **0.9212** |
| EWIDS-16 QAT INT16 | 0.9900 | 0.9885 | 0.9757 | 0.9212 |
| EWIDS-16 PTQ INT16 | 0.9899 | 0.9886 | 0.9757 | 0.9218 |
| EWIDS-16 INT8 per-tensor | 0.9903 | 0.9885 | 0.9757 | 0.9202 |
| EWIDS-16 INT8 per-channel | 0.9898 | 0.9884 | 0.9754 | 0.9206 |

### Detector component ablation

![Component ablation and feature dimension sweep](../figures/fig03_ablation_and_dimension_sweep.png)

| Component configuration | AP A | AP B | F1 A | F1 B |
| :--- | ---: | ---: | ---: | ---: |
| 1. Plain MSE-DAE | 0.9824 | 0.9763 | 0.9330 | 0.8393 |
| 2. Heavy-tailed DAE only | 0.9885 | 0.9865 | 0.9750 | 0.8843 |
| 3. Gaussian Mahalanobis | 0.9763 | 0.9822 | 0.9754 | 0.8299 |
| 4. Student-t energy only | 0.9843 | 0.9873 | 0.6128 | 0.7947 |
| 5. Dual-view, no temporal filter | 0.9901 | 0.9887 | 0.9701 | 0.8836 |
| 6a. Dual-view + median-3 | 0.9843 | 0.9834 | 0.9730 | 0.9593 |
| **6b. Full EWIDS-16 (asymmetric filter)** | **0.9900** | **0.9885** | **0.9757** | **0.9212** |

### Feature and plane ablation

![Feature and protocol-plane ablation heatmap](../figures/fig08_dsp_feature_ablation.png)

| Feature configuration | AP A | AP B | F1 A | F1 B |
| :--- | ---: | ---: | ---: | ---: |
| **Full EWIDS-16 (16 features)** | **0.9899** | **0.9886** | **0.9757** | **0.9221** |
| w/o Hann-FFT 64 | 0.9900 | 0.9865 | 0.9744 | 0.9088 |
| w/o Haar DWT L2 | 0.9889 | 0.9869 | 0.9752 | 0.9011 |
| w/o Dual-IIR RSSI | 0.9879 | 0.9871 | 0.9648 | 0.9074 |
| w/o Wiener SFM | 0.9878 | 0.9864 | 0.9756 | 0.9180 |
| w/o Plane 3 (All 4 DSP features) | 0.9835 | 0.9836 | 0.9754 | 0.9087 |
| w/o Plane 4 (PHY / NAV / EAPOL) | 0.9761 | 0.9772 | 0.9166 | 0.9288 |
| w/o Plane 1 (Management) | 0.9466 | 0.9531 | 0.8061 | 0.8490 |
| w/o Plane 2 (BSSID / RSN / TSF) | 0.8970 | 0.9044 | 0.7499 | 0.7348 |

Removing Plane 1 collapses `Deauth` and `Disas` recall (`0.0%` and `6.2%`), removing Plane 2 collapses `Evil Twin` recall (`2.5%`), and removing Plane 4 drops `(Re)Assoc` recall to `30.9%`. Removing any single DSP feature causes a small shift because the four time-frequency channels overlap, while removing all four DSP features reduces PR-AUC across both Dev and Test (`-0.0064` AP in A, `-0.0050` AP in B).

## 6. Cross-platform inference cost (CPU, GPU, and ESP32-S3)

### ESP32-S3 standalone kernel timing (240 MHz, 1,544 Dev vectors)

Each kernel processes the same 1,544 normalized Dev vectors across seven timed passes after two warm-ups, rotating kernel order in each pass (excluding DSP extraction and UART printing). Two-row tiled FP32 is the fastest EWIDS kernel on ESP32-S3 (`29.81 µs`), beating single-row FP32 (`38.03 µs`), QAT INT16 PIE (`44.06 µs`), and INT8 PIE (`48.20 µs`). Sources: [tiles.csv](../results/robustness/dev_only/tiles.csv) and [board-scores105.csv](../results/device/board-scores105.csv).

| Standalone ESP32-S3 kernel | µs/window | Dev AP | Source |
| :--- | ---: | ---: | :--- |
| Gaussian Mahalanobis | 12.814 | 0.9847 | `board-scores105.csv` |
| FP energy branch only | 13.720 | 0.9798 | `board-scores105.csv` |
| PCA (T2+SPE) | 16.426 | 0.9863 | `board-scores105.csv` |
| FP reconstruction branch only | 24.076 | 0.9850 | `board-scores105.csv` |
| **EWIDS-16 FP32 (2-row tiled, deployed)** | **29.811** | **0.9866** | `tiles.csv` |
| EWIDS-16 FP32 (8-row tiled) | 31.633 | 0.9866 | `tiles.csv` |
| EWIDS-16 FP32 (4-row tiled) | 35.611 | 0.9866 | `tiles.csv` |
| EWIDS-16 FP32 (1-row scalar FPU) | 37.980 / 38.029 | 0.9866 | `board-scores105.csv` / `tiles.csv` |
| EWIDS-16 QAT INT16 PIE SIMD | 44.064 / 44.138 | 0.9866 | `tiles.csv` / `board-scores105.csv` |
| EWIDS-16 INT8 PIE SIMD | 48.198 | 0.9865 | `board-scores105.csv` |
| EWIDS-16 INT8 scalar | 74.533 | 0.9865 | `board-scores105.csv` |
| EWIDS-16 QAT INT16 scalar | 77.295 | 0.9866 | `board-scores105.csv` |

A separate generic runtime-indexed FP32 benchmark ([ablation.csv](../results/device/ablation.csv)) times feature-subset models on ESP32-S3 (`240.72 µs` for the full 16-feature generic loop; compare subset removals only against that generic full-feature row, not against the fixed-size `29.81 µs` production kernel).

### Host CPU and GPU portability check

All 40 fixed variants agreed on every one of the 1,478 Test decisions across CPU (NumPy) and GPU (CuPy) backends using identical fitted parameters and float32 inputs ([cpu_gpu_test.csv](../results/device/cpu_gpu_test.csv), [cpu_gpu.csv](../results/device/cpu_gpu.csv), [tuned_costs.csv](../results/device/tuned_costs.csv)). Timings below report median µs/window for single-window calls (`1`) and the full 1,544-window Dev batch (`1544`):

| Kernel (NumPy CPU / CuPy GPU reference) | CPU 1 (µs) | GPU 1 (µs) | CPU 1544 (µs/win) | GPU 1544 (µs/win) |
| :--- | ---: | ---: | ---: | ---: |
| **EWIDS-16 FP32** | **61.70** | **1,734.60** | **0.796** | **1.030** |
| EWIDS-16 QAT INT16 | 153.00 | 3,223.10 | 1.671 | 2.176 |
| EWIDS-16 INT8 per-tensor | 165.40 | 6,386.80 | 1.545 | 3.046 |
| Gaussian Mahalanobis | 12.50 | 327.80 | 0.111 | 0.196 |
| Deep SVDD | 16.20 | 441.10 | 0.123 | 0.496 |
| PCA (T2+SPE) | 32.90 | 736.10 | 0.217 | 0.457 |
| MSE-DAE | 42.30 | 1,167.10 | 0.295 | 1.009 |
| VIME | 53.30 | 1,699.60 | 0.647 | 1.175 |
| KitNET | 224.40 | 5,198.30 | 0.708 | 4.334 |
| MLP (64-32) | 225.20 | 724.10 | 0.916 | 0.789 |
| MCM | 229.00 | 6,450.80 | 3.007 | 5.359 |
| One-Class SVM | 254.80 | 675.70 | 7.667 | 0.803 |
| XGBoost | 462.10 | 364.00 | 4.764 | 1.067 |
| LightGBM | 596.30 | 365.20 | 16.836 | 1.011 |
| kNN (DTE-NP) | 583.50 | 2,055.40 | 24.570 | 7.389 |
| LOF | 741.80 | 2,256.80 | 41.654 | 6.608 |
| Random Forest | 21,849.90 | 254.80 | 22.835 | 0.652 |
| Isolation Forest | 22,588.80 | 301.20 | 17.434 | 0.445 |


### Build with local alert history

The [separate verification run](../results/fp32/alert_log_verification.json) reports a binary of 812,864 B and static DIRAM usage of 243,495 / 341,760 B. The linked image grew by 3,808 B and static DIRAM grew by 112 B. These differences exclude the runtime queue, task stack and other dynamic allocations. The storage task requests a 4,096 B stack.

The host test exercised a continuous 7,200-window episode, a second burst after a 9.75 s gap, the 10 s boundary, partial writes and rollover on an emulated two-sector NOR device. QEMU checked append, reopening the partition and recovery of an interrupted record. No physical power-cut, erase-latency or RF-load result is claimed for this build.
