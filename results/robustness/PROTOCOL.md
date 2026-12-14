# Robustness Evaluation Protocol (locked before execution)

Locked: 2026-12-08, before any multi-seed or cross-validation result was computed.

## Questions

1. How much do EWIDS-16 detection metrics vary with training randomness (DAE initialisation, masking noise, mini-batch order)?
2. How much do they vary with the choice of normal training data (which normal windows are used for fitting vs. threshold calibration)?
3. Does each time-frequency DSP feature (`rssi_dual_iir_res`, `beacon_fft_comb_ratio`, `haar_dwt_burst_ratio`, `psd_spectral_flatness`) and each feature plane make a measurable contribution, once training randomness is accounted for?
4. Do the baseline rankings from the single-seed benchmark hold across seeds?

## Data and splits

- Inputs are unchanged: `awid3_train_normal_32f.parquet`, `awid3_sandbox_dev_32f.parquet` (Dev, 1,544 windows), and the held-out test file (1,478 windows, SHA-256 verified before and after).
- Dev is the **selection set**. Test is the **confirmation set**. No decision is taken from Test alone.

### Protocol A: repeated seeds on the fixed chronological split

- Fit/Val split identical to the main benchmark (per trace: first 75% fit, 60-window purge, remainder Val_Normal).
- Seeds `0..19` (20 runs). Every seeded component (DAE, KitNET, VIME, MCM, Deep SVDD, Isolation Forest, GMM, supervised models) is re-trained from scratch per seed.
- Deterministic models (PCA, Gaussian Mahalanobis, OC-SVM, LOF, ECOD, COPOD, HBOS, kNN) are computed once and reported with zero seed variance.

### Protocol B: purged blocked 5-fold CV on normal training data x 4 seeds

- Each normal trace is cut into 5 contiguous blocks. Fold `k` uses block `k` as Val_Normal and the remaining blocks as Fit_Normal, removing 60 windows (15 s) on each side of the validation block.
- Shuffled k-fold is **not** used: adjacent 250 ms windows share FFT/DWT ring history, so random folds would leak.
- Dev and Test stay fixed (they contain the attacks; the detector never sees attack labels).
- Seeds `0..3` per fold, 20 runs total. Applied to EWIDS-16 and the DSP/plane ablation, plus four reference baselines.

## Metrics

- Primary: PR-AUC (threshold-free).
- Secondary: ROC-AUC, F1 / Recall / FPR at the deployed threshold rule `tau = q99.5 + 0.75 std` on Val_Normal, Recall@1%FPR.
- Reported as mean, standard deviation, and 95% t-interval over runs.

## Decision rules for the ablation (fixed in advance)

For each ablated configuration, compute the paired difference `delta = metric(full) - metric(ablated)` per run (same seed, same fold).

- **Contributes**: Dev mean delta PR-AUC > 0, its 95% CI excludes 0, Holm-adjusted Wilcoxon p < 0.05, and the Test mean delta has the same sign.
- **Hurts**: same criteria with delta < 0.
- **No detectable effect**: otherwise. If additionally |mean delta PR-AUC| < 0.002 on both Dev and Test, the feature is called **practically redundant** on AWID3.
- Holm correction is applied across the 8 ablated configurations within each protocol.
- Test-sampling uncertainty: a moving-block bootstrap (block = 40 windows = 10 s, 2,000 resamples) on the seed-averaged Test scores gives a CI for delta PR-AUC and delta ROC-AUC.

## Addendum 1 (locked 2026-12-08, before running, after seeing the results above)

### S. All 16 subsets of the time-frequency DSP features

- Planes 1, 2, 4 (12 features) are always kept. Every subset of `{rssi_dual_iir_res, beacon_fft_comb_ratio, haar_dwt_burst_ratio, psd_spectral_flatness}` is added (16 configurations, from 12 to 16 features). The 3-point median pre-filter is part of `rssi_dual_iir_res` and is not a separate feature.
- Same protocols as above (A: 20 seeds; B: purged 5-fold x 4 seeds), FP32 detector, deployed threshold rule.
- **Selection rule**: a subset is *non-inferior* if the paired difference `PR-AUC(subset) - PR-AUC(all four)` on Dev has a 95% CI lower bound above -0.001 in both protocols. Among non-inferior subsets, pick the cheapest one; cost order is (number of 64-point FFTs required, then number of DSP features). `beacon_fft_comb_ratio` and `psd_spectral_flatness` each require one FFT; `haar_dwt_burst_ratio` and `rssi_dual_iir_res` require none. Ties are broken by higher Dev mean PR-AUC. Test is reported as confirmation only.

### C1. Threshold estimation length (training time)

- Out-of-fold scores are built from the purged 5-fold models (each normal window scored by the model that did not train on it), seeds 0..3.
- The threshold `q99.5 + 0.75 std` is estimated from a contiguous normal segment of length L at a random position: L in {10, 30, 60, 120, 180} s from one trace, or the same total length split evenly across the 5 traces. 100 random positions per setting and seed.
- Two aggregate rules are also evaluated: median of the five per-fold thresholds, and one threshold from all pooled out-of-fold scores.
- **Selection rule**: the shortest setting whose 5th-percentile Dev F1 is within 0.01 of the pooled-threshold Dev F1 and whose median Dev FPR is at most 5%.

### C2. On-device ambient recalibration length

- Mirrors the firmware: after N clean windows (same clean-window rules and risk gate as `ewids_engine.c`, rejection after max(3, N/10) contaminated windows), the location of the 10 ambient features is reset to the local mean; protocol features and the threshold stay fixed.
- Per scenario, calibration windows are drawn from that scenario's normal trace; N in {40, 120, 240, 480} windows (10, 30, 60, 120 s), 50 random start positions, deployed-style QAT INT16 models with seeds 0..4. No recalibration is the reference.
- **Selection rule**: the shortest N whose 5th-percentile Dev F1 is within 0.01 of the no-recalibration Dev F1.

## Addendum 2 (locked 2026-12-10, before running): full benchmark with per-model thresholds

Earlier runs applied EWIDS-16's threshold rule to every baseline. That is not a fair comparison, because the rule was chosen for EWIDS-16. In this run every model calibrates its own threshold.

### Models

- Unsupervised (16): EWIDS-16 QAT INT16, plain MSE-DAE, PCA (T2 + SPE), Gaussian Mahalanobis, Isolation Forest, HBOS, LOF, One-Class SVM, ECOD, COPOD, Deep SVDD, KitNET, GMM (K = 4), kNN distance (DTE-NP), VIME, MCM.
- Supervised (6): Decision Tree, Random Forest, ExtraTrees, LightGBM, XGBoost, MLP (64-32).

### Protocols

- **A** chronological split, 20 seeds: all unsupervised models; supervised models trained on all Dev attacks (seen), on Dev without the target attack family (family LOASO), without the target scenario (single-scenario LOASO), and on early Dev attacks only (chronological supervised split from the main benchmark).
- **B** purged blocked 5-fold x 4 seeds: all unsupervised models (supervised models do not use the normal folds).
- **R** random stratified 80/20 split of the pooled windows, 20 seeds, a new split per seed: all models. 15% of the training part (with labels) is kept as a labelled selection set. This protocol leaks temporal information and is reported as a reference only.

### Threshold rules (each computed from the model's own scores)

1. `q99.5` of its validation-normal scores.
2. `q99` of its validation-normal scores.
3. `q99.9` of its validation-normal scores.
4. `q99.5 + 0.75 std` (EWIDS-16's deployed rule).
5. Native decision boundary where the library defines one (One-Class SVM, Isolation Forest, LOF).
6. **Rule selected on the labelled selection set** (Dev in A/B, the labelled 15% in R): among rules 1-5, the one with the highest selection-set F1. This is the primary fair F1 comparison.
7. Best-F1 threshold on the selection set (optimistic upper bound for every model).

Supervised models use `p >= 0.5`. Rules 6-7 are not applied to supervised LOASO, because the selection set contains the held-out family.

Threshold-free metrics (PR-AUC, ROC-AUC, Recall at 1% FPR) are reported alongside. All models in A and B get the same causal two-window post-filter as EWIDS-16; R uses raw scores because windows are shuffled. Comparisons are paired by run (same seed, same split).

## Addendum 3 (locked 2026-12-10, before running): score fusion and post-filter variants

Motivation: under Addendum 2, EWIDS-16 ranks windows better than Gaussian Mahalanobis (PR-AUC, Recall at 1% FPR) but its F1 at the selected threshold is 0.002 lower. This run tests whether a cheap change closes that gap without losing ranking quality.

### Candidates

- **EWIDS-16** (reference) and **Gaussian Mahalanobis** (reference), as in Addendum 2.
- **Fusion-mean**: each raw score is normalised on the model's own validation-normal scores, `(s - median) / (q99.5 - median)`; the fused score is the mean of the two normalised scores.
- **Fusion-max**: the maximum of the two normalised scores.
- **EWIDS-16 + median-3**: EWIDS-16 raw scores with the causal three-window median instead of the two-window spike filter.

Every candidate uses the same causal post-filter as Addendum 2 unless stated, and the seven threshold rules of Addendum 2. Rule 6 (selected on Dev) is the primary F1.

### Protocols

A (chronological, 20 seeds) and B (purged blocked 5-fold x 4 seeds). Protocol R is not run.

### Decision rule (Dev only)

A candidate is adopted only if, in both A and B, the paired difference against EWIDS-16 on Dev satisfies: F1 (rule 6) 95% CI lower bound > 0, PR-AUC 95% CI lower bound > -0.001, and Recall at 1% FPR 95% CI lower bound > -0.01. If several pass, the one with the highest Dev F1 is chosen. Test is reported as confirmation only. If no candidate passes, the deployed detector is unchanged.

### False-positive diagnosis (Dev only)

EWIDS-16 false positives on Dev at the rule-6 threshold are grouped by distance to the nearest attack window of the same trace (inside 0-4 windows after an attack, 5-40 windows after, more than 40 windows, before the first attack). This is descriptive and does not change any decision.

## What will not be done

- Features will not be added or removed based on Test numbers.
- The threshold rule, feature set, and hyperparameters are not tuned in this run.
- The deployed firmware model (seed 42) is not replaced by this experiment.

## Implementation corrections for future runs (2026-12-11)

- Supervised chronological comparisons receive the same causal filter specified in Addendum 2. For the early-attack setting, the filter starts fresh at each gap in the eligible test sequence. The original exported results retain their original score-processing path.
- Moving-block samples stay within contiguous window spans of a single scenario. Each span retains its original number of windows in a bootstrap replicate. These intervals describe the observed traces.
- The corrected runners should produce separate artifacts. The corrections were exercised with software fixtures. No new AWID3 results were produced by this implementation change.

## 2026-12-12 | Three user-specified board workloads

Does a single production image complete LIVE idle (180 s), mixed Dev and attack-only Dev (1800 s each, 7200 scheduled 250 ms inputs each) without reset, missing response, duplicate ID or timeout? Report any failure, any missed deadline, actual elapsed time, per-core load, free internal heap, temperature and measured kernel p50/p95/max. No accuracy inference from stress workloads. Same board, default OLED, no buzzer load, reset hold 480 s before each. UART/RF overhead and alert duty can differ. Keep raw outputs. Use seeded shuffled Dev blocks of 40 in mixed, all positive Dev windows in source order cyclically for stress. Labels never sent. No Test tuning. Compare separately with a chronological full Dev replay with BENCH enabled and history reset at boundaries. Check INT16 decisions against host C for each input. A single mismatch rejects parity. Reproduce historical software tables separately with locked inputs where feasible. No new independent test-set claim.

### 2026-12-12 | Frozen UART confirmation

Before board Test replay, v1.0.3, seed 42, INT16 threshold 9.6029388046 and weights are locked. Use the existing verified vault hash. One chronological replay at maximum acknowledged throughput, resetting history at scenario changes and gaps. No labels on wire. Reject parity for any missing ID, decision mismatch against host C or Python, or confusion-count discrepancy relative to the frozen report. Record mismatches without tuning. This is replication on an already evaluated set, not a new holdout.

## 2026-12-12 – paired deployment audit (locked before new execution)

Question approved by the owner. Is EWIDS-16 superior to every comparator on AP, operating F1 and inference cost? A single non-positive paired mean difference defeats the corresponding universal claim. Report separately by protocol, supervision, device and batch. AP and F1 higher is better, cost lower. Descriptive paired means only. No inference across correlated folds. A uses chronological 20 seeds 0–19. B uses five blocked folds with 15 s purge and seeds 0–3. No tuning on Test. Keep firmware threshold frozen. Separate selection using Dev from descriptive replication on previously seen data. Existing tables are retrospective and cannot be new confirmation.
For timing, use Dev only, fixed rows in original order, warm up twice and record seven repetitions, synchronize accelerators, report median per row and batch. Do not compare unlike inputs, compilation, training, simulated cycles or device transfer as equivalent. Verify output parity before any speed comparison. For load, require original single-radio MPDUs and timestamps on a common path for idle 180 s, mixed and attack 1800 s each. If unavailable, record missing and do not invent bytes or label feature replay as raw. Log unsupported variants. No eFuse changes.

## 2026-12-13 · FP32 and causal scoring, approved exploratory Dev audit

The owner approved two questions on Dev only, followed by restoring COM10. No Test access or production changes. Existing Dev results are known. No inferential claims or optional stopping.

1. Can independent row accumulators reduce FP32 latency versus both the prior 37.98 µs and a co-resident original without changing decisions? Compare original and 2/4/8-row tiles with the same per-row summation order, and INT16 PIE as context. Two warm-ups and seven measured passes of all 1,544 normalized Dev rows in chronological order, rotating kernel order. Median cycles per row / 240 at 240 MHz. Require finite scores, original FP32 agreement with Python and tiled FP32 agreement with original within 1e-5 + 1e-5 times absolute reference and no decision change using the FP32 threshold and causal filter. Report all candidates, including failures. Kernel timing excludes DSP and filtering. Record compiled code size where available.
2. Does a normal-only scoring variant beat current INT16 on mean Dev F1 with no reduction in mean AP or recall at FPR <= 1%, and no increase in mean operating FPR, in both A (seeds 0..19) and B (five purged folds, seeds 0..3)? Fit existing QAT model per run, retain current rule with re-estimated normal validation thresholds. Compare FP32 with original branch balance, energy weights 0.25/0.75, and replacing Student-t energy by log1p squared whitened distance (scale like existing branches). For each, compare original spike filter with causal history of 2, 4 or 8 scores (half current filtered score, half trailing mean including current, truncated at gaps). Also evaluate history on INT16. Hypothesis: persistence improves separation at low false alarm rates, with a risk of increased false alarms at event ends. Also evaluate robust threshold alternates for all scores: q99 + 0.75 SD and q99.5 + 0.25 SD, separately identified. Report all variants, paired win counts and descriptive results, including seed 42 separately. Choose highest worst-protocol mean F1 among qualifying candidates for subsequent research only. No supervised fit, no decision from labels at inference, no architecture selection on Test. External confirmation would require new data.

### 2026-12-13 · FP32 timing sensitivity check

The last timed pass of the first run interleaved score output between rows. That pass was slower for all five kernels. Preserve all seven original timings. Repeat once with identical kernels and pass counts, moving per-row score printing into a tenth, untimed pass. Keep both runs regardless of outcome. Apply the original timing and parity criteria to the second run. Do not average the two builds or select the faster one. No Test data.

## 2026-12-13 · Automatic normal-only calibration and capacity audit

Approved question: do wider denoisers or their ensemble improve operating F1 without reducing AP or recall at FPR <= 1% or increasing operating FPR on both Dev and Test? The owner also requested descriptive pooling after freezing. This is an exploratory comparison on previously used recordings. No independent confirmation, significance or optimality claim.

Lock stage: only Train Normal is available. Retain existing A (seeds 0–19), B (5 purged blocks × seeds 0–3), and chronological seed 42. Refit per job. Use the existing 16 normal-only methods in their original configurations. No supervised comparators or Dev-selected candidates. Retain the existing INT16 calibration rule as an additional reference per job, not a universal constant. For the other rows use the lowest representable float64 threshold with at most floor(n/100) positive calibration windows for the >= comparator. Move one float above the (floor(n/100)+1)-th largest observation to handle ties. One percent is a prespecified constraint on normal calibration only, not an estimate of attack recall or a future guarantee.

Use the existing two-branch EWIDS FP32 reference with QAT-trained denoisers of hidden widths 16, 32, 64 and bottleneck 8, seed offsets 0, 2000, 3000. Recompute reconstruction centering/scaling from fit only. The equal-weight ensemble averages all three raw scores. For original INT16 and four FP32 candidates include original causal filter and a second variant averaging the filtered point with the trailing four-point mean, resetting at gaps. Total 26 rows per job including original rule. Prediction: wider networks or the ensemble may stabilize reconstruction, while the temporal mean risks delaying transitions. No choice based on evaluation results.

Freeze code and commit all 1,066 thresholds and calibration score hashes before accessing either evaluation file. Deterministic refit must reproduce every lock. Dev and Test timelines are filtered separately. The pooled row concatenates finished scores and labels for a descriptive micro-summary only. AP means average precision. Report all methods, operating confusion counts, F1, recall, precision, FPR, ROC-AUC and recall at <=1% FPR. Score all 41 jobs once, no early stopping. Primary comparison: versus the original INT16 rule and versus INT16 at the same automatic budget separately. Each of A and B must satisfy all four directions on both Dev and Test for an overall improvement. Show seed 42 separately. No Test-based tuning, no firmware changes.

## 2026-12-13 · H32 deployment acceptance

Owner approved H32 FP32 with its own Train Normal threshold on COM10. Use the frozen H32 (seed 42, width 32, initialisation 2042, bottleneck 8, no history extension). Reproduce the calibration hash before using the scorer. Convert the 1% order-statistic rule to float32 in production, using the next float above the seventh largest filtered normal score. Check the calibration budget on the device. Refit the independent raw calibration gate with the existing q99.8 + SD rule. No Dev/Test selection. Reject if any Dev or Test window differs in decision from the frozen reference or scores exceed 0.0002 + 0.0001 times absolute reference. Check a full 75 s synthetic trace per load case (idle, mixed, stress, after 40 warm-up windows) with radio off, no resets or queue overflows and every compute time under 250 ms. Report this as short acceptance only. Require production build, replay parity and LIVE status, otherwise restore the previous image. No changes to eFuses.

## 2026-12-13 · Original-width EWIDS-16 FP32 deployment gate

The wider 16–32–8–32–16 model passed numerical parity but failed the existing
performance rule. Restore 16–16–8–16–16, seed 42, with the two-row FP32 kernel.
Use only the original Train Normal calibration rule for FP32, quantile 0.995
plus 0.75 population standard deviations on filtered scores. Use the independent
FP32 raw gate from the same fit. No 1% substitution or threshold search.
Freeze the export before replay. On each of Dev and Test require zero board
decision differences from Python, no lower F1 and no more FP than the released
QAT INT16 rule. Check calibration decisions, score tolerances, host and QEMU,
and repeat the three 75 s raw-frame checks as for the wider build.
Restore 1.0.5 if a gate fails. Use the same recordings as earlier evaluations.
These are engineering checks on known data, not a new blind performance study.

## 2026-12-14 · Thermal-equilibrium 3 x 5 min receive-path matrix (v1.0.0)

Motivation: the prior `3 x 75 s` acceptance replay ran sequentially from a cold chip with 10 s pauses (`idle` 37.1-42.1 °C, `mixed` 41.1-44.1 °C, `stress` 43.1-45.1 °C), confounding warm-up time with workload intensity even though Core 1 load differed by only 1.2 percentage points.

Protocol (locked before execution on `COM10`):
- Use the production `v1.0.0` FP32 (`16-16-8-16-16`, seed 42, `tau = 9.604947`) receive pipeline and verified 75 s synthetic PCAP fixture (`results/device/fixture.sha256`), with Wi-Fi radio RX and NVS writes disabled.
- Thermal pre-warm: run `2,880` continuous 250 ms normal-traffic windows (`12 min`, preceded by 40 warm-up windows) on Channel 6 so the ESP32-S3 die and PCB reach thermal equilibrium before measured profiles begin.
- Measured profiles: run `idle` (normal windows), `mixed` (full mixed trace), and `stress` (attack windows) for matched durations of `1,200` measured windows (`300 s` = 5 min) each (preceded by 40 warm-up windows), separated only by a `0.25 s` hardware reset pulse so the chip does not cool between profiles.
- Acceptance gates: `1,200 / 1,200` measured windows per profile (`3,600 / 3,600` total) in `LOCKED_CLEAN`, zero sequence gaps, zero SPSC drops / flood sheds / window overflows, every `win_us < 250,000 us`, constant internal free heap, and production `v1.0.0` (`LIVE`, `mode=0`) restored and verified on `COM10` immediately afterward.
- Scope: evaluates steady-state receive-path thermal, CPU, memory, and timing stability under controlled offline replay; does not alter model weights, threshold, or AWID3 accuracy claims, and does not measure active RF power draw.
