# Architecture and Firmware Design

![System architecture](../figures/fig00_system_architecture.png)

## 1. Execution model

EWIDS-16 v1.0.2 runs across both Xtensa LX7 cores of the ESP32-S3 under FreeRTOS SMP so frame capture stays decoupled from signal processing, scoring, and user I/O.

**Core 0 (PRO_CPU): passive Wi-Fi capture**

The Wi-Fi radio runs in `WIFI_MODE_NULL` with promiscuous receive enabled across 2.4 GHz channels 1 to 13. The scanner dwells for 1 s (4 windows) per channel during idle monitoring and holds the current channel for 20 windows after a suspicious or alert window. Management frames are captured up to 512 bytes so the parser can inspect RSN element Tag 48 behind vendor and Wi-Fi 6 HE elements. Control and data frames are truncated at 64 bytes (MAC header, LLC/SNAP, and EAPOL header), and application payload is never parsed.

Frames with `rx_state != 0` (FCS or PHY errors) increment `fcs_fail_pct` and skip parsing. A token bucket caps each 250 ms window at 1,024 frames, and compact `ewids_pkt_event_t` summaries cross to Core 1 through a 512-slot lock-free SPSC ring buffer (`memory_order_release` / `memory_order_acquire`).

**Core 1 (APP_CPU): DSP, inference, and local I/O**

The processing task `ewids_core1` (priority 5, 8 KiB stack) groups packet events into half-open 250 ms intervals by capture timestamp and driver-reported channel. A channel switch or return from UART replay opens a fresh interval, while events arriving late or from a prior channel increment `rx_discarded`. At the end of each interval, Core 1 updates per-BSSID state, computes the 16 features, scores the window with the two-row FP32 kernel, updates alert state, and writes optional UART telemetry. A separate task `ewids_ux` (priority 6, 4 KiB stack, 20 ms period) polls the `BOOT` button, drives the buzzer and RGB LED, and refreshes the OLED panel.

## 2. Features

Each 250 ms window produces 16 features organized into four protocol and signal planes.

| Plane | # | Feature | Definition |
| :--- | :---: | :--- | :--- |
| Management | 0 | `deauth_disas_rate` | Deauthentication and disassociation frames per second |
| | 1 | `mgmt_subtype_entropy` | Normalized Shannon entropy over the 16 management subtypes |
| | 2 | `subtype_js_divergence` | Jensen-Shannon divergence of the 48-bin (type, subtype) histogram from the calibration baseline |
| | 3 | `unprot_bcast_score` | Unprotected non-EAPOL data ratio plus broadcast deauth/disassoc ratio |
| BSSID integrity | 4 | `seq_gap_ratio` | Out-of-order 12-bit sequence numbers per transmitter (probe requests excluded) |
| | 5 | `ie_rsn_mismatch` | Beacon IE length deviation from the AP reference plus loss of 802.11w (MFPC) capability |
| | 6 | `tsf_clock_skew` | Log-scaled backward TSF jump or TSF/arrival-time skew per BSSID |
| | 7 | `mac_ssid_cardinality` | $\ln(1 + N_{\text{TA}}) + 0.5\ln(1 + N_{\text{BSSID}} + N_{\text{SSID}})$ |
| Time-frequency DSP | 8 | `rssi_dual_iir_res` | Largest per-BSSID residual of a 3-point median followed by a gated dual IIR ($\alpha_f = 0.20$, $\alpha_s = 0.02$, 8 dB gate) |
| | 9 | `beacon_fft_comb_ratio` | Energy at beacon-interval harmonics in a 64-point Hann FFT of beacon arrivals (10 ms bins) |
| | 10 | `haar_dwt_burst_ratio` | Level-2 Haar DWT detail energy ratio of packet arrivals (64 x 10 ms bins) |
| | 11 | `psd_spectral_flatness` | Geometric over arithmetic mean of the packet-arrival power spectrum (same 64-point Hann FFT on the packet ring) |
| Airtime and handshake | 12 | `nav_airtime_ratio` | Sum of NAV durations divided by 250 ms |
| | 13 | `rf_airtime_util` | Estimated physical transmission time divided by 250 ms |
| | 14 | `retry_pwrmgt_score` | Retry ratio plus per-transmitter power-management bit flips |
| | 15 | `eapol_handshake_asym` | (AssocReq + ReAssocReq + EAPOL M1) / (EAPOL M2 + 1) |

The DSP plane uses three reusable C blocks: the median and dual-IIR filter for feature 8, one 64-point Hann FFT routine applied to both the beacon ring (feature 9) and the packet ring (feature 11), and the level-2 Haar DWT for feature 10.

### Per-AP state

A 32-entry table (64 bytes per entry, with LRU replacement of untrusted entries) tracks RSSI filter state, TSF clock, beacon interval, IE length, and PMF capability for each BSSID. The parser resolves the BSSID from the `ToDS` and `FromDS` bits so neighboring networks do not share state. Beacon IE length is compared only against prior beacons because probe responses omit the TIM element and can carry different vendor tags.

When an AP RSSI jumps by more than 8 dB, the slow IIR freezes so an interleaved evil twin cannot pull the baseline. If 12 consecutive clean beacons then arrive with a 3-point spread of at most 4 dB and no TSF, RSN, or deauthentication anomaly (matching benign physical movement), the slow IIR follows using a clipped Huber step ($\alpha = 0.05$, clip 2 dB). After a channel switch, the 64-bin FFT and DWT rings are pre-filled with the first window mean instead of zeros to avoid an artificial spectral step.

## 3. Detector

Raw features $x \in \mathbb{R}^{16}$ are compressed with $\tilde{x}_i = \operatorname{sign}(x_i)\ln(1 + |x_i|)$ and standardized to $z_i = \operatorname{clip}((\tilde{x}_i - m_i)/s_i, -32, 32)$. Two unsupervised branches are fitted on normal traffic only:

1. **Whitened Student-t subspace energy.** With whitening matrix $P = \Sigma_{\text{LW}}^{-1/2}$ from the Ledoit-Wolf shrinkage covariance (eigenvalue floor 0.02):
   $$y = P(z - \mu_z), \qquad E(z) = \sum_{j=1}^{16} \ln\!\left(1 + \frac{y_j^2}{\nu}\right), \quad \nu = 3$$
2. **Heavy-tailed denoising autoencoder (16-16-8-16-16).** ReLU activations, training loss $2\ln(1 + r^2/4)$ per residual, 10% input masking, Gaussian noise $\sigma = 0.12$, and fake quantization in the second half of training:
   $$R(z) = \sum_{j=1}^{16} \ln\!\left(1 + \frac{(z_j - \hat{z}_j)^2}{\nu}\right)$$

The two branch scores are standardized using their training medians and scales, then averaged with equal weight:

$$a[t] = 0.5\,\frac{E(z[t]) - m_E}{s_E} + 0.5\,\frac{R(z[t]) - m_R}{s_R}$$

A causal spike filter suppresses single-window transients without delaying an attack rising edge:

$$s[t] = 0.75\,a[t] + 0.25\,\min(a[t], a[t-1])$$

### Threshold calibration and inference kernel

For each AWID3 normal training trace, the first 75% of normal windows fit the scaler and detector weights, 60 windows (15 s) are purged to break filter memory, and the remaining normal windows calibrate the threshold. With seed 42, this produces 2,985 fit windows, 300 purged windows, and 698 normal calibration windows. Filtering raw calibration scores (resetting at trace boundaries and gaps) gives the operating threshold via the rule $q_{99.5} + 0.75\,\sigma$, exported in IEEE-754 float32 as **`FP32_TAU = 9.604947`** (`9.604947090f`, allowing 1 positive window out of 698). An independent raw-score gate for accepting site recalibration traffic uses $q_{99.8} + 1.0\,\sigma$, exported as **`FP32_GATE = 13.020349`** (`13.02034855f`). The operating threshold stays fixed during local site calibration.

A live alert triggers when $s[t] \ge \tau$ across two consecutive eligible windows after calibration, excluding channel-hop warm-up windows and empty windows with zero valid frames. After the anomaly decision is made, firmware assigns a diagnostic label (`DEAUTH`, `DISAS`, `REASSOC`, `EVIL_TWIN`, `ROGUE_AP`, or `L2_ANOMALY`) from frame counters for display only; the label never affects detection.

Production firmware runs a two-row tiled IEEE-754 FP32 matrix-vector kernel in [ewids_engine.c](../firmware/components/ewids_core/src/ewids_engine.c) using [ewids_fp32.h](../firmware/components/ewids_core/include/ewids_fp32.h) (4,548 bytes of model parameters). Each branch evaluates one `logf` over the exponent-normalized product $\prod_j (1 + v_j^2/\nu)$ instead of 16 `log1pf` calls. Reference INT16 and INT8 kernels are compiled only when `-DEWIDS_REFERENCE_KERNELS` is set for offline host and QEMU verification, adding zero bytes to the production binary.

## 4. Local calibration and NVS storage

Because ambient Wi-Fi density varies across sites, on-device calibration re-centers only the 9 ambient traffic features (indices 1, 2, 7, and 9 to 14). The 7 protocol and RF anomaly features (indices 0, 3, 4, 5, 6, 8, and 15) and the threshold $\tau$ stay fixed at their trained values.

Cold calibration runs at boot when no valid profile exists in NVS and collects 24 clean windows containing valid frames. Empty windows do not increment clean or contaminated counts. Holding `BOOT` for 2.5 s or sending `CAL:<n>` over UART starts an on-demand recalibration. A window with valid frames is marked clean only if it has zero deauth or disassoc frames, zero trusted-AP anomalies (cloned SSID, TSF rewind, beacon IE length change of 30% or more, PMF downgrade, or unexplained RSSI jump), `ie_rsn_mismatch < 1`, and `eapol_handshake_asym < 3`. During recalibration, the raw anomaly score must also stay at or below `FP32_GATE` (`13.020349`).

A manual request starts a fresh window. Frames captured before the request do not enter the new fit. During channel settling, firmware skips windows with no flags or only RSSI or risk-gate flags. Direct protocol evidence still counts. A shared SSID is compared by length and 32-bit fingerprint. This is a heuristic, and collisions are possible. Older profiles retain their layout and acquire the new fingerprint when the AP is seen again.

With a reference present, an SSID match alone and a raw score below 9.604947 defer the window. Deferred windows contribute neither samples nor contamination, and provisional AP changes are rolled back. At most `n` such windows can be deferred per request. Further matches, corroborating flags or a higher score count as contaminated. A first fit without a reference receives no shared-name deferral.

If contaminated windows reach $\max(3, \lfloor n/10 \rfloor)$, firmware rejects the calibration run and restores the prior profile (or the built-in baseline if none has been saved). Any non-clean reason is reported in the `unclean` bitmask (`EWIDS_UNCLEAN_*` in `ewids_engine.h`).

Holding BOOT is equivalent to `CAL:40` for calibration. Four contaminated windows in total cancel that request. Cold start targets 24 accepted windows and cancels after three. The counters are cumulative. Empty windows can extend the wall time.

Profiles are stored in NVS namespace `ewids_cal` under key `profile_fp32` as a 2,400-byte version-7 blob (`EW16` magic, ambient scaler, AP reference table, subtype histogram, global IE/PMF baseline, and CRC-32). CRC-32 detects accidental flash corruption on load; it does not encrypt or cryptographically authenticate the blob.

The separate 20-byte NVS record `last_reject_v1` stores counters, channel, flags and fallback state without network identifiers. The OLED shows one reason from the final bad window and the combined flags. `STATUS` reports the current state first and then emits `LAST_CAL_REJECT` if available. A later success leaves that history intact. `NVS:ERASE` removes both records. Do not use it for routine troubleshooting.

## 5. Display, local alerts, and UART CLI

The 128 x 64 I2C OLED (`0x3C`, 21 characters per line) renders four states:

| Phase | Displayed fields |
| :--- | :--- |
| Start-up | Product name, `PASSIVE WI-FI IDS`, progress bar, boot stage (`SETTING UP...`, `PROFILE LOADED` or `NO SAVED PROFILE`, `RADIO LISTENING`, `READY`), firmware version |
| Cold calibration | `LEARNING NETWORK...`, progress bar, clean window count, profiled AP count, active channel or source |
| Calibration result | `SETUP COMPLETE` with AP count, or `CALIBRATION REJECTED` |
| Monitoring | Active channel during live capture (or clean `EWIDS-16` header during replay), `STATUS: IDLE` or `ABNORMAL`, BSSID and SSID, `CPU` (mean of both cores), `RAM` (internal heap used), `TEMPERATURE` |

During idle monitoring, the BSSID and SSID rows stay blank. On a confirmed live alert, the display shows the inferred victim BSSID (or the candidate AP address for a rogue AP tag) and looks up its SSID in a volatile cache fed by beacons and probe responses. Unknown or hidden names appear as `UNKNOWN`, printable ASCII is kept, and unsupported bytes map to `?`. Because a MAC address or SSID can be spoofed, displayed identities are diagnostic clues rather than proof of origin.

The OLED sleeps automatically after 8 s of idle operation. Active alerts, calibration progress, calibration status screens, and a short `BOOT` press extend the awake timer so the panel stays steady during activity and turns off smoothly 8 s after activity stops. A short `BOOT` press also mutes a sounding alarm, and sending `OLED:ON` keeps the panel awake continuously. The OLED driver uploads only dirty display pages and retries after I2C errors.

Die temperature comes from the internal ESP32-S3 sensor via the ESP-IDF driver, which converts raw codes to whole degrees and subtracts a chip-specific eFuse offset; the OLED displays rounded whole degrees while UART preserves the calibrated fractional reading. Alert tone patterns drive GPIO4 (active-low PNP buzzer), and the status RGB LED uses GPIO48.

UART operates at 115200 baud with newline-terminated commands: `STATUS`, `HELP`, `MODE:LIVE`, `MODE:REPLAY`, `RRESET`, `RWIN,<id>,<f0>,...,<f15>`, `RCAL[:N]`, `CAL[:N]`, `HOP:0|1`, `CH:<1..13>`, `DWELL:<1..40>`, `OLED:ON|SLEEP|WAKE`, `TELEM:0|1`, `SIREN:<1..3>`, `MUTE`, `BUZZ:TEST`, `LOG:STATUS`, `LOG:READ`, `LOG:READ:<id>`, and `NVS:ERASE`. Sending `MODE:REPLAY` or `RCAL[:N]` enters deterministic feature replay; after 30 s without replay input, firmware returns to `LIVE` capture.

Each `@EWIDS_TELEM:` JSON line emits window start time, channel, frame counts, score, threshold, alert state, calibration state, `unclean` bitmask, per-core CPU load, RAM usage, task stack high-water marks, die temperature, raw features, and compute timers. In telemetry, `dsp_us` covers feature extraction and state updates, `gate_us` times the calibration-gate evaluation, `infer_us` times any separate final scoring pass (zero when the gate pass already uses the active normalization and is reused), and `win_us` is their sum. These timers measure compute stages on Core 1 and exclude RF arrival, UART TX, and OLED scheduling. A host can capture a detailed telemetry trace. The separate on-board journal stores only summaries of confirmed live alerts.

### Local alert journal

Only the live monitor submits confirmed events after warm-up and debounce. The alert tag describes an observed pattern. It does not establish an attacker's identity or prove an attack. UART replay and the isolated synthetic benchmark do not add episodes. Requesting a new local calibration or entering replay closes the current episode.

The monitor submits window summaries to a 16-entry queue without waiting. A separate worker owns the Flash partition. It records the first confirmed window immediately. Until the quiet gap reaches 10 s, another confirmed window extends the episode, even across channel changes. A positive gap creates a new burst. The episode counts activity across the sensor, so unrelated alerts close in time can share one record. The channel and tag masks preserve the set observed, without mapping individual tags to channels. A later alert starts a new episode if the gap since the previous window's end is at least 10 s.

| Part | Stored fields | Recovery |
| --- | --- | --- |
| First 32 B | Sequence ID, boot nonce, first start in ms, first channel, pattern, score, format and CRC-32 | A torn or corrupt header is ignored |
| Last 32 B | Last exclusive end in ms, hits, bursts, peak score, channel and pattern masks, dropped count and chained CRC-32 | A valid start with no valid end remains incomplete after restart |

The queue can drop observations if it fills. Each lost observation can affect the number of hits or bursts. The journal writes each half once, with no periodic writes during a sustained episode. While an episode is open, its summary exists in RAM. Loss of power can therefore discard the summary. CRC detects accidental corruption. The records are plaintext, with no cryptographic authentication. Boot IDs separate sessions and uptime cannot establish a calendar date.

The configured 4 MiB layout leaves 2,112 KiB after the factory application slot. A 1,792 KiB partition at `0x1f0000` uses 448 of the 528 free erase sectors (84.85%). This reserves 320 KiB at the end of the configured address range. Capacity is computed from partition size divided by 64 B. At wrap, the worker erases the oldest sector of 64 slots, leaving 28,609 to 28,672 records after each successful append in a fully populated journal without damaged records. It never erases NVS. At boot the scanner checks headers without erasing anything. A missing, read-only or encrypted journal disables the worker. An I/O error stops new writes until reinitialization. Flash operations can still stall execution on the chip. Their impact on received traffic requires board measurements.

| UART query | Response |
| --- | --- |
| `LOG:STATUS` | `writable`, `slots`, `newest`, `open`, `dropped`, `errors`, `quiet_ms`. The newest ID is a sequence number and may exceed the slot count. |
| `LOG:READ` | Latest record with state `open`, `closed` or `incomplete`, or `LOG_MISSING`. |
| `LOG:READ:<id>` | Request one positive decimal ID. Erased or corrupt records return `LOG_MISSING`. Check status for I/O errors. |

Mask bit 0 denotes channel 1. Pattern bits 0–5 denote L2 anomaly, deauthentication, disassociation, reassociation, rogue AP and evil twin. `NVS:ERASE` clears calibration and rejection diagnostics only. The CLI provides read-only access to alert records.

## 6. Offline RX trace scoring

Running `make rx-trace` builds `build/score_rx_trace` from the exact same C MAC parser, window collector, DSP front end, and two-row FP32 scorer used in firmware. It reads normalized single-radio RX frames from stdin and writes one CSV row per window to stdout:

```text
timestamp_us,channel,rssi_dbm,noise_floor_dbm,rate_half_mbps,sig_mode,rx_state,sig_len,mpdu_hex
```

Provide a nondecreasing microsecond clock, the actual 2.4 GHz channel (channel transitions open a new window), physical mode, receive status, and original wire length including FCS (`sig_len`, matching ESP32 metadata). Supply up to 512 MAC bytes as unspaced hex, or `-` when absent. Run `build/score_rx_trace < rx.csv > windows.csv`; an optional integer argument sets the consecutive-window debounce count (default `2`), and EOF flags an incomplete trailing window with `partial=1`.
