# Reproducing EWIDS-16

This guide covers end-to-end setup and reproduction from a fresh clone: Python environment setup, flashing prebuilt or source-built ESP32-S3 firmware, offline C17/Python/QEMU checks, AWID3 dataset preparation, multi-seed ML benchmarks, figure generation, and ESP32-S3 hardware profiling.

Keep temporary outputs in a private directory outside the repository (`OUT`). Set `DATA` to the directory holding the derived AWID3 Parquet splits, `FIXTURE` to the folder containing the synthetic capture, metadata and labels listed in `results/device/fixture.sha256`, and `PORT` to an authorized ESP32-S3 serial port (for example `/dev/ttyUSB0` or `COM10`). No raw wireless captures, AWID3 files, or local network identifiers are bundled in this repository.

## 1. Prerequisites and Python setup

Required tools:
- **Python `>= 3.10`** for offline verification, training, benchmarks, and plotting.
- **GCC (C17) and `make`** for host parity tests and the offline RX trace scorer.
- **`esptool`** to flash a prebuilt release binary, or **ESP-IDF (`v5.x`; verified on `v5.4`)** to build firmware from source.
- **Optional:** Espressif QEMU (`qemu-system-xtensa`) for emulated Xtensa checks, and `tectonic` or `pdflatex` to recompile `figures/fig00_system_architecture.tex`.

Clone the repository and install the `ewids` package in editable mode inside a virtual environment:

```sh
git clone https://github.com/dunglt69/ewids-16.git
cd ewids-16

python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -e .
```

Pin single-threaded BLAS reductions before running deterministic export or benchmark checks so floating-point sums match the frozen calibration SHA-256 digest:

```sh
export PYTHONPATH=python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

## 2. Firmware installation on ESP32-S3

Download [v1.0.3](https://github.com/dunglt69/ewids-16/releases/tag/v1.0.3) and verify `SHA256SUMS`. Use [FLASHING.md](https://github.com/dunglt69/ewids-16/releases/download/v1.0.3/FLASHING.md) for the commands. The target is an unencrypted ESP32-S3 development board. Back up the existing layout and check that `0x1f0000` through `0x3affff` is available for the journal.

| Installation | Files and offsets | Saved calibration |
| --- | --- | --- |
| Standard EWIDS v1.0.1 or v1.0.2 board | `-partitions.bin` at `0x8000` and `-app.bin` at `0x10000` in one write | Preserved |
| Board already using the journal layout | `-app.bin` at `0x10000` | Preserved |
| Fresh installation | `-merged.bin` at `0x0` | **Overwritten** |

After startup, send `LOG:STATUS` at 115200 baud. Expect `writable=1` and `slots=28672`. On the old partition table, an application-only update leaves monitoring active and history unavailable.

### Build and flash from source

With ESP-IDF (`v5.x`) activated in the shell:

```sh
cd firmware
idf.py set-target esp32s3
idf.py build
idf.py -p "$PORT" flash monitor
```

After calibration, send `STATUS` at 115200 baud. A build from this source reports `fw="1.0.3"`, `model="EWIDS-16 FP32"`, and `mode=0` (live capture).

## 3. Offline verification (no dataset or board required)

All checks below run directly on the repository contents:

```sh
python -m unittest discover -s tests -v
python tools/audit_normal_only.py results/robustness/normal_only --check
make host-test
make rx-trace
```

- `unittest` runs all 20 Python checks covering data split invariants, export locks, calibration checks, and release evidence.
- `audit_normal_only.py --check` verifies all 1,066 locked normal-only calibration records and 3,198 evaluations under `results/robustness/normal_only/`.
- `make host-test` compiles and executes strict C17 host parity (`test_host_parity.c`) and `23/23` edge-case tests (`test_edge_cases.c`).
- `make rx-trace` builds `build/score_rx_trace`, which runs the production C17 engine on offline RX traces.

If ESP-IDF and Espressif QEMU are installed, run the combined host C17, ESP32-S3 QEMU, and production firmware build check:

```sh
python tools/run_qemu_verify.py --logs-dir "$OUT/verification" --artifacts-dir "$OUT/tested-images"
```

Use a new output directory for the verified images. Pass `--publish-json "$OUT/verification.json"` to a full run to export the checks without emulator cycle counts. Keep the original benchmark evidence separate. The journal build has its own [verification file](../results/fp32/alert_log_verification.json).

## 4. AWID3 dataset preparation and offline ML benchmarks

1. Obtain the official **AWID3** dataset (`Deauth`, `Disas`, `(Re)Assoc`, `Rogue_AP`, `Evil_Twin`) as documented in [data/README.md](../data/README.md).
2. Inspect raw TShark CSV folders or extract 250 ms windows from a single capture:

```sh
python -m ewids.features --csv-root /path/to/AWID3/CSV
python -m ewids.features --csv-file capture.csv --scenario Deauth --out-file "$OUT/capture.parquet"
```

3. Point `DATA` (`EWIDS_DATA_DIR`) to the preserved split bundle containing `awid3_train_normal_32f.parquet`, `awid3_sandbox_dev_32f.parquet`, `awid3_quarantined_vault_UNTOUCHED.parquet`, and `awid3_boundary_transition_audit.csv`, then reproduce the export and benchmark suites:

```sh
export EWIDS_DATA_DIR="$DATA"

# Verify deterministic seed-42 FP32 header export (a1d2b1cc... calibration hash)
python tools/export_fp32.py "$DATA" --check

# Main single-seed benchmark and quantization study
make benchmark DATA_DIR="$DATA" BENCHMARK_RESULTS_DIR="$OUT/main"

# Multi-seed (Protocol A) + purged 5-fold CV (Protocol B) and DSP/component ablations
python -m ewids.robustness --data-dir "$DATA" --results-dir "$OUT/robustness"

# Fair 22-model per-model threshold comparison (Protocols A, B, and leaky reference R)
python -m ewids.fullbench --data-dir "$DATA" --results-dir "$OUT/fullbench"

# All 16 DSP feature subsets and threshold/recalibration length sensitivity
python -m ewids.sensitivity --data-dir "$DATA" --results-dir "$OUT/sensitivity"

# Equal-budget 3-candidate hyperparameter check
python -m ewids.tuned "$DATA" "$OUT/tuned_runs.csv"

# Normal-only threshold lock and evaluation study
python tools/normal_only.py lock "$DATA" "$OUT/normal_only"
python tools/normal_only.py evaluate "$DATA" "$OUT/normal_only"
```

Omit `--check` on `export_fp32.py` only when intentionally regenerating `firmware/components/ewids_core/include/ewids_fp32.h`; major numerical library upgrades can change exact bit hashes.

## 5. Reproducing publication figures

Regenerate all 14 PNG and vector PDF figure pairs under `figures/` from the CSV/JSON artifacts in `results/`:

```sh
make figures
```

To recompile the standalone TikZ system architecture diagram (`figures/fig00_system_architecture.{pdf,png}`):

```sh
tectonic -X compile figures/fig00_system_architecture.tex
```

## 6. ESP32-S3 hardware benchmarks

### 6.1 Pre-warmed 3 x 5 min synthetic frame replay

This test validates the full Core 0 parser, SPSC ring buffer, 250 ms window collector, DSP front end, two-row FP32 scorer, OLED task, and UART output at thermal equilibrium under controlled frame rates without touching the RF front end or NVS flash:

```sh
python tools/prepare_lab.py "$FIXTURE" "$OUT/lab" --windows 1200 --prewarm-windows 2880
```

Build and flash the isolated ESP-IDF project generated in `$OUT/lab/firmware` onto the test board (it embeds the checked synthetic fixture and disables Wi-Fi RX, calibration persistence and the live journal; never distribute this test image). Close other serial monitors, then capture and summarize:

```sh
python tools/capture_lab.py "$PORT" "$OUT/raw" --windows 1200 --prewarm-windows 2880
python tools/summarize_lab.py "$OUT/raw" "$OUT/load" --windows 1200
```

`capture_lab.py` runs a 12-minute normal-traffic thermal pre-warm (`2,880` windows) followed by `idle`, `mixed`, and `stress` for `1,200` measured 250 ms windows (`5 min`) each (after 40 warm-up windows and a `0.25 s` reset pulse so the chip stays at steady temperature). It rejects sequence gaps, counter mismatches, and unexpected resets; `summarize_lab.py` verifies zero ring drops, zero window overflows, and sub-250 ms compute deadlines, writing `raw_matrix.csv` and `fig11_raw_matrix.{png,pdf}`.

### 6.2 Production UART feature replay

Restore the application built from `firmware/` and check `STATUS` for `fw="1.0.3"`, `model="EWIDS-16 FP32"` and `mode=0` before and after replay. Keep the isolated lab image separate.

```sh
python tools/verify_fp32.py "$DATA" "$OUT/replay" --port "$PORT"
```

`verify_fp32.py` replays all 698 calibration, 1,544 Dev, and 1,478 Test feature vectors in chronological order without transmitting labels, resetting causal filter history at scenario boundaries and gaps, and returning the board to `LIVE` after each split. It asserts zero decision mismatches against Python, checks the frozen Test vault SHA-256, verifies score agreement (`atol=2e-4, rtol=1e-4`), and writes `$OUT/replay/parity.json` alongside the logs. Review the output before replacing any checked-in evidence. Omit `--port` to re-verify saved CSV logs offline. Acceptance gates are documented in [results/robustness/PROTOCOL.md](../results/robustness/PROTOCOL.md).

## Reading alert history

Releases through v1.0.2 predate the journal. To use it, review the source partition table against the board layout and back up any existing data at the intended address first. The application and NVS offsets in this repository stay unchanged. An application-only update cannot add a partition. Do not use a merged factory image over data you need to keep.

Close other programs using the serial port. The reader sends only status and record queries at 115200 baud. It does not request a mode change, a calibration or an erase. Some USB serial boards reset when the port opens. A reset during a live episode can leave it incomplete.

```sh
python tools/read_alerts.py --port "$PORT" --status
python tools/read_alerts.py --port "$PORT" --limit 20
python tools/read_alerts.py --port "$PORT" --all > "$OUT/alerts.jsonl"
```

Export runs newest first, up to one full rotation from the newest ID seen at the start. Monitoring continues during export. For gaps, device errors or lost observations, inspect `--status` again. Treat the export as private operational data.
