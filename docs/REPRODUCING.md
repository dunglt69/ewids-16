# Reproducing EWIDS-16 v1.0.0

All software, QEMU, and ESP32-S3 checks run from the repository root using Python (`>= 3.10`, with dependencies from `pyproject.toml`), GCC (C17), and ESP-IDF (`v5.x`; verified on v5.4). Keep temporary outputs in a fresh private folder (`OUT`). Set `DATA` to the directory holding the derived AWID3 parquet files, `FIXTURE` to a local synthetic 802.11 PCAP fixture, and `PORT` to an authorized ESP32-S3 serial port. No raw captures, datasets, or local wireless identifiers are bundled in the repository.

## 1. Software, export, and QEMU verification

Pin BLAS thread counts to 1 so floating-point reductions match the frozen calibration SHA-256 digest:

```sh
export PYTHONPATH=python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -m unittest discover -s tests -v
python tools/audit_normal_only.py results/robustness/normal_only --check
python tools/export_fp32.py "$DATA" --check
python tools/run_qemu_verify.py --logs-dir "$OUT/verification"
```

- `unittest` runs all 20 Python checks covering data split integrity, export invariants, calibration locks, and repository hygiene.
- `audit_normal_only.py --check` verifies all 1,066 locked normal-only calibration records and 3,198 evaluations under `results/robustness/normal_only/`.
- `export_fp32.py "$DATA" --check` reads only `awid3_train_normal_32f.parquet`, refits the seed-42 `16-16-8-16-16` FP32 detector, confirms the frozen calibration hash (`a1d2b1cc...`), and asserts byte-for-byte agreement with `firmware/components/ewids_core/include/ewids_fp32.h` and `results/fp32/calibration.json`. Omit `--check` only when regenerating the header intentionally; major numerical library upgrades can alter exact bit hashes.
- `run_qemu_verify.py` compiles and runs strict C17 host parity and edge-case tests (`20/20`), builds the production ESP-IDF firmware (`0` warnings), and executes ESP32-S3 QEMU checks confirming bit-exact INT16/INT8 SIMD parity, test-vector parity, NVS calibration serialization, and SSID/window tracking. Pass `--publish-json` to write `results/fp32/verification.json` without emulator cycle counts (QEMU cycles are excluded from hardware timing claims).

To run only the strict host C17 checks or build the offline RX trace scorer:

```sh
make host-test
make rx-trace
```

## 2. Isolated 3 x 75 s synthetic frame replay

This test validates the full Core 0 parser, SPSC ring buffer, 250 ms window collector, DSP front end, two-row FP32 scorer, OLED task, and UART output under controlled frame rates without touching the RF front end or NVS flash:

```sh
python tools/prepare_lab.py "$FIXTURE" "$OUT/lab"
```

Build and flash the isolated ESP-IDF project generated in `$OUT/lab/firmware` onto the test board (it embeds the checked synthetic fixture and disables Wi-Fi RX and NVS writes; never distribute this test image). Close other serial monitors, then capture and summarize:

```sh
python tools/capture_lab.py "$PORT" "$OUT/raw"
python tools/summarize_lab.py "$OUT/raw" "$OUT/load"
```

Each load case (`idle`, `mixed`, `stress`) runs a 10 s reset hold, 40 warm-up windows, and 300 measured 250 ms windows (75 s). `capture_lab.py` rejects sequence gaps, counter mismatches, and resets; `summarize_lab.py` verifies zero ring drops, zero window overflows, and sub-250 ms compute deadlines, writing `raw_matrix.csv` and `fig11_raw_matrix.{png,pdf}`.

## 3. Production UART feature replay

Reflash the production firmware from `firmware/` onto the board and confirm `STATUS` reports `fw="1.0.0"`, `model="EWIDS-16 FP32"`, and `mode=0` (`LIVE`) before and after replay. Never run production feature parity against the isolated lab image.

```sh
python tools/verify_fp32.py "$DATA" "$OUT/replay" --port "$PORT"
```

`verify_fp32.py` replays all 698 calibration, 1,544 Dev, and 1,478 Test feature vectors in chronological order without transmitting labels, resetting causal filter history at scenario boundaries and gaps, and returning the board to `LIVE` after each split. It asserts zero decision mismatches against Python, checks the frozen Test vault SHA-256, verifies score agreement (`atol=2e-4, rtol=1e-4`), and writes `results/fp32/parity.json`. Omit `--port` to re-verify saved CSV logs offline. Acceptance gates are documented in [results/robustness/PROTOCOL.md](../results/robustness/PROTOCOL.md).
