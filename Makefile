PYTHON ?= python
CC ?= gcc
DATA_DIR ?= ./data
RESULTS_DIR ?= ./results
BENCHMARK_RESULTS_DIR ?=
FIGURES_DIR ?= ./figures
PORT ?=

.PHONY: help host-test rx-trace model-check benchmark figures qemu-verify fw-build clean

help:
	@echo "EWIDS-16 Build & Verification Targets:"
	@echo "  make host-test    Compile and run strict C17 host parity + edge-case tests"
	@echo "  make rx-trace     Build the offline RX trace scorer using the production engine"
	@echo "  make benchmark    Run the offline benchmark suite into a new results directory"
	@echo "  make figures      Generate publication-grade PDF + 300 DPI PNG figures"
	@echo "  make qemu-verify  Run Host GCC + ESP32-S3 QEMU + production idf.py build/size"
	@echo "  make fw-build     Build production ESP-IDF firmware (firmware/)"
	@echo "  make clean        Remove local build/temporary artifacts"

host-test:
	$(CC) -DEWIDS_REFERENCE_KERNELS -std=c17 -O3 -Wall -Wextra -Werror -Wshadow -Wpointer-arith -Wcast-qual \
		-Ifirmware/components/ewids_core/include -Ifirmware/tests \
		firmware/tests/test_host_parity.c \
		firmware/components/ewids_core/src/ewids_dsp.c \
		firmware/components/ewids_core/src/ewids_simd.c \
		firmware/components/ewids_core/src/ewids_engine.c \
		-lm -o .tmp_test_parity && ./.tmp_test_parity
	$(CC) -DEWIDS_REFERENCE_KERNELS -std=c17 -O3 -Wall -Wextra -Werror -Wshadow -Wpointer-arith -Wcast-qual \
		-Ifirmware/components/ewids_core/include -Ifirmware/tests -Ifirmware/main \
		firmware/tests/test_edge_cases.c \
		firmware/main/serial_cli.c \
		firmware/components/ewids_core/src/ewids_dsp.c \
		firmware/components/ewids_core/src/ewids_simd.c \
		firmware/components/ewids_core/src/ewids_engine.c \
		-lm -o .tmp_test_edge && ./.tmp_test_edge
	$(CC) -std=c17 -O2 -Wall -Wextra -Werror -Wshadow -Ifirmware/main -Ifirmware/components/ewids_core/include \
		firmware/tests/test_alert_log.c firmware/main/alert_log.c firmware/main/serial_cli.c -lm -o .tmp_test_log && ./.tmp_test_log
	rm -f .tmp_test_parity .tmp_test_edge .tmp_test_log

rx-trace:
	mkdir -p build
	$(CC) -std=c17 -O3 -Wall -Wextra -Werror -Ifirmware/components/ewids_core/include \
		tools/score_rx_trace.c firmware/components/ewids_core/src/ewids_engine.c \
		firmware/components/ewids_core/src/ewids_dsp.c \
		-lm -o build/score_rx_trace

model-check:
	PYTHONPATH=python $(PYTHON) tools/export_fp32.py "$(DATA_DIR)" --check

benchmark:
	PYTHONPATH=python $(PYTHON) -m ewids.benchmark \
		--data-dir "$(DATA_DIR)" $(if $(BENCHMARK_RESULTS_DIR),--results-dir "$(BENCHMARK_RESULTS_DIR)")

figures:
	PYTHONPATH=python $(PYTHON) -m ewids.plots \
		--results-dir "$(RESULTS_DIR)" \
		--figures-dir "$(FIGURES_DIR)"

qemu-verify:
	$(PYTHON) tools/run_qemu_verify.py

fw-build:
	cd firmware && idf.py set-target esp32s3 && idf.py build && idf.py size

clean:
	rm -rf .tmp_test_parity .tmp_test_edge firmware/build firmware/tests/qemu_bench_app/build
