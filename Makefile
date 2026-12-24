PYTHON ?= python
CC ?= gcc
CFLAGS ?= -std=c17 -Wall -Wextra -Werror -O3
CORE := firmware/components/ewids_core
MAIN := firmware/main
CORE_SOURCES := $(wildcard $(CORE)/src/*.c)

.PHONY: check host-tests

check: host-tests
	ruff check python tools tests
	ruff format --check python tools tests
	$(PYTHON) -m unittest discover -s tests -v

host-tests:
	mkdir -p build
	$(CC) $(CFLAGS) -I$(CORE)/include firmware/tests/test_frame.c $(CORE_SOURCES) -lm -o build/test_frame
	./build/test_frame
	$(CC) $(CFLAGS) -I$(CORE)/include firmware/tests/test_features.c $(CORE_SOURCES) -lm -o build/test_features
	./build/test_features
	$(CC) $(CFLAGS) -I$(MAIN) firmware/tests/test_alert_log.c $(MAIN)/alert_log.c -lm -o build/test_alert_log
	./build/test_alert_log
	$(CC) $(CFLAGS) -I$(CORE)/include firmware/tests/test_model.c $(CORE_SOURCES) -lm -o build/test_model
	./build/test_model
