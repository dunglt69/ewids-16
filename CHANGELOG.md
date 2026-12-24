# Changelog

## 2.0.0 (2026-12-24)

### Results of v1.0.0 to v1.0.3 are withdrawn

The detection results published with these versions are inaccurate because of the data processing. Do not cite them. Two faults affect them.

- **Damaged input columns.** In the copy of the AWID3 CSV files used here, 167 of 227 files had passed through a spreadsheet program. The RSSI column `radiotap.dbm_antsignal` holds one value per antenna, such as `-36-41-36`, and had been evaluated as a subtraction, which gives −113 dBm. The absolute time column had been rounded to whole seconds. All 105 files with attack frames were damaged, but only 62 of the 122 files without them, so the damage itself separated the classes. Version 2 reads `wlan_radio.signal_dbm` and `frame.time_relative`, which are complete in every file.
- **Two definitions of the same features.** The firmware and the Python code computed several features differently, so the results of the Python code did not describe the device.

### Added

- **One protected network.** The board watches the network that you choose. Version 1 listened to every network on three channels, so whatever a neighbour did looked like an anomaly.
- **A console in the browser** (`web/index.html`): scan, choose the network, learn, watch the anomaly level, read and export the alarms, see the state of the device. One HTML file for Chrome and Edge.
- **Learning on the device** for a chosen time, with a random sample of 600 windows. Network and model are stored in flash.
- **A siren.** The buzzer sweeps between 0.8 and 2.6 kHz for as long as the alarm lasts. `MUTE:1` silences it.
- **Factory knowledge.** The covariance of normal traffic comes with the firmware, so half a minute to a few minutes on site are enough.
- **Cleaned learning.** Windows that the factory knowledge calls impossible are left out of the learning.
- **Visits to other channels** that find a copy of the network on another 2.4 GHz channel.
- A comparison of twelve unsupervised detectors under one protocol, with experiments on the learning time (`tools/learning_time.py`), attacks while learning (`tools/disturbed_learning.py`), the use of the network (`tools/usage_test.py`), other settings (`tools/settings.py`) and an hour recorded at home (`tools/home_test.py`).
- An analysis of every false positive (`tools/explain_alarms.py`).
- Checks of the C code against Python (`tools/verify_features.py`), scapy (`tools/verify_parser.py`) and NumPy (`tools/verify_dsp.py`), and a replay of AWID3 frames on the board.
- A function test of a connected board with 19 cases (`tools/check_board.py`).

### Changed

- One Mahalanobis model with INT8 weights and vector instructions replaces the model that was fitted on a computer and compiled into the firmware.
- 8 imaginary frames with the usual value of the network steady every ratio. One retried frame in a nearly empty window no longer looks like an attack.
- F2, F3, F5 and F15 look at beacons and at the frames that start or end a connection, and F4 ignores Null frames. A network that is used more than during the learning no longer looks like an attack.
- The alarm follows accumulated evidence instead of consecutive windows. It has a beginning and an end, and names the feature that moved most.
- Features are added up frame by frame. The limit of 512 frames per window is gone.
- `MUTE` takes a value, `MUTE:1` or `MUTE:0`.

### Fixed

- Probe responses were used as a reference for the beacon clock. They arrive at another moment than beacons, which looked like a jump of the clock.
- The serial console stopped after a very long line.
- `TASKS` printed wrong CPU shares once the board had been on for 71.6 minutes, because the run time was counted in 32 bits.
- Drawing the display blocked the monitor for almost 100 ms. One page is now sent per pass.
- The monitor task is watched by the task watchdog.

### Upgrading

The partition table is the one of 1.0.3. From 1.0.2 or earlier, flash the complete image, not only the application. Models of version 1 cannot be used. Choose the network in the console after the update.

## 1.0.3, 1.0.2, 1.0.1, 1.0.0

A detector that was fitted on a computer. 1.0.3 added the alarm log in flash. The files are kept under their [tags](https://github.com/dunglt69/ewids-16/tags). The published detection results are inaccurate because of the data processing, see above.
