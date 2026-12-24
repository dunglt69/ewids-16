# Guide

1. [Build and flash](#1-build-and-flash)
2. [Choose and learn a network](#2-choose-and-learn-a-network)
3. [Read the device](#3-read-the-device)
4. [Serial protocol](#4-serial-protocol)
5. [Reproduce the experiments](#5-reproduce-the-experiments)
6. [Measure on a board](#6-measure-on-a-board)

## 1. Build and flash

Install [ESP-IDF 5.4](https://docs.espressif.com/projects/esp-idf/en/v5.4/esp32s3/get-started/index.html). Wire the display and the buzzer as described in [HARDWARE.md](HARDWARE.md), or leave them out.

```sh
cd firmware
idf.py set-target esp32s3
idf.py -p PORT flash
```

`PORT` is the serial port of the board, for example `COM5` or `/dev/ttyUSB0`. The image fits a 4 MB flash. To keep what is on the board now, read it first:

```sh
python -m esptool --chip esp32s3 -p PORT read_flash 0 ALL backup.bin
```

Pins, the learning time and the number of learning windows are in `idf.py menuconfig` under *EWIDS-16*.

A board without a model does not wait for the console. It learns the strongest network in reach for 5 minutes. Choose your own network as described below, this replaces the first model.

## 2. Choose and learn a network

Open [`web/index.html`](../web/index.html) in Chrome or Edge on Windows, macOS or Linux. A double click on the file is enough. Firefox, Safari and phones cannot reach a serial port. Only one program can open the port, so close `idf.py monitor` first.

1. Press **Connect** and choose the port. An empty list often means a cable without data lines.
2. On the page **Network**, press **Scan**. The board listens on every channel for about four seconds. It does not transmit.
3. Click on your network. The page lists its access points and warns when they use different channels or different security. If one of them is not yours, it may be a copy. Find out before you learn, because a copy that is on air while learning is taken for one of your access points.
4. Choose a learning time and press **Protect**.

![Choosing a network. Two access points use one name, so the page warns](images/console_network.png)

*Simulated data.*

**How long to learn.** The board knows from the factory how normal traffic varies, so five minutes are enough to start. A longer time covers more of the habits of your network, and the console recommends 15 minutes. Use the network as usual meanwhile. The time is measured by the clock. If fewer than 120 windows held a frame by then, because the signal is weak, learning goes on until there are enough. At most 600 windows are kept, drawn at random from the whole time.

**When to learn again.** After you changed the router, its channel plan or its place, after you moved the board, or when a harmless habit raises alarms. Press **Learn again** or hold the BOOT button for 3 s. The old model stays in flash until the new one is ready.

## 3. Read the device

| Situation | LED | Display | Console |
| --- | --- | --- | --- |
| Learning | Blue | `LEARNING` with a bar | Learning |
| Normal | Green | `STATUS: NORMAL` | Protected |
| Alarm | Red, and a siren until the network is back to normal | `STATUS: ALARM` and the cause | Under attack |
| Nothing heard for 5 s | Orange | `NO SIGNAL` | No signal. The board searches again every 10 s, also on other channels |
| No model | Orange | `NO MODEL` | Not set up |

The display switches off after 10 s. A short press on BOOT, an alarm or the end of learning switches it on. Network, model and alarms survive a power failure. The board has no clock of its own. The console sets the time when it connects, and until then an alarm is stored without a date.

![The list of alarms with the details of one](images/console_events.png)

*Simulated data.*

**When an alarm starts and ends.**

- Every abnormal window of 250 ms adds up to one point of evidence, a quiet one takes 0.02 away. The alarm starts at 5 points. Clearly abnormal traffic reaches this in 1.25 s. A single event of one second gives at most four points and raises no alarm.
- The alarm ends after 2 s without an abnormal window. An attack that comes in bursts gets more time, twice its usual pause, so that it stays one alarm.
- A copy of the network on another channel is heard only during a short visit. A round over all channels takes about 10 s, so the alarm comes up to about 11 s after the copy was switched on. When the copy is gone, the board first listens for it a few more times. The alarm then ends after about 5 s.

**Causes.** The cause is the feature farthest from normal. It says what was observed and does not name an attack.

| | Name on the display and in the log | What moved | An ordinary reason |
| --- | --- | --- | --- |
| F1 | `DEAUTH RATE` | Deauthentication and disassociation frames per second | An access point that restarts |
| F2 | `MANAGEMENT MIX` | How evenly beacons and connection frames are spread over their types | Many devices that join |
| F3 | `FRAME TYPES` | Mix of these types against the usual mix | A device that joins or leaves |
| F4 | `OPEN FRAMES` | Unencrypted data, or a farewell to everybody | An access point that restarts |
| F5 | `SEQUENCE GAPS` | Jumps in the sequence numbers of a sender | A weak signal |
| F6 | `BEACON CONTENT` | An unknown access point under your name, or a changed beacon | A new repeater, a router with new settings |
| F7 | `AP CLOCK` | The clock in the beacons against the clock of the board | A router that restarted |
| F8 | `ADDRESS COUNT` | Number of different addresses | Visitors |
| F9 | `RSSI SHIFT` | Signal level of the access point | Somebody moved the board or the router |
| F10 | `BEACON RHYTHM` | Share of the beacon rhythm in the spectrum (FFT) | Interference |
| F11 | `PACKET RHYTHM` | Share of short bursts (Haar transform) | Large downloads |
| F12 | `SPECTRUM` | Flatness of the spectrum of the traffic | Large downloads |
| F13 | `NAV RESERVED` | Time for which frames reserve the channel | Heavy use |
| F14 | `AIRTIME` | Time that the frames occupy | Heavy use |
| F15 | `RETRIES` | Connection frames that were sent again | Interference, a weak signal |
| F16 | `HANDSHAKES` | Connections that start and are not completed | A wrong password |

## 4. Serial protocol

115,200 baud, 8N1, one command or message per line, lines end with a newline. On the DevKitC the lines RTS and DTR drive reset and BOOT, so set both to low before you open the port. The console uses only the commands below.

### Commands

| Command | Effect |
| --- | --- |
| `STATUS` | `@STATUS`, followed by `@NETWORK` when a network is chosen |
| `DEVICE` | `@DEVICE` |
| `TASKS` | One `@TASK` line per task |
| `SCAN` | One `@AP` line per access point, then `@SCAN`. The board does not monitor during these four seconds |
| `PROTECT:n:name` | Learns the strongest access point with this name for n minutes, 1 to 1440 |
| `LEARN`, `LEARN:n` | Learns the present network again, for 5 or n minutes. Without a network it takes the strongest one |
| `TELEM:1`, `TELEM:0` | Switches the `@LIVE` lines on and off. They are off after a start |
| `TIME:n` | Sets the clock to n seconds since 1970 (UTC) |
| `MUTE:1`, `MUTE:0` | Buzzer off, buzzer on |
| `WAKE` | Switches the display on |
| `LOG:STATUS` | `LOG_STATUS` |
| `LOG:READ:n` | Alarm number n as `LOG_RECORD`. 0 means the newest |

Unknown commands, numbers out of range and lines longer than 63 characters are ignored without an answer. So is a second `LEARN` or `PROTECT` while the board still looks for the network of the first.

### Messages

Fields are separated by commas. A network name is always the last field and may contain commas.

| Message | Fields |
| --- | --- |
| `@STATUS` | `EWIDS-16`, display ready, display on, buzzer ready, state (`monitoring`, `learning`, `no signal`, `no model`), learned in percent, threshold, channel, 100 (the value at which learning is complete), muted, version |
| `@NETWORK` | channel, signal in dBm, name. Also sent when learning starts |
| `@AP` | channel, signal in dBm, security, name. Security: 0 open, 1 WEP, 2 WPA, 3 WPA2, 4 WPA and WPA2, 5 WPA2 Enterprise, 6 WPA3, 7 WPA2 and WPA3, others as in `wifi_auth_mode_t` of ESP-IDF |
| `@SCAN` | number of `@AP` lines before it |
| `@LEARNED` | success, windows with frames, computing time in µs, threshold, stored in flash, windows kept, of these used, access points of this name |
| `@LIVE` | one line per window, see below |
| `@TASK` | name, core (2147483647 for any), priority, share of the CPU time since the start in percent, smallest free stack in bytes |
| `@DEVICE:` | JSON: `chip`, `revision`, `cores`, `mhz`, `flash_kb`, `ram_total`, `ram_free`, `ram_min`, `uptime_ms`, `temperature` (°C or `null`), `cpu` (load of both cores in percent since the previous request), `idf`, `version`, `build` |
| `@EWIDS_EVT:` | JSON of the alarm log, see below |

`@LIVE` has 34 fields: 1 number of the window, 2 channel, 3 frames received from all networks since the line before, 4 frames of the network, 5 frames lost in the queue since the start, 6 CPU cycles of the receiver, 7 of the features, 8 of the score, 9 free RAM in bytes, 10 smallest free RAM since the start, 11 display ready, 12 display on, 13 chip temperature, 14 learning, 15 score, 16 score above the threshold, 17 cause (0 for F1 to 15 for F16), 18 evidence from 0 to 1, where 1 means that the alarm is on, 19 to 34 the features F1 to F16. Score and features are zero while learning and in a window without frames.

| `evt` in `@EWIDS_EVT:` | Other keys |
| --- | --- |
| `LOG_STATUS` | `writable`, `slots`, `newest` (number of the newest alarm), `open` (an alarm is being recorded), `dropped` (windows that did not reach the log), `errors`, `quiet_ms`, `boot` (random number of this start), `now_ms` (time since the start) |
| `LOG_RECORD` | `id`, `state` (`open`, `closed`, or `incomplete` after a power failure), `boot`, `time` (start in seconds since 1970, 0 when unknown), `first_ms` (start since the board was switched on), `ch`, `cause`, `score`. Unless incomplete also `last_ms`, `hits` (abnormal windows), `bursts` (groups of them), `peak`, `channels` and `causes` (one bit each), `dropped_total` |
| `LOG_MISSING` | none. There is no such record |
| `LOG_BUSY` | none. Ask again |
| `LOG_UNAVAILABLE` | none. The log could not be opened |

Alarms that follow each other within 10 s share one record.

Lines that begin with `[EWIDS]` or `[OLED]` are meant for people: `Learning for n minutes. Use the network as usual.`, `Network not found`, `Not enough memory to learn`, the state of the display and faults of the flash. All other lines come from ESP-IDF.

`python tools/read_alerts.py --port PORT --limit 20` prints the newest alarms, one JSON object per line.

The measurement builds of section 6 add `@RAW`, `@DONE` and `@END` for a replay, and `@F` (a frame record in Base64) and `@C` (channel, frames received, frames lost) for a recording. The recorder understands `CHANNEL:n`.

## 5. Reproduce the experiments

Python 3.10 or later. The reference run used 3.12 with the versions in [`constraints.txt`](../constraints.txt). Leave out `-c constraints.txt` on another version. The C checks need gcc.

```sh
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch -c constraints.txt --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]" -c constraints.txt
make check                                        # C tests, lint, Python tests
```

Get the CSV files of AWID3 as described in [data/README.md](../data/README.md). Run everything from the root of the repository. One BLAS thread keeps the times comparable:

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

| Command | What it does |
| --- | --- |
| `ewids-extract CSV_ROOT --jobs 5` | Turns the CSV files into windows and frame records in `data` |
| `python tools/make_factory.py` | Learns the factory knowledge and writes it for Python and for the firmware |
| `ewids-benchmark --workers 6` | Compares the twelve detectors |
| `python tools/verify_benchmark.py` | Computes every decision and measure again from the saved scores |
| `python tools/settings.py` | Other settings, and rules without a model |
| `python tools/learning_time.py --workers 6` | Learning for half a minute to 25 minutes |
| `python tools/disturbed_learning.py --workers 6` | Attack windows in the learning time |
| `python tools/explain_alarms.py` | Content of the false positives |
| `python tools/home_test.py RECORDING` | False alarms and inserted events on a recording of your own, see section 6 |
| `python tools/verify_features.py` | C code against Python on all windows |
| `python tools/verify_parser.py` | C parser against scapy |
| `python tools/describe_data.py CSV_ROOT` | Frame types, missing fields, damaged files, and frames per second before and after every attack |
| `python tools/verify_dsp.py` | FFT and Haar transform against NumPy. `tools/check_dsp.m` does the same in MATLAB |

`ewids-benchmark` is the command of the module `ewids.benchmark`, and `ewids-extract` that of `ewids.capture`. `ewids-benchmark --times-only` measures the times again and needs a computer that does nothing else.

## 6. Measure on a board

**Function test.** It sends commands to the normal firmware, presses BOOT through the DTR line and restarts the board. It takes two minutes or longer and replaces the learned model.

```sh
python tools/check_board.py results/device/function.csv --port PORT
```

**Live recording.** The name of the network is not written to the log.

```sh
python tools/record_device.py results/device/field.log --port PORT --network NAME --learn 5 --monitor 30 --seconds 3000
python tools/device_results.py results/device/field.log
```

Live traffic has no labels. Report windows, windows above the threshold and alarms, not an error rate.

**Replay.** This build replays AWID3 frames from flash with the radio off. It needs 16 MB of flash.

```sh
python tools/make_replay.py CSV_ROOT --output build/replay
cd firmware
idf.py -B build/replay -D SDKCONFIG=build/replay/sdkconfig \
       -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.replay" -p PORT flash
python -m esptool --chip esp32s3 -p PORT write_flash 0x400000 ../build/replay/replay.bin
cd ..
python tools/record_device.py results/device/replay.log --port PORT --baud 921600 --until @END --reset
python tools/device_results.py results/device/replay.log --expected build/replay/expected.npz
```

**Recorder.** This build sends a record of every frame on one channel to the computer. The file holds hashes of the addresses and names of all networks in reach. Treat it as private and record only where you are allowed to.

```sh
cd firmware
idf.py -B build/capture -D SDKCONFIG=build/capture/sdkconfig \
       -D "SDKCONFIG_DEFAULTS=sdkconfig.defaults;sdkconfig.capture" -p PORT flash
cd ..
python tools/record_frames.py home.bin --port PORT --channel 11 --minutes 60
python tools/home_test.py home.bin
```
