# EWIDS-16

EWIDS-16 is a passive Wi-Fi anomaly monitor for one 2.4 GHz network. It runs on an ESP32-S3 board and only receives. You open one HTML file in Chrome or Edge, connect the board over USB, choose your network and let the board learn its normal traffic for a few minutes. From then on the board shows when something unusual began, how long it lasted and what was seen. No installation, server, account or Internet connection is needed, and after the setup the board runs from any USB supply.

![Overview: monitoring and learning on the device](docs/images/system.png)

> [!IMPORTANT]
> **Do not use the detection results published with v1.0.0 to v1.0.3.** They are inaccurate because of the data processing: 167 of the 227 CSV files had been damaged by a spreadsheet program, and the firmware computed several features differently from the Python code. Every experiment was repeated for version 2. See the [changelog](CHANGELOG.md).

## What it can and cannot do

| It can | It cannot |
| --- | --- |
| Notice deauthentication floods, repeated join and leave, repeated failed logins, and a copy of your network, also on another 2.4 GHz channel | Stop an attack, find the attacker or prove that there was one |
| Learn a network on the chip, without a computer and without attack samples | Hear the 5 GHz and 6 GHz bands |
| Keep working when somebody floods the network while it learns | Recognise a copy of the network that was already on air while it learned. The copy is then taken for a second access point of yours |
| Record the start, the duration and the cause of 28,672 alarms in flash | Look inside encrypted traffic. A successful login with a stolen password looks normal |

## Quick start

You need an ESP32-S3 board with at least 4 MB of flash and [ESP-IDF 5.4](docs/GUIDE.md#1-build-and-flash). A display, a buzzer and an RGB LED are optional ([wiring](docs/HARDWARE.md)).

```sh
git clone https://github.com/dunglt69/ewids-16
cd ewids-16/firmware
idf.py set-target esp32s3
idf.py -p PORT flash
```

1. Open [`web/index.html`](web/index.html) in Chrome or Edge on a computer. Press **Connect** and choose the port of the board.
2. On the page **Network**, press **Scan**, choose your network and a learning time, and press **Protect**.
3. Use the network as usual until learning is finished. Five minutes are enough to start, 15 minutes are better.

![The console during an alarm](docs/images/console.png)

*The console with simulated data.* The [guide](docs/GUIDE.md) explains the console, the lights on the board, the serial protocol and every experiment.

## Results

**AWID3.** Five recordings of a laboratory network, 7,286 test windows of 250 ms. Every detector learns from the first 300 s of a recording and is tested on the rest, with the same 16 features and the same rule for the threshold. Six of the twelve detectors:

| Detector | Macro-F1 (%) | False positives (%) | Recall (%) | Multiplications per window | State (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **EWIDS-16** | **97.10** | 6.49 | 99.83 | 272 | 2,304 |
| kNN | 97.08 | 6.53 | 99.83 | 19,200 | 153,856 |
| PCA | 96.94 | 6.63 | 99.66 | 272 | 1,408 |
| Autoencoder | 96.87 ± 0.12 | 6.98 | 99.79 | 784 | 3,552 |
| LOF | 96.86 | 6.57 | 99.49 | 19,200 | 173,056 |
| Gaussian mixture | 96.82 ± 0.06 | 7.13 | 99.82 | 96 | 1,048 |

EWIDS-16 is not significantly more accurate than kNN. The 95% interval of the difference is +0.00 to +0.06 points. PCA with 14 components reaches 97.95%, and a rule with three features reaches 97.12%. EWIDS-16 has other advantages:

- **Size.** The INT8 model on the board has 452 bytes, plus 56 bytes for the usual values of the network.
- **Short learning.** After half a minute of learning EWIDS-16 raises a false positive in 6.5% of the windows, kNN in 22.4%.
- **Attack while learning.** When 10% of the learning windows are attack windows, EWIDS-16 keeps 96.9% macro-F1. The best of the other detectors, which have no cleaning step, reaches 72.4% when these windows are scattered and 62.1% when they come as one stretch.

**At home.** One hour of traffic of two networks, recorded without any attack. The recordings and logs of these private networks are not published. EWIDS-16 raised no false alarm after 1, 5, 10 or 15 minutes of learning, and none when it had learned while nobody used the network. The eleven other detectors raised 2 to 175 per hour, the design before 4 to 13. This hour was used to choose the alarm rule and the definitions of some features, so it is development data. The final firmware learned the network of the flat for five minutes and raised no alarm in the 30 minutes that followed.

**On the board.** A window takes 2.2 ms in the median and 7.8 ms at most, out of 250 ms. Learning takes 0.24 s of computing after the learning time. On replayed AWID3 frames every decision equals the Python reference.

Detection was measured on recordings and on simulated events. No attack was transmitted, so there is no detection rate on air. All tables, their conditions and their limits are in the [evaluation](docs/EVALUATION.md).

## How it works

1. **Receive.** The board listens on the channel of your network and keeps the frames that carry the address or the name of the network. Addresses are hashed. After every 0.75 s it leaves for one beacon interval (102.4 ms) and listens for the name of your network on another channel. A round over all channels takes about 10 s.
2. **Features.** Every window of 250 ms becomes 16 numbers: beacons, connection frames and open data (F1 to F4), signs of a second sender (F5 to F8), signal level and rhythm (F9 to F12, with IIR filters, FFT and Haar transform), use of the channel and handshakes (F13 to F16). To every ratio, 8 imaginary frames with the usual value of the network are added, so that one odd frame in a quiet window weighs little. The features that compare frame types look at beacons and at the frames that start or end a connection. How much you use the network does not move them.
3. **Score.** The score is ln(1 + d²), where d is the Mahalanobis distance from the normal traffic, computed with an INT8 whitening matrix and the vector instructions of the ESP32-S3.
4. **Learning.** The covariance of normal traffic is known from the attack-free part of AWID3 and counts as much as 600 learning windows. Windows that this knowledge calls impossible are left out, so a flood while learning does not become normal. The threshold is the 99.5% quantile of the learning scores, but at least 4.65.
5. **Alarm.** An abnormal window adds its excess over the threshold to the evidence, at most 1. A quiet window takes 0.02 away. The alarm starts at evidence 5, so after 1.25 s of clearly abnormal traffic at the earliest. It ends when the network has been quiet for at least 2 s.

A copy on another channel is found when the round reaches its channel, so such an alarm can take about 11 s, and it ends about 5 s after the copy is gone.

## Repository

| Path | Content |
| --- | --- |
| [`firmware/components/ewids_core`](firmware/components/ewids_core) | Parser, features, learning, score and alarm in plain C, also compiled and tested on a computer |
| [`firmware/main`](firmware/main) | Receiver, monitor task, display, LED, buzzer, alarm log, serial console |
| [`web`](web) | The console, one HTML file without dependencies |
| [`python/ewids`](python/ewids) | Reference implementation, AWID3 reader, twelve detectors, benchmark |
| [`tools`](tools) | Experiments, checks of C against Python, recording and function test of a board |
| [`results`](results) | The tables behind every number, and the [protocol](results/robustness/PROTOCOL.md) of the experiments |
| [`hardware`](hardware) | KiCad schematic and parts list |

## License and citation

The code is under the [Apache License 2.0](LICENSE). Cite it with [CITATION.cff](CITATION.cff). AWID3 belongs to its authors and is not included. Read [Security and privacy](SECURITY.md) before you use the board. The methods and their authors are listed in the [sources](docs/REFERENCES.md).
