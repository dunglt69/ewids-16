# Evaluation

The [protocol](../results/robustness/PROTOCOL.md) registers every experiment and lists the later changes with their reasons. The present design is run 5. All numbers on this page come from the files in [`results`](../results).

Read this first:

- AWID3 was known during the development, so its test part is not blind. The ranking describes these five recordings.
- The hour recorded at home was used to choose the alarm rule and the definitions of F2, F3, F4, F5 and F15. It is development data.
- The events at home are frames that a program inserted into the recording. No attack was transmitted. There is no detection rate on air.

## 1. Comparison on AWID3

### Data

Five recordings of [AWID3](https://icsdweb.aegean.gr/awid/awid3), 11.2 million frames, cut into 13,286 windows of 250 ms. They were made on one laboratory network in the 5 GHz band.

| Recording | Files | Frames | Frames labelled attack | Test windows |
| --- | ---: | ---: | ---: | ---: |
| Deauth | 33 | 1,626,469 | 38,942 | 1,210 |
| Disassoc | 41 | 2,013,716 | 75,131 | 1,215 |
| (Re)Assoc | 37 | 1,843,938 | 5,502 | 1,234 |
| Rogue AP | 40 | 1,973,185 | 1,310 | 1,215 |
| Evil Twin | 76 | 3,778,706 | 104,827 | 2,412 |

As on the device, only frames that carry the address or the name of the access point are used, 62% of all frames. Most of the others are acknowledgements, which name no sender. The first 300 s of each recording (1,200 windows, all normal) are for learning, the rest is for testing. A window is an attack when at least one frame in it carries an attack label. Only 11.4 minutes of the test part are normal.

### Method

- All detectors receive the same 16 features. The usual values for the steady ratios come from the learning windows of the recording.
- The threshold of every detector is the 99.5% quantile of its own learning scores.
- EWIDS-16 also has factory knowledge: the covariance of normal traffic and a lower limit for the threshold. In every test it comes from the first 300 s of the four other recordings. No attack window is used for it.
- The other detectors keep the settings of their papers or of scikit-learn ([`detectors.py`](../python/ewids/detectors.py)). Neural networks train for at most 100 epochs. Random detectors run with ten seeds.
- Macro-F1 is computed for each recording and averaged with equal weight. The alarm rule is not applied here, every window counts.

### Result

| Detector | Macro-F1 (%) | FPR (%) | Recall (%) | ROC-AUC (%) | PR-AUC (%) | Operations | State (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EWIDS-16** | 97.10 | 6.49 | 99.83 | 97.47 | 97.98 | 272 | 2,304 |
| kNN | 97.08 | 6.53 | 99.83 | 98.15 | 98.74 | 19,200 | 153,856 |
| PCA | 96.94 | 6.63 | 99.66 | 98.31 | 98.83 | 272 | 1,408 |
| Autoencoder | 96.87 ± 0.12 | 6.98 | 99.79 | 98.18 | 98.68 | 784 | 3,552 |
| LOF | 96.86 | 6.57 | 99.49 | 98.54 | 98.98 | 19,200 | 173,056 |
| Gaussian mixture | 96.82 ± 0.06 | 7.13 | 99.82 | 98.11 | 98.50 | 96 | 1,048 |
| One-class SVM | 96.55 | 7.81 | 99.83 | 98.41 | 99.37 | 1,411 | 11,560 |
| LSTM autoencoder | 96.42 ± 0.01 | 8.51 | 99.97 | 97.78 | 98.43 | 11,776 | 6,464 |
| Deep SVDD | 95.78 ± 1.53 | 7.59 | 98.38 | 98.01 | 98.28 | 392 | 1,824 |
| HBOS | 93.16 | 6.62 | 94.65 | 97.67 | 98.11 | 64 * | 2,944 |
| ECOD | 92.36 | 6.10 | 93.15 | 97.77 | 98.22 | 352 * | 153,856 |
| Isolation Forest | 76.82 ± 3.19 | 2.81 | 69.06 | 95.49 | 95.71 | 800 * | 389,182 |

Operations are the multiplications of one score, counted from the formula, without the scaling that all share. A star marks comparisons. State is what must be kept to score, in the 64-bit numbers of Python.

Difference of macro-F1 between EWIDS-16 and each other detector, in points, with a 95% interval from a paired bootstrap over blocks of 10 s:

| Detector | Difference | 95% interval |
| --- | ---: | ---: |
| kNN | +0.02 | +0.00 to +0.06 |
| PCA | +0.16 | +0.02 to +0.36 |
| Autoencoder | +0.23 | +0.16 to +0.32 |
| LOF | +0.23 | +0.10 to +0.44 |
| Gaussian mixture | +0.28 | +0.16 to +0.44 |
| One-class SVM | +0.55 | +0.17 to +1.22 |
| LSTM autoencoder | +0.68 | +0.33 to +1.21 |
| Deep SVDD | +1.31 | +0.83 to +2.02 |
| HBOS | +3.94 | +2.94 to +5.22 |
| ECOD | +4.73 | +3.53 to +6.12 |
| Isolation Forest | +20.28 | +18.08 to +22.89 |

The interval contains zero for kNN. It is positive for the other ten. The ROC-AUC and PR-AUC of EWIDS-16 are lower than those of kNN and several others. Its advantage lies in the threshold, the size and the learning, which the next sections show.

| EWIDS-16 | Macro-F1 (%) | FPR (%) | TN | FP | FN | TP | First detected window (s) | False alarms before the attack | Alarm after (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Deauth | 100.00 | 0.00 | 495 | 0 | 0 | 715 | 0.15 | 0 | 1.15 |
| Disassoc | 99.91 | 0.20 | 490 | 1 | 0 | 724 | 0.21 | 0 | 1.21 |
| (Re)Assoc | 100.00 | 0.00 | 512 | 0 | 0 | 722 | 0.19 | 0 | 1.19 |
| Rogue AP | 91.53 | 17.99 | 456 | 100 | 0 | 659 | 0.15 | 0 | 0.90 |
| Evil Twin | 94.04 | 14.26 | 583 | 97 | 15 | 1,717 | 0.12 | 1 | 0.12 |
| Mean or sum | 97.10 | 6.49 | 2,536 | 198 | 15 | 4,537 | 0.17 | 1 | 0.92 |

The last three columns count from the first attack label. With the alarm rule of the device the alarm comes 0.9 to 1.2 s after the first label. In the Evil Twin recording it was on already, because the access point of the attacker had been on air for 8 s before the first label.

### Other settings, and no model at all

| Method | Tried | Lowest and highest macro-F1 (%) |
| --- | --- | ---: |
| kNN | 5 to 160 neighbours | 96.98 to 97.08 |
| LOF | 10 to 160 neighbours | 91.17 to 97.05 |
| Gaussian mixture | 1 to 8 components | 96.46 to 97.05 |
| One-class SVM | ν from 0.005 to 0.1 | 93.78 to 96.93 |
| PCA | 4 to 14 components | 96.26 to 97.95 |
| **EWIDS-16** | nothing to choose | 97.10 |
| Rule without a model | any feature above its largest value while learning | 96.42 |
| Rule without a model | F1, F6 or F16 above its largest value while learning | 97.12 |

The order in the main table therefore depends on the settings, and on AWID3 a model is not needed. The three features of the last rule were picked after the five attacks were known. A model has one threshold for sixteen features and does not have to know which attack comes. AWID3 cannot show whether that pays off.

### Number formats

| Format | Model (bytes) | Macro-F1 (%) | Decisions that differ from FP32 | Matrix product (µs) | Score (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 1,156 | 97.10 | 0 | 9.68 | 34.5 |
| INT16 | 708 | 97.10 | 0 | 1.24 | 37.6 |
| INT8 | 452 | 97.10 | 0 | 0.89 | 33.0 |

The bytes hold matrix, centre, spread, quantization steps and threshold. The usual values of the network take another 56 bytes and are needed by every detector. The whole score takes about the same time in every format, because sixteen logarithms dominate it. INT8 was chosen for its size.

### The signal features alone

F9 to F12 alone reach 50.62% macro-F1. They find 80% of the Disassoc windows and few of the others. Without them EWIDS-16 reaches 97.10%, about the same as with them, because the tools behind AWID3 already give themselves away in the content of their frames. F9 to F12 are kept because the content of a frame is easier to copy than its signal level and timing.

## 2. How long must it learn?

[`learning_time.py`](../tools/learning_time.py) learns from the last part of the 300 s before the test.

| Detector | Macro-F1 (%), 0.5 min | 1 min | 2 min | 5 min | FPR (%), 0.5 min | 1 min | 2 min | 5 min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EWIDS-16** | 97.10 | 97.10 | 97.10 | 97.10 | 6.5 | 6.5 | 6.5 | 6.5 |
| kNN | 89.47 | 95.78 | 96.31 | 97.08 | 22.4 | 9.6 | 8.3 | 6.5 |
| PCA | 94.33 | 96.38 | 96.80 | 96.94 | 13.1 | 8.1 | 7.2 | 6.6 |
| Autoencoder | 87.41 | 95.49 | 96.49 | 96.96 | 26.4 | 10.2 | 7.9 | 6.7 |
| LOF | 88.97 | 95.64 | 96.18 | 96.86 | 23.2 | 9.9 | 8.6 | 6.6 |
| Gaussian mixture | 87.91 | 94.19 | 96.04 | 96.81 | 25.9 | 12.8 | 9.0 | 7.1 |
| One-class SVM | 64.37 | 82.42 | 89.82 | 96.55 | 66.8 | 36.9 | 22.8 | 7.8 |
| LSTM autoencoder | 75.91 | 92.27 | 95.06 | 96.41 | 46.8 | 17.9 | 11.6 | 8.5 |
| Deep SVDD | 81.21 | 92.03 | 93.15 | 94.70 | 37.7 | 17.7 | 10.5 | 7.7 |
| HBOS | 91.71 | 94.71 | 95.77 | 93.16 | 17.2 | 9.5 | 7.8 | 6.6 |
| ECOD | 88.89 | 94.22 | 94.81 | 92.36 | 14.2 | 8.1 | 7.3 | 6.1 |
| Isolation Forest | 66.81 | 70.04 | 74.42 | 76.62 | 7.5 | 4.7 | 2.8 | 2.9 |

EWIDS-16 hardly depends on the learning time, because the factory knowledge carries it. That knowledge comes from other recordings of the same laboratory, which is easier than a foreign network.

The second table learns from one to five recordings together, 300 s from each, and tests on all five. It shows the mean macro-F1 (%) over all combinations. EWIDS-16 builds its factory knowledge from the same learning windows here and gets nothing else.

| Detector | 5 min | 10 min | 15 min | 20 min | 25 min |
| --- | ---: | ---: | ---: | ---: | ---: |
| **EWIDS-16** | 97.11 | 97.05 | 97.10 | 97.10 | 97.10 |
| kNN | 97.08 | 97.08 | 97.05 | 97.03 | 97.03 |
| PCA | 96.64 | 96.79 | 96.88 | 96.88 | 96.88 |
| Autoencoder | 96.69 | 96.65 | 96.75 | 96.77 | 96.76 |
| LOF | 96.92 | 94.91 | 96.64 | 95.38 | 76.35 |
| Gaussian mixture | 96.57 | 96.67 | 96.77 | 96.76 | 96.80 |
| One-class SVM | 96.19 | 96.77 | 96.85 | 96.89 | 96.90 |
| LSTM autoencoder | 96.38 | 96.42 | 96.42 | 96.41 | 96.39 |
| Deep SVDD | 94.80 | 95.25 | 95.16 | 94.51 | 95.53 |
| HBOS | 93.86 | 94.18 | 93.97 | 93.82 | 93.17 |
| ECOD | 91.04 | 91.19 | 91.61 | 91.69 | 92.01 |
| Isolation Forest | 75.60 | 75.62 | 75.46 | 75.77 | 78.12 |

In both tables random detectors run with three seeds.

## 3. An attack while learning

[`disturbed_learning.py`](../tools/disturbed_learning.py) replaces a share of the learning windows with attack windows of the same recording. These windows are not tested again. Mean macro-F1 (%) over five recordings and three draws, attack windows scattered over the learning time:

| Detector | 1% | 2% | 5% | 10% | 20% | 30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EWIDS-16** | 97.1 | 97.1 | 97.0 | 96.9 | 96.7 | 96.3 |
| kNN | 63.4 | 45.1 | 37.1 | 34.2 | 34.1 | 35.8 |
| PCA | 68.5 | 51.1 | 37.7 | 35.3 | 34.7 | 36.4 |
| Autoencoder | 69.1 | 52.0 | 40.2 | 35.1 | 35.6 | 36.5 |
| LOF | 50.7 | 34.4 | 31.0 | 30.2 | 31.9 | 35.0 |
| Gaussian mixture | 71.9 | 54.3 | 36.8 | 33.0 | 33.1 | 34.7 |
| One-class SVM | 79.8 | 70.3 | 54.6 | 46.8 | 39.6 | 39.2 |
| LSTM autoencoder | 88.7 | 92.5 | 80.1 | 72.4 | 47.9 | 42.3 |
| Deep SVDD | 44.3 | 36.9 | 31.2 | 30.1 | 33.0 | 35.1 |
| HBOS | 72.1 | 55.2 | 41.9 | 36.8 | 36.4 | 37.0 |
| ECOD | 70.8 | 53.9 | 40.6 | 36.1 | 35.9 | 36.7 |
| Isolation Forest | 60.9 | 45.7 | 37.6 | 34.5 | 34.4 | 36.2 |

Attack windows as one stretch:

| Detector | 1% | 2% | 5% | 10% | 20% | 30% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EWIDS-16** | 97.1 | 97.1 | 97.0 | 96.9 | 96.7 | 96.3 |
| kNN | 64.0 | 60.9 | 54.2 | 49.6 | 52.9 | 51.7 |
| PCA | 79.0 | 68.7 | 60.5 | 51.9 | 54.3 | 52.5 |
| Autoencoder | 80.5 | 71.9 | 60.4 | 53.9 | 54.9 | 53.9 |
| LOF | 53.6 | 45.9 | 41.1 | 41.8 | 48.4 | 46.5 |
| Gaussian mixture | 78.6 | 66.7 | 56.7 | 55.2 | 53.0 | 49.3 |
| One-class SVM | 87.8 | 79.5 | 69.3 | 62.1 | 58.5 | 58.3 |
| LSTM autoencoder | 80.3 | 73.5 | 66.6 | 59.7 | 59.4 | 56.8 |
| Deep SVDD | 57.9 | 52.2 | 50.3 | 44.5 | 47.4 | 45.8 |
| HBOS | 72.1 | 65.4 | 57.2 | 52.0 | 50.6 | 47.6 |
| ECOD | 67.9 | 58.7 | 53.6 | 49.1 | 49.1 | 46.9 |
| Isolation Forest | 54.0 | 49.6 | 46.7 | 42.4 | 42.8 | 43.3 |

EWIDS-16 stays at 96.3% or more, because it leaves out windows that the factory knowledge calls impossible. The other detectors have no such step, so this compares a method with a cleaning step to methods without one.

The experiment exchanges windows and leaves the list of known access points alone. On the device a copy of the network that is on air while learning enters this list and is not noticed later.

## 4. Where the false positives come from

EWIDS-16 flags 198 of 2,734 normal test windows. [`explain_alarms.py`](../tools/explain_alarms.py) looks at the frames inside them.

| Content of the window | Windows |
| --- | ---: |
| Beacons under the name of the network that do not match its access point | 97 |
| Deauthentication or disassociation frames, labelled normal | 99 |
| Neither | 2 |

In the Evil Twin recording the access point of the attacker is on air from 427.3 s, 8 s before the first attack label. In the Rogue AP recording all 62,493 deauthentication and disassociation frames are labelled normal. The remaining 2 windows are 0.1% of the 2,538 normal windows without a trace of the attacker. This analysis was made after the results were known. It explains the numbers above and does not replace them.

## 5. One hour at home

AWID3 is a busy network, with 527 frames of the network per window on average. A home network is mostly silent. A board recorded every frame on one channel for 62 minutes. Two networks were heard all the time, one at −16 dBm with 10 frames per window and one at −84 dBm with 1.8. Nobody attacked them as far as we know, so every alarm counts as false.

### False alarms

[`home_test.py`](../tools/home_test.py) learns each network for 1, 5, 10 and 15 minutes, starting at every fifth minute, and watches the rest of the hour. All detectors use the alarm rule of the device. For the others every window above the threshold counts one full point, because their scores have other units.

| Detector | Windows above the threshold (%), 1 min | 5 min | 10 min | 15 min | False alarms per hour, 1 min | 5 min | 10 min | 15 min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **EWIDS-16** | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.0 | 0.0 | 0.0 |
| kNN | 4.08 | 1.77 | 1.25 | 1.17 | 24.1 | 8.4 | 3.4 | 3.2 |
| PCA | 2.96 | 1.74 | 1.48 | 1.42 | 20.9 | 7.9 | 4.8 | 4.8 |
| Autoencoder | 2.58 | 1.56 | 1.60 | 1.53 | 13.5 | 5.1 | 6.0 | 5.1 |
| LOF | 2.85 | 1.44 | 1.25 | 1.21 | 14.7 | 4.6 | 3.1 | 3.0 |
| Gaussian mixture | 3.77 | 1.63 | 1.45 | 1.29 | 30.8 | 6.1 | 5.0 | 4.7 |
| One-class SVM | 22.50 | 3.01 | 1.86 | 1.51 | 175.2 | 19.4 | 8.4 | 5.2 |
| LSTM autoencoder | 10.41 | 2.09 | 1.46 | 1.29 | 77.8 | 18.7 | 11.5 | 9.8 |
| Deep SVDD | 5.49 | 2.27 | 1.68 | 1.51 | 36.0 | 13.0 | 5.7 | 5.2 |
| HBOS | 2.55 | 0.91 | 0.72 | 0.71 | 19.0 | 4.0 | 3.4 | 3.6 |
| ECOD | 2.50 | 0.99 | 0.81 | 0.73 | 20.0 | 4.1 | 3.5 | 3.3 |
| Isolation Forest | 1.24 | 0.64 | 0.54 | 0.53 | 6.1 | 2.9 | 2.2 | 2.5 |
| EWIDS-16, design before run 5 | 2.98 | 1.60 | 1.39 | 1.35 | 12.5 | 5.1 | 4.0 | 4.4 |

Three limits belong to this table. The starting points overlap, so 12 starts per network are not 12 independent hours. The number of evidence points was chosen on this hour. The recording holds one channel, and no access point is learned in this test, so F6 is always zero and the visits to other channels are not part of it.

### Learning while nobody uses the network

A detector should not take the first video of the evening for an attack because it learned in a quiet hour. Two tests measure this. Neither contains an attack.

[`usage_test.py`](../tools/usage_test.py) takes the first 300 s of every AWID3 recording at four levels of use: all management frames, and 0, 1, 10 or 100% of the control and data frames. Every detector learns at one level and watches at another. [`home_test.py`](../tools/home_test.py) removes the control and data frames, or everything but the beacons, from five minutes of learning at home and leaves the rest of the hour as it was.

| Detector | AWID3, learned at 0%, watched at 100%: above (%) | Alarms per hour | Home, learned without use: above (%) | Alarms per hour | Home, learned from beacons only: above (%) | Alarms per hour |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **EWIDS-16** | 1.7 | 0 | 0.0 | 0 | 0.0 | 0 |
| kNN | 36.6 | 48 | 11.1 | 108 | 34.1 | 80 |
| PCA | 45.0 | 91 | 18.4 | 94 | 36.7 | 91 |
| Autoencoder | 45.4 | 89 | 16.7 | 113 | 37.9 | 96 |
| LOF | 36.9 | 60 | 5.2 | 58 | 33.9 | 76 |
| Gaussian mixture | 51.1 | 94 | 15.4 | 119 | 40.4 | 102 |
| One-class SVM | 51.2 | 103 | 23.0 | 105 | 37.5 | 89 |
| LSTM autoencoder | 37.1 | 72 | 34.6 | 106 | 47.4 | 52 |
| Deep SVDD | 36.1 | 53 | 10.3 | 104 | 30.8 | 106 |
| HBOS | 26.2 | 74 | 7.6 | 76 | 27.6 | 117 |
| ECOD | 12.5 | 67 | 7.8 | 86 | 31.3 | 99 |
| Isolation Forest | 2.4 | 22 | 6.4 | 72 | 1.7 | 10 |

Over all sixteen pairs of levels EWIDS-16 raised 4 alarms, one in each of 4 pairs. All of them are the same moment of the Evil Twin recording, watched at 10%: six disassociations and four reassociations within four seconds. The first definitions of F2, F3, F4, F5 and F15 depended on the use of the network. With them 18.8% of the windows at home were above the threshold after learning without use, and 101 alarms came per hour. The protocol lists the steps between the two.

### Inserted events

The next test learns the weak network for five minutes and then inserts one event at a time. The copy consists of real frames of the strong access point under the name of the weak one. The other frames are written after the standard.

| Event | Windows above the threshold | Most evidence (alarm at 5) | Alarm after (s) | Alarm ends after the event (s) |
| --- | ---: | ---: | ---: | ---: |
| Nothing | 0 | 0.0 | none | none |
| A telephone joins | 1 | 1.0 | none | none |
| A telephone leaves | 1 | 1.0 | none | none |
| One wrong password | 5 | 2.6 | none | none |
| Wrong password every 6 s, 10 times | 50 | 5.0 | 10.25 | 2.15 |
| A telephone joins and leaves every 10 s, 9 times | 18 | 5.0 | 35.25 | 9.00 |
| Deauthentication, 100 per second for 30 s | 120 | 5.0 | 1.25 | 2.01 |
| Deauthentication, 1 per second for 60 s | 60 | 5.0 | 5.25 | 2.25 |
| Deauthentication, 5 frames every 5 s, 18 times | 18 | 5.0 | 35.25 | 8.99 |
| Copy of the network on the same channel for 60 s | 240 | 5.0 | 1.25 | 2.07 |

Ordinary events stay below the alarm. One wrong password gives 2.6 points. An attack that sends a few frames every five seconds is found after about half a minute, and its alarm ends later, because the rule waits for twice the usual pause.

The same events after a disturbance during the learning time. The table shows after how many seconds the alarm came:

| Event | Quiet | Deauthentication, 90 s | Deauthentication, 1 per second | Joins and leaves | Wrong passwords |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wrong password every 6 s, 10 times | 10.25 | 16.25 | 12.25 | 52.25 | 52.25 |
| A telephone joins and leaves every 10 s, 9 times | 35.25 | 40.25 | 35.25 | none | none |
| Deauthentication, 100 per second for 30 s | 1.25 | 1.25 | 1.25 | 1.25 | 1.25 |
| Deauthentication, 1 per second for 60 s | 5.25 | 5.25 | 5.25 | 5.25 | 5.25 |
| Deauthentication, 5 frames every 5 s, 18 times | 35.25 | 35.25 | 35.25 | 35.25 | 35.25 |
| Copy of the network on the same channel for 60 s | 1.25 | 1.25 | 1.25 | 1.25 | 1.25 |

Share of the learning windows that were left out:

| Disturbance while learning | Left out |
| --- | ---: |
| Quiet | 0.0% |
| Deauthentication for 90 s | 31.2% |
| Deauthentication, 1 per second for 60 s | 5.3% |
| A telephone joins and leaves, 20 times | 1.7% |
| Wrong password, 20 times | 1.8% |

Floods are left out and do not hide a later attack. Joins, departures and wrong passwords that go on all the time while the board learns are only partly left out. Afterwards a telephone that joins and leaves every ten seconds raises no alarm, and guessing passwords is noticed later.

## 6. Live on the board

| | Firmware | Monitoring | Windows above the threshold | Alarms | Per hour (95% interval) |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | every network, three channels | 2.0 h | 16.84% | 140 | 68.4 (57.6 to 80.8) |
| 2 | the same with corrections | 2.4 h | 4.17% | 34 | 14.3 (9.9 to 20.0) |
| 3 | one network, one channel (run 4) | 10 min | 0.17% | 0 | 0.0 (up to 18) |
| 4 | the same | 60 min | 0.50% | 0 | 0.0 (up to 3.0) |
| 5 | run 5 with the first definitions of the features | 20 min | 0.00% | 0 | 0.0 (up to 9) |
| 6 | the same, somebody uses the network after the learning | 30 min | 2.03% | 2 | 4.0 (0.5 to 14.4) |
| 7 | the present design, planned use of the network | 30 min | 0.99% | 0 | 0.0 (up to 6.0) |

All recordings were made in the same flat without a known attack. They hold the traffic of private networks and are therefore not part of this repository, only the summary is. Recordings 1 to 6 belong to earlier designs. The first two versions listened to every network around, so every new neighbour was an anomaly. Recordings 3 and 4 used a rule of three windows out of four. By hand the same design raised many false alarms on weak networks, which led to run 5. In recordings 5 and 6 the board learned while nobody used the network. In recording 5 it stayed quiet and nothing happened. In recording 6 somebody used the network afterwards, and two false alarms followed. The features that caused them were defined anew. In recording 7 a computer used the network through Wi-Fi in the second half, see the second table. Three earlier attempts had gone through a network cable, so the board could not hear them. Most windows above the threshold belong to the web pages, where F13 was furthest from normal. The evidence came close to the alarm level, so a longer stretch of heavy use could raise a false alarm. The earlier recordings are kept in `results/device/earlier`.

The final firmware learned the network of the flat for five minutes and raised no alarm in the 30 minutes that followed. 71 of 7,201 windows were above the threshold, the evidence reached 4.3 of 5, and the queue dropped 0 frames. This is too short for a rate: the 95% interval is up to 6.0 per hour.

| Use of the network during recording 7 | From minute | For (s) | Data (MB) | Frames per window | Most frames | Windows above |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| download at full speed | 23.2 | 22 | 10 | 151.8 | 275 | 0 |
| steady download, 2 Mbit/s | 24.6 | 90 | 23 | 54.0 | 285 | 0 |
| web pages, 1 MB every 6 s | 26.5 | 96 | 12 | 129.6 | 416 | 68 |

## 7. The firmware computes the same thing

| Check | Outcome |
| --- | --- |
| C code against Python, all 13,286 windows | No feature differs by more than 10⁻³. The largest difference is 1.3 × 10⁻⁴ |
| Learning in C against Python, five recordings | The same decision on every test window |
| Parser against scapy, 6,800 frames | 36,400 values, no difference |
| FFT and Haar in C against NumPy | Errors of 3.6 × 10⁻⁷ (relative) and 3.0 × 10⁻⁸ |
| Replay on the board | 200 windows, 198,767 frames: largest difference of a feature 1.2 × 10⁻⁴, every decision equal |
| Function test of the board | 19 of 19 cases passed |

These checks compare two implementations by the same authors. They cannot show an error that both contain. The handling of frames from other channels exists only in C and has a unit test.

## 8. Time on the board

| Step, 200 replayed windows | Median (µs) | 95% (µs) | Maximum (µs) |
| --- | ---: | ---: | ---: |
| Parse the headers of all frames | 887 | 2,842 | 3,853 |
| Update the counters with the frames of the network | 883 | 2,566 | 3,541 |
| Close the window: FFT, Haar, 16 features | 388 | 394 | 454 |
| INT8 score | 33.0 | 75.2 | 84.8 |
| Total | 2,163 | 5,748 | 7,804 |

The time grows with the number of frames. The busiest window holds 2,134 frames of the network. The computation of a model from 600 windows takes 0.24 s.

## 9. Limits

- AWID3 is one laboratory network, with five attack types and one learning period per recording. Its CSV files hold dissected fields, so replayed frames contain zeros where the CSV has nothing.
- The factory knowledge comes from this laboratory. How well it fits other networks was tried on two networks at home.
- Neighbouring windows are similar. The block bootstrap covers part of this.
- The radio has one antenna and receives 802.11 b/g/n. Data frames of newer standards or with several streams are not decoded. Beacons and most management frames are.
- A weak signal costs detections, because the frames of the attack are lost as well.
- The board leaves its channel for 102.4 ms after every 0.75 s, about 12% of the time.
- Power consumption was not measured.
