# Experiment protocol

Each section was written before the run it describes. Results are reported whichever way they turn out.

## Run 5. Noise and disturbed learning (registered 23 December in the evening, before the final scores)

### Why

On the evening of 23 December the device was tried by hand on two weak networks, with learning times of 1, 5 and 15 minutes. Three things went wrong.

1. **False alarms.** The log of the board held 34 alerts. More than twenty of them had scores just above the threshold.
2. **Ordinary events.** A telephone that joined the network, or a password that was typed wrongly once, raised an alert.
3. **Disturbed learning.** After a learning time in which a telephone joined and left again and again, the device no longer noticed this. An attack during the learning time would have the same effect.

The causes were found in recordings of the raw frame records of the same channel. A window of a weak network holds one to five frames, so one retried frame already makes a retry share of 20 to 100%. The spread and the threshold were estimated from a few minutes of such windows, so the threshold lay next to the noise. And three windows out of four are reached by any event that lasts one second.

### Design

1. *Steady ratios.* Eight imaginary frames with the usual value of the network are added to every ratio (F2, F3, F4, F5, F10, F11, F12, F15). The usual values are learned together with the model, in a second pass over the learning windows.
2. *Factory knowledge.* The spread (covariance) of normal traffic is learned beforehand from recordings of normal traffic. It counts as much as 600 learning windows. It replaces the scaling by five estimates and the Ledoit–Wolf shrinkage. The threshold is never lower than the score that 99.5% of the normal windows of an unseen recording stay below. This limit is found by judging each recording with the spread of the others.
3. *Cleaned learning.* Learning windows above this limit are left out, in at most three passes.
4. *Evidence.* An alarm needs evidence 8. A window adds its excess over the threshold, at most 1, a quiet window takes 0.02 away, the evidence stays below 10. This replaces the rule of three windows out of four and the ten quiet seconds.
5. *Other channels.* Every two seconds the receiver leaves its channel for one beacon interval and listens for the name of the protected network. An unknown access point found there counts in F6 for the next 50 s.

F6 also changes slightly. A beacon that lost its PMF bit adds one, once per window. Before, every such beacon added one.

No attack is used for any of these numbers. For AWID3 the factory knowledge of a test always comes from the learning periods of the four other recordings. The board carries the knowledge from all five. The recordings at home are judged with this same knowledge, so it comes from another network, another band and another receiver.

### What was already seen

These trials were made on the AWID3 test parts and on the first 13 minutes of an evening recording before this text was written, so the final scores are not blind.

- Macro-F1 of EWIDS on AWID3 stays at 97.0% with 4, 8 or 16 imaginary frames and with a weight of the factory between 60 and 3,000 windows.
- With 1 to 40% of attack windows in the learning time the earlier design falls to 75% and then to 35 to 45%. The new one stays between 95 and 97%, for every cleaning limit from 110 to 560 in squared distance. On the recording at home the lowest limit was the best one, and it is the same number as the lower bound of the threshold.
- Trimming a fixed share of the learning windows (minimum covariance determinant) was tried and dropped. It raises the false-positive rate on AWID3 to 15 and 36%.
- An RSSI feature without the second logarithm was tried and dropped. It costs 0.3 points on AWID3.
- Dropping AWID3 frames at random lowers the recall of the earlier and of the new design alike, because the frames of the attack are dropped too: 94% at half of the frames, 72% at one tenth, 32% at one hundredth. A weak signal therefore costs detections, whatever the design.

### Experiments

1. *Comparison.* Twelve detectors as in run 4, on the new features, same recordings, labels, seeds and measures.
2. *Learning time* (`tools/learning_time.py`). It replaces the experiment that learned from one recording and tested on another. (a) All 31 combinations of one to five recordings are used for learning, 300 s each, so 5 to 25 minutes, and the test parts of all five are scored. EWIDS builds its factory knowledge from the same learning windows, cut into pieces of one minute, and gets nothing else. (b) Learning from the last 0.5, 1, 2 or 5 minutes before the end of the learning period of the recording under test, with factory knowledge from the others for EWIDS. Report macro-F1, false-positive rate and recall. Three seeds for random detectors.
3. *Disturbed learning* (`tools/disturbed_learning.py`). 1, 2, 5, 10, 20 and 30% of the learning windows are replaced by attack windows of the same recording, as one stretch or scattered. These windows leave the test part. Three draws, all twelve detectors.
4. *At home* (`tools/home_test.py`). Raw frame records of a channel with several real networks, one hour. Every network is learned for 1, 5, 10 and 15 minutes, started at every fifth minute, and the rest of the recording is watched. No attack was made, so every alarm is false. Report the share of windows above the threshold for all twelve detectors and the number of alarms for EWIDS and for the design of run 4.
5. *Events at home* (`tools/home_test.py`). Attacks may not be transmitted. Frames of everyday events and of attacks are inserted into the recording of a weak network. The copy of the network consists of real frames of another access point under the protected name. The other frames are written by hand after the standard. This is a simulation and is reported as such.
6. *Board.* Agreement of Python and C, replay of AWID3 on the board, function test, time and memory, and a field test with the final firmware, reported whichever way it turns out.

**Amendment, 23 December, 21:25, while the recording at home was still running.** Two details changed when the programs were written.

- *Visits.* The receiver leaves its channel every three seconds, not every two, and stays for exactly two beacon intervals (204.8 ms), not one. One interval is enough only if the beacon comes at the right moment. The time of a visit is cut out of the record, so the rhythm of the beacons on the home channel is not disturbed. A round over the twelve other channels takes 36 s.
- *Networks at home.* A network takes part when at least half a beacon per second is heard in every five minutes of the recording. On the first 31 minutes some networks came and went, and their learning periods were empty.

The tool was tried on these first 31 minutes. EWIDS gave 0.42, 0, 0 and 0 false alarms per hour after 1, 5, 10 and 15 minutes of learning, the design of run 4 gave 13.6, 7.8, 6.5 and 6.1. The final figures come from the whole hour, so half of it was seen before.

**Second amendment, 24 December, after the first trial of the new firmware by hand.** A person switched a copy of the network on and off next to the board. The alarm came two seconds after the copy, as designed, but it ended about 25 s after the copy was gone, because quiet windows took only 0.02 each from the evidence. The left-over evidence also raised a second alarm when the telephone joined again, and that alarm was stored with the starting time of the first one. The rule for the alarm was therefore changed.

- *End.* The alarm ends when it has been quiet for twice the usual pause of this attack, at least for two seconds. The usual pause is the second longest number of quiet windows between two abnormal ones, and every further abnormal window makes the device forget 10% of it. The longest one is left out, because it may be the time between an odd event and the attack. (The first version of this amendment took the longest one. A review of the code on the same morning showed that an attack of two seconds then ended up to 24 s late when an odd event had come before it.) The evidence then starts from zero.
- *Beginning.* An event begins with the first abnormal window after the event before it was over.
- *Evidence.* An alarm needs evidence 5 instead of 8.
- *Other channels.* The receiver visits another channel after every three windows (0.75 s) for one beacon interval (102.4 ms). It goes through all channels in steps of five, a round takes 10 s instead of 36 s. A telephone that shares its connection may choose any channel from 1 to 11, so no channel is preferred. A channel on which a copy was heard is visited every time until three visits heard nothing.

These rules were chosen on the hour recorded at home, which is development data from now on. With 4, 5, 6 and 8 points and one minute of learning, started at every minute of the recording, there were 0.29, 0.19, 0.13 and 0.08 false alarms per hour. With 5, 10 and 15 minutes there was none in any case. One wrong password gives evidence 2.1. An event of one second gives at most 4, so 5 is the smallest number that forgives it.

**Third amendment, 24 December, 14:30, after the field test of the second amendment.** The board learned for five minutes and watched for 30 minutes. It raised two false alarms, of 22 and 12 s, and 146 of 7,200 windows were above the threshold (`results/device/earlier/session6.*`). A session of 20 minutes on the same morning had none (`session5`). Nobody used the network while the board learned, so a window held 2 frames. Both alarms came when somebody used it, with up to 239 frames in a window.

The threshold is not the cause. Three features described how much the network is used, which says nothing about an attack. Their definitions change:

- *F3* compared the mix of all frame types with the usual one. User traffic alone moved it. It now compares the mix of management frames.
- *F15* was the share of retries and of changes of the power-save bit among all frames. It is now the share of management frames that were sent again. The power-save bit is no longer used.
- *F4* counted Null frames as unencrypted data. A Null frame only tells the access point that a telephone sleeps or wakes. It carries no data, so there is nothing to encrypt. On the network at home 78% of the data frames are Null frames, in AWID3 at most 1%. They no longer count.

A mistake is corrected as well. The time after which a copy on another channel counts as gone was 3.5 s, which is four visits. It is 2.7 s, which is the three visits of the second amendment.

*What was seen before this text was written.* The definitions were chosen on normal traffic only. "Without users" means that all control and data frames were removed from the learning time. The AWID3 scores were computed once for every line, so they are not blind.

| F3 | F15 | F4 | AWID3, learned without users, watched with them: windows above, alarms in 25 min | Home, the same: windows above, alarms per hour | AWID3 test: macro-F1, FPR |
|---|---|---|---|---|---|
| all | all | with Null | 49.40%, 21 | 18.80%, 101 | 97.03%, 6.64% |
| management | all | with Null | 2.35%, 1 | 2.90%, 0.17 | 97.01%, 6.67% |
| all | management | with Null | 49.35%, 20 | 17.97%, 89 | 97.03%, 6.64% |
| management | management | with Null | 1.67%, 0 | 0.81%, 0.17 | 97.01%, 6.67% |
| management | all | without Null | 1.77%, 0 | 1.73%, 0.17 | 97.01%, 6.67% |
| **management** | **management** | **without Null** | **1.55%, 0** | **0.37%, 0** | **97.01%, 6.67%** |

A factory knowledge that had also seen networks without users was tried and dropped. It gave more false alarms in most cases (4 to 6 in AWID3).

*Experiments.* Experiments 1 to 6 are repeated with the new definitions, for all twelve detectors, because they share the features. Two experiments are added.

7. *Use of the network* (`tools/usage_test.py`). The normal part of every AWID3 recording is taken at four levels of use: with 0, 1, 10 and 100% of its control and data frames. Every detector learns at one level and watches at another, for all sixteen pairs. At home every detector learns for five minutes without users, started at every fifth minute, and the rest of the hour is watched as recorded. Report the share of windows above the threshold and the number of alarms.
8. *Field test, repeated.* Five minutes of learning without use, then 30 minutes of watching. A computer uses the network for ten of these minutes: a steady download, web pages, a download at full speed, an upload and a video, starting 3, 8, 13, 18 and 22 minutes after the learning. Reported whichever way it turns out.

**Fourth amendment, 24 December, 14:50, after the first run with the third amendment.** On the hour at home EWIDS then raised no false alarm after 1 and 5 minutes of learning, but one after 10 minutes in one of ten cases and one after 15 minutes in five of ten cases (0.05 and 0.32 per hour). It is always the same event, at minute 58.4. The first guess was a telephone that scans for networks, whose probe responses are sent again. Leaving out probe frames changed nothing, so the guess was wrong. The raw frames show Action frames: before a telephone transfers data it negotiates a Block Ack session with them, and 43 of 53 were sent again. They belong to the use of the network too.

- *F2, F3 and F15* now look at beacons and at the frames that start or end a connection: authentication, association, reassociation, their answers, disassociation and deauthentication. All five attacks need these frames. Probe and Action frames no longer count. The entropy of F2 is divided by three bits, because eight types are left.
- *F5* follows the sequence numbers of a station on the same frames only. A station uses one counter for all its frames, so the numbers also jump when it transfers data. Frames of an access point count as before.

*What was seen before this text was written.* "Beacons only" means that nobody was near while the device learned: only the beacons are left in the learning time.

| F2, F3, F15 look at | F5 | Home: alarms per hour after 1, 5, 10, 15 min | Home, learned without users: windows above, alarms | Home, beacons only: windows above, alarms per hour | AWID3 test: macro-F1, FPR |
|---|---|---|---|---|---|
| management frames (third amendment) | as before | 0, 0, 0.10, 0.38 | 0.27%, 0 | 0.89%, 0.96 | 97.01%, 6.67% |
| without probe frames | as before | 0, 0, 0.10, 0.38 | 0.29%, 0.09 | 0.85%, 0.96 | 97.02%, 6.67% |
| without Action frames | as before | 0, 0, 0, 0 | 0.03%, 0 | 0.11%, 0 | 97.05%, 6.59% |
| beacons and connection frames | as before | 0, 0, 0, 0 | 0.00%, 0 | 0.04%, 0 | 97.06%, 6.56% |
| **beacons and connection frames** | **the same frames** | **0, 0, 0, 0** | **0.00%, 0** | **0.02%, 0** | **97.10%, 6.49%** |

The rates in this table are those of the stronger of the two networks. The last three lines are equal for the owner of the device. The last one was taken because one group of frames then serves all four features. The differences on AWID3 are not significant and were no reason. Counting beacons without probe responses in F10 was tried as well and changed nothing.

Experiment 7 gets a third learning condition at home, *beacons only*. All experiments are repeated from the beginning.

### Outcomes, 24 December

Everything below comes from the code after the fourth amendment. The numbers before it are in the history of this file and, where a claim depended on them, in the amendments above.

1. *Comparison.* EWIDS has 97.10% macro-F1, 6.49% false positives and 99.83% recall. kNN has 97.08%, PCA 96.94%, the autoencoder 96.87%, LOF 96.86%, the mixture 96.82%. The 95% interval of the difference to kNN is 0.00 to 0.06 points, so the two are equal for every practical purpose. The intervals for the other ten are above zero, but for PCA, LOF, the autoencoder and the mixture the difference is only 0.16 to 0.28 points. In ROC-AUC and PR-AUC EWIDS is 1.1 and 1.4 points behind the best. PCA with 14 components reaches 97.95%, and a rule with three comparisons (F1, F6, F16) 97.12%. INT8 changes no decision.
2. *Learning time.* Between 5 and 25 minutes nothing changes for EWIDS (97.05 to 97.11%). With half a minute it keeps 97.10% and 6.5% false positives. PCA, the next best, has 94.33% and 13.1%, kNN 89.47% and 22.4%.
3. *Disturbed learning.* With 1, 10 and 30% of attack windows scattered over the learning time EWIDS has 97.08, 96.94 and 96.32%. The eleven detectors without a cleaning step lie between 44 and 89% at 1% and between 30 and 72% at 10%.
4. *At home.* Two networks were heard during the whole hour. EWIDS raised no false alarm after 1, 5, 10 and 15 minutes of learning. The design of run 4 raised 12.5, 5.1, 4.0 and 4.4 per hour, the other detectors 2.2 to 175. This hour was used to choose the rule for the alarm and the definitions of the features, so it is no independent test.
5. *Events at home, simulated.* A telephone that joins or leaves and one wrong password raise no alarm, the most evidence is 2.6 of 5. Continuous deauthentication and a copy on the same channel are reported after 1.25 s, wrong passwords every six seconds after 10 s, five deauthentication frames every five seconds after 35 s. After learning with a disturbance all floods and the copy are still reported after the same time. Guessing passwords is reported after 52 s instead of 10 s when joins, departures or wrong passwords were learned. Joining and leaving every ten seconds is then no longer reported.
6. *Board.* Python and C agree in all 13,286 windows. The replay on the board gives the same decisions in 200 windows, at most 7.8 ms for a window. The function test passes all 19 cases.
7. *Use of the network.* Learned without users and watched with them, EWIDS has 1.7% of the AWID3 windows above the threshold and no alarm. The others have 2.4 to 51.2% and 9 to 43 alarms in 25 minutes. Over all sixteen pairs EWIDS raised four alarms, one in each pair that is watched at 10%. All four are one moment of the Evil Twin recording, with six disassociations and four reassociations within four seconds. At home EWIDS raised no alarm after learning without users or from beacons only. The others raised 58 to 119 and 10 to 117 per hour.
8. *Field test, repeated.* Two things did not go as planned. Somebody used the network during the learning time (4.2 frames per window in the mean, at most 132), and the first three planned uses went through a network cable instead of Wi-Fi, so the board heard nothing of them. The traffic was then bound to the Wi-Fi adapter, and three kinds of use followed for 3.5 minutes in all: a download at full speed, a steady download and web pages. The network then lost its connection to the Internet, so the upload and the video were left out. During the use the board heard 99 frames per window, at most 416, against 5.2 otherwise. In 30 minutes 71 of 7,201 windows were above the threshold and there was no alarm. The highest score was 4.90 at a threshold of 4.65. 0 frames were lost. 68 of the windows above the threshold belong to the web pages. F13 was furthest from normal there, because the Duration fields add up when much data is sent. The evidence reached 4.3 of 5, so a longer stretch of such use could raise a false alarm. The design is not changed again. This is stated as a limit.

Not tested: a real attack, a network on another site, several days in a row.

## Run 3. Corrected features (registered 22 December 2026, before any score on the new features)

### Why the earlier runs are void

A review of the whole pipeline found two defects.

1. **RSSI column.** AWID3 stores the signal of three antennas as text, for example `-36-41-36`. In 167 of the 227 CSV files the text had been evaluated as a subtraction, which gives `-113`. The same 167 files hold whole-second epoch times. The extractor read this column first, so the RSSI feature followed the file format and not the signal. `wlan_radio.signal_dbm` is numeric and complete in all 227 files.
2. **Two definitions of the same features.** The firmware and the Python extractor computed F3, F5, F6, F8, F9, F14 and F15 differently. The firmware never learned the reference histogram of F3 and kept 512 frames per window, while AWID3 windows reach 3,404 frames.

Runs 1 and 2 below used these features. Their scores, thresholds and rankings are void. A configuration search made on the same features is void too. No setting in this repository was chosen by a search.

### Single definition of the 16 features

Python and C implement the same rules with the same integer clock, hash function and bounded tables. A choice was made only where the two sides disagreed, and it was made from the IEEE 802.11 rules, without looking at any detection score.

| Feature | Rule used by both sides |
| --- | --- |
| F3 | Jensen–Shannon divergence between the type and subtype counts of the window and the counts of the learning period plus 0.1 |
| F5 | Sequence numbers followed per transmitter, management frames except probe requests. A gap is a step above 8 or a repeated number without the retry bit |
| F6 | Beacon element length and PMF bit against the reference of the same BSSID, then of an access point with the same SSID. References are learned only in the learning period. Until 23 December an unknown network was compared with the average of the whole site, see the amendment |
| F7 | TSF step against the receiver clock, beacon to beacon, for gaps up to 1.5 s |
| F8 | Exact counts of distinct transmitters, BSSIDs and SSIDs |
| F9 | Three-point median and two first-order IIR filters per access point, using the access point's own management frames |
| F12 | Spectral floor of 10⁻⁶ of the mean power, zero for an empty spectrum |
| F14 | 20 µs plus 8 × length / rate for every frame |
| F15 | Retried frames plus power-management changes, divided by the number of frames |

F1, F2, F4, F10, F11, F13 and F16 already agreed.

### Benchmark

Five recordings, first 1,200 windows of 250 ms for fitting, the rest for testing, original frame labels. Twelve detectors with the settings of run 2. Seeds 42 to 51 for the forest, the mixture and the neural networks. Threshold at the linear 0.995 quantile of each model's own training scores, strict exceedance, no smoothing. Main figure: macro-F1 averaged over seeds, then over the five recordings with equal weight. Also FPR, ROC-AUC, PR-AUC, accuracy, delay and confusion counts. Secondary checks on EWIDS only: FP32, INT16 and INT8 whitening, and the 12 features without the DSP group.

Two more analyses, added on 22 December before any score was computed. (1) Uncertainty of the macro-F1 difference between EWIDS and each other detector: paired bootstrap over blocks of 40 consecutive test windows (10 s) inside each recording, 2,000 resamples, 95% percentile interval. (2) The alert rule of the firmware applied to the EWIDS decisions: confirmed episodes before the first attack frame and delay from the first attack frame to the first confirmed window.

No setting, feature or threshold changes after the scores are seen. The recordings were used during development, so the ranking describes these recordings and does not estimate performance on another site.

**Correction after the first scoring, 22 December.** A check of the comparison models against their papers showed that ECOD was a variant that took the smaller tail of each feature. It was replaced by the published rule, the largest of the left-tail, right-tail and skewness-corrected sums. ECOD scored 84.44% macro-F1 before the correction. No other model, setting or feature changed. Other settings of all twelve models were then tried once, only to see how far the ranking depends on them. The leading models stayed within about 0.2 points of each other and changed places, so their order is not a finding. All numbers in `results/benchmark` come from the corrected code.

**Amendment after the first live session, 23 December, before the new scores.** The board learned for five minutes in a flat with several networks and then monitored. In the first 16 minutes 184 of 3,791 windows were above the threshold and seven episodes were confirmed, although nothing unusual happened. Two causes were found.

1. F6 compared the beacons of an unknown neighbour with the average of all known access points. That average means nothing where several networks share a channel, and 63 of the 184 windows had this cause. From now on only a beacon that uses a known address or a known name is compared. This change comes from the live session. AWID3 contains one network, so its results should hardly move. The benchmark is run again and replaces the previous tables. The macro-F1 of EWIDS was 97.05% before the change.
2. Five minutes do not cover the normal changes of the traffic. The board now learns for a chosen time and keeps 1,200 windows drawn uniformly from all windows of that time, so that memory does not grow. With five minutes this is the procedure of the benchmark.

The first session serves as development data for the learning time. The model is fitted on 1,200 windows drawn from its first 5, 10, 20, 30 and 60 minutes and tested on the time after the first hour. The shortest time that reaches the lowest number of confirmed episodes is chosen, and a second session, recorded afterwards on the board with this time, is reported whichever way it turns out.

**Outcome and second amendment, 23 December, before the second session.** The new F6 rule changed no feature value in any of the 13,286 AWID3 windows, so the benchmark tables stay as they are.

The whole first session lasted 2.1 hours. After 64 minutes two networks that had not been there before appeared on channels 1 and 6, and the old F6 rule turned them into an alert that hardly stopped: 4,960 of 29,456 windows above the threshold, 140 episodes. The registered test period starts just before that moment. The recording does not say which network a beacon belongs to. Values of F6 above 0.2 were set to zero as registered, which leaves 16 to 18 episodes at every learning time. All of them come from one constant value, 0.166, that starts in the same minute as the two new networks. With this value set to zero as well, no learning time gives any episode.

Fitted on the first five minutes, the model also raised eleven episodes during the rest of the first hour, which the registered test period does not cover. Their cause was load: someone used the neighbouring channel 11 heavily, and F13 (NAV) and F14 (airtime) rose. A busy channel is not an attack. From now on a window above the threshold is called busy when some other value of F13 and F14 would bring it below the threshold, that is, when the Mahalanobis distance of the other fourteen features is below it. Busy windows are shown but do not count towards an alert. The rule has no parameter. The score, the threshold and the benchmark are unchanged.

Checked before adoption, on development data: none of the 4,539 attack windows that EWIDS detects in AWID3 is called busy, also after heavy load is added to every window. In the first session, episodes after learning go from 5.4 to 0 per hour with five minutes, 5.4 to 1.4 with ten, 4.1 to 0 with twenty and 3.3 to 0 with thirty. The shortest time with the lowest number is five minutes, the length used in the benchmark. It becomes the default.

The second session uses this firmware, learns for five minutes and monitors for at least two hours. Report windows, exceedances, busy windows and confirmed episodes, whichever way it turns out.

**Two further comparisons, registered on 23 December before the second session was opened.** AWID3 holds eleven minutes of normal test traffic from one network. It cannot show how often a detector disturbs its owner, so two experiments are added.

**Third amendment, 23 December, before any monitoring window of the second session was opened.** The check above started learning at the beginning of the first session, which was its busiest part. With five minutes of learning started at every fifth minute of the session and all other windows tested, the busy rule leaves 4.0 episodes per hour on average (9.0 without it). A model that learned in a quiet part still reacts to heavy use of the network through two more features: F3, because data and acknowledgement frames change the mix of frame types, and F15, because retries become frequent. Both describe how much the network is used, like F13 and F14. The rule therefore ignores the four together: a window is busy when some other values of F3, F13, F14 and F15 would bring it below the threshold. An alert needs evidence in one of the other twelve features. On the same development data this leaves 0.06 episodes per hour on average and 0.5 at worst. In AWID3 again none of the 4,539 detected attack windows is called busy, also when heavy use is added to all four features.

A recording that had started with the earlier rule was stopped after its learning period, unopened. The second session starts again with the final rule.

*Live.* The board records all sixteen features of every window of the second session. The twelve detectors learn from the windows of its learning period, take the 99.5th percentile of their own learning scores as threshold, and use the same alert rule of three windows out of four in one visit. Report the fraction of windows above the threshold and the confirmed episodes per hour, averaged over seeds 42 to 51 for random detectors. EWIDS is reported with the busy rule, which is part of the device, and without it. Every detector is also run on the twelve features that remain without F3, F13, F14 and F15, because another detector could be protected in this way too. No attack was made, so this measures false alarms only.

*Transfer.* The five recordings come from the same network at different times. Every detector learns from the first 300 s of one recording and is tested on another, for all twenty ordered pairs, with the feature references (F3, F6) taken from the learning recording. Report the mean macro-F1 on the test part, and the mean false-positive rate on the first 300 s of the other recording, which are all normal. Settings and thresholds are those of the main benchmark. The false-positive rate of EWIDS is also given with the busy rule.

*Sensitivity in the flat, registered on 23 December before any monitoring window of the second session was opened.* A detector that never raises an alert has no false alarms either. Attacks may not be transmitted, so the other half is estimated on the recorded windows. One trace at a time is added to every monitoring window that heard frames: 1 to 32 deauthentication frames per window (F1), a beacon length that differs by 1 to 40% (F6), a clock step of 0.1 to 100 ms (F7), a signal step of 3 to 30 dB (F9), 1 to 32 unanswered association requests per window (F16). Everything else stays as recorded. The windows are judged with the model of the session's own learning period, the busy rule and the alert rule. Report the share of visits with four windows that raise an alert, for every size. The tool was written and tried on the first session. This shows how strong a single trace has to be. It is not a detection rate for real attacks, which move several features together.

**Fourth amendment, 23 December, after a review of the code and before any monitoring window of the second session was opened.**

1. *The busy rule also raises the threshold.* It compares the distance of twelve features with a threshold that was set on sixteen. On the learning windows that threshold is a higher quantile than 0.995: on average 0.9977 over the 25 five-minute learning periods of the first session. With a 0.995 threshold of its own the distance of the twelve features gives 2.1 episodes per hour on that session (13.7 at worst) instead of 0.06 (0.5 at worst). So part of the quiet comes from the four ignored features and part from the stricter threshold. The device keeps the rule. The sentence above that it has no parameter is true, but it hid this effect.
2. *Equal terms for the live comparison.* Every detector is judged twice: at the 0.995 quantile of its own learning scores, as registered, and at the quantile that the rule of the device amounts to in the learning period of the same session. Both are reported.
3. *Third session.* The review also found that every channel kept its own table of known access points, so a copy of a known network on another channel counted as an unrelated neighbour and raised nothing. The table becomes common to all channels. AWID3 was recorded on one channel, so its features must not change, which is checked. The device does change, so a third session is recorded with the final firmware: five minutes of learning, two hours of monitoring, the same tools and the same figures as the second session, reported whichever way it turns out.

The dates in this file are the authors' own notes. The file was not under version control when they were written, so a reader cannot verify them.

**Outcome of the second session, 23 December.** Opened at 10:19, after the fourth amendment. In 2.37 hours of monitoring 1,425 of 34,183 windows were above the threshold and 34 alert episodes were confirmed, 14.3 per hour. 33 of them have one cause: F7 on channel 6. A neighbouring access point that was not there while learning keeps its clock in steps of 64 microseconds. **The busy rule did not carry over from the session on which it was chosen.**

## Run 4. One protected network (registered 23 December, before the new scores)

Both live sessions failed for the same reason, whatever feature showed it. AWID3 is one network on one channel. The device listened to every network on three channels, so whatever a neighbour did that was not seen while learning was an anomaly. Another rule would only wait for the next neighbour.

1. **One network.** The device protects one access point and stays on its channel. A frame is kept when it carries the address or the name of that access point. Everything else, including acknowledgements, which name no sender, is dropped before any feature is computed. In AWID3 the protected access point is the one with the most beacons in the learning period. Each recording has exactly one there.
2. **Removed.** The busy rule, the change of channels and the special treatment of unknown networks in F6 are gone. All 16 features go to one model with one threshold.
3. **F6.** Every beacon now carries the address or the name of the network. An address that was not heard while learning counts one, plus the difference in length and the lost PMF bit as before. Before, a copy with the same element length was not seen.
4. **F10, a correction.** The third harmonic of the beacon rate falls on bin 18.75, so its neighbours are 18 and 19. The code took 19 and 20 on both sides, which no comparison between C and Python could show.

The label of a window is still taken from all its frames. Detectors, settings, seeds, split, threshold and metrics are those of run 3. Before this text was written, a trial of points 1 and 3 on the test part, with the old F10, gave EWIDS 97.05%, kNN 97.03% and 93.6 to 96.8% for four others, so these scores are not blind. Point 4 has not been tried.

Two additions answer the review. (a) *Settings.* PCA with 4 to 14 components, kNN and LOF with 5 to 160 neighbours, OCSVM with four values of nu, mixtures with 1 to 8 components, and one rule without a model: any feature above its largest value in the learning period. This shows how far the ranking depends on settings. The main table keeps the settings of run 3. (b) *Signal processing alone.* EWIDS on F9 to F12 only, next to EWIDS without them.

*Field test.* Five minutes of learning and ten minutes of monitoring on the board in the same flat, protecting the network of the flat, reported whichever way it turns out. This is too short for a rate per hour. With no episode in ten minutes the 95% upper bound is 18 per hour.

*Second field recording, registered after the first one was read (no episode in ten minutes).* The same board, place and network, a new learning period of five minutes, then sixty minutes of monitoring. Nothing is changed in between. Both recordings are reported, whatever the second one shows.

*Sensitivity in the flat, registered at 12:18 while the second field recording was running and unopened.* The analysis of the same name in run 3 was never reported, because its session failed. It is repeated for the present design. The flat is far quieter than AWID3, about 2 frames of the network per window instead of 527, so the scores on AWID3 do not show how the device reacts there. The model is fitted in Python on the learning windows of the recording, which must give the threshold that the board computed. One trace at a time is then added to every monitoring window that heard the network, everything else stays as recorded: 1 to 32 deauthentication frames per window (F1), a beacon that differs in length by 1 to 40% (F6), a beacon with an address that was not heard while learning (F6 plus one), a clock step of 0.1 to 100 ms (F7), a signal step of 3 to 30 dB (F9), 1 to 32 unanswered association requests per window (F16). Report the share of windows above the threshold and the share of attacks of one second, four windows, that raise an alert, for every size. The tool is written and tried on the first field recording, the reported table comes from the second. This is an estimate of how strong a single trace has to be. It is not a detection rate.

*Outcome of the second field recording.* 14,400 windows of monitoring, 72 of them above the threshold (0.50%), never more than two of four in a row, so no episode. No frame was dropped. Both recordings together hold 70 minutes without an episode, which gives an upper bound of 2.6 per hour. Two things did not go as planned. First, the command that chooses the network did not hear the network during its scan, because the signal was weak. The board went on with a learning period that a test of the web page had started on the same network about 75 s earlier. The model still rests on 1,200 new windows, but 245 of them are not in the log. Second, the CPU shares printed at the end are wrong. FreeRTOS counted run time in 32 bits, which overflow after 71.6 minutes, and the board had been on for 85. The firmware now counts in 64 bits, nothing else was changed. The CPU shares in the documents come from the first field recording, and no `field2.tasks.csv` is kept.

*Outcome of the sensitivity estimate* (`device/field2.sensitivity.csv`). The model fitted in Python on the 955 learning windows of the log has a threshold of 5.221. The board computed 5.257 from all 1,200. On the first field recording, where every window was logged, the two agree better (5.395 and 5.389). One deauthentication frame per window, a beacon from an unknown address, a beacon that differs by 5% in length, a clock step of 0.2 ms and one unanswered association request per window each raise an alert within one second. A clock step of 0.1 ms does so in half of the cases. A signal step alone does not, not even one of 30 dB: a level in dB is already logarithmic, and the scaling takes the logarithm once more. This is a weakness of the design. It was left as it is, because a change would require every experiment to be repeated.

### Agreement between Python and C

All 13,286 windows go through both implementations. Accept when every feature agrees within 10⁻³ absolute or relative, and when the decisions of the INT8 model agree. Any window outside the limit is listed.

### Board

1. Replay AWID3 frames, rebuilt as raw MAC bytes, from flash with the radio off. Compare features and decisions with Python and record cycle counts.
2. Learn on the local network for 1,200 windows, then monitor for at least one hour without changing the model, the threshold or the alert rule. The traffic is unlabelled, so report windows, frames, raw exceedances and confirmed episodes, never an error rate.
3. Restart the board and check that the learned model and the alert log are still there.

The radio only receives. No attack is transmitted.

## Run 2. 100 epochs (void, see above)

Same recordings, labels and split. Neural networks trained for at most 100 epochs, stopped after ten epochs without a relative improvement of 0.1% in training loss, restored to the lowest training loss. Isolation Forest with 100 trees and 256 samples, diagonal mixture with five initializations. Test data never used for stopping.

## Run 1. 12 epochs (void, see above)

First comparison of the twelve detectors with 12 epochs for every neural network.
