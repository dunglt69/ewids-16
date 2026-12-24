# Sources

## Data and attacks

- IEEE. [IEEE Std 802.11-2020](https://doi.org/10.1109/IEEESTD.2021.9363693), Wireless LAN MAC and PHY specifications.
- E. Chatzoglou, G. Kambourakis, C. Kolias. [Empirical evaluation of attacks against IEEE 802.11 enterprise networks: The AWID3 dataset](https://doi.org/10.1109/ACCESS.2021.3061609). IEEE Access 9, 2021.
- J. Bellardo, S. Savage. [802.11 denial-of-service attacks: Real vulnerabilities and practical solutions](https://www.usenix.org/conference/12th-usenix-security-symposium/80211-denial-service-attacks-real-vulnerabilities-and). USENIX Security, 2003.
- F. Guo, T. Chiueh. [Sequence number-based MAC address spoof detection](https://doi.org/10.1007/11663812_16). RAID, 2005. Idea of F5.
- S. Jana, S. K. Kasera. [On fast and accurate detection of unauthorized wireless access points using clock skews](https://doi.org/10.1145/1409944.1409958). MobiCom, 2008. Idea of F7.
- Y. Sheng et al. [Detecting 802.11 MAC layer spoofing using received signal strength](https://doi.org/10.1109/INFOCOM.2008.239). INFOCOM, 2008. Idea of F9.
- C.-M. Cheng, H. T. Kung, K.-S. Tan. [Use of spectral analysis in defense against DoS attacks](https://doi.org/10.1109/GLOCOM.2002.1189011). GLOBECOM, 2002. Idea of F10 and F12.

## Model

- P. C. Mahalanobis. On the generalised distance in statistics. Proc. Nat. Inst. Sci. India 2, 1936.
- E. S. Page. [Continuous inspection schemes](https://doi.org/10.1093/biomet/41.1-2.100). Biometrika 41, 1954. Idea of the evidence (cumulative sum).
- J. S. Vitter. [Random sampling with a reservoir](https://doi.org/10.1145/3147.3165). ACM Trans. Math. Softw. 11, 1985. Random sample of the learning windows.
- O. Ledoit, M. Wolf. [A well-conditioned estimator for large-dimensional covariance matrices](https://doi.org/10.1016/S0047-259X%2803%2900096-4). J. Multivariate Analysis 88, 2004. Used by the earlier design, which `tools/home_test.py` still computes for comparison.

## Detectors in the comparison

| Detector | Publication | Implementation here |
| --- | --- | --- |
| kNN | [Ramaswamy et al., 2000](https://doi.org/10.1145/342009.335437) | scikit-learn |
| LOF | [Breunig et al., 2000](https://doi.org/10.1145/342009.335388) | scikit-learn, novelty mode |
| One-class SVM | [Schölkopf et al., 2001](https://doi.org/10.1162/089976601750264965) | scikit-learn, RBF kernel |
| Isolation Forest | [Liu et al., 2008](https://doi.org/10.1109/ICDM.2008.17) | scikit-learn |
| Gaussian mixture | [Dempster et al., 1977](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x) | scikit-learn |
| PCA | [Jolliffe and Cadima, 2016](https://doi.org/10.1098/rsta.2015.0202) | scikit-learn, reconstruction error |
| HBOS | Goldstein and Dengel, KI 2012 | own code |
| ECOD | [Li et al., 2023](https://doi.org/10.1109/TKDE.2022.3159580) | own code after the paper |
| Autoencoder | [Hinton and Salakhutdinov, 2006](https://doi.org/10.1126/science.1127647) | PyTorch |
| Deep SVDD | [Ruff et al., 2018](https://proceedings.mlr.press/v80/ruff18a.html) | PyTorch, fixed center |
| LSTM autoencoder | [Malhotra et al., 2016](https://arxiv.org/abs/1607.00148) | PyTorch, eight windows |

## Hardware

- Espressif. [ESP-IDF 5.4](https://docs.espressif.com/projects/esp-idf/en/v5.4/esp32s3/index.html), [ESP32-S3 datasheet](https://documentation.espressif.com/esp32-s3_datasheet_en.pdf), [technical reference manual](https://documentation.espressif.com/esp32-s3_technical_reference_manual_en.pdf) (PIE instructions).
- Solomon Systech. [SSD1306](https://cdn-shop.adafruit.com/datasheets/SSD1306.pdf).
- [KiCad libraries](https://www.kicad.org/libraries/license/) for symbols and footprints.
