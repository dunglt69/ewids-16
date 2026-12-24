# Data

AWID3 is not part of this repository. Request it from the [University of the Aegean](https://icsdweb.aegean.gr/awid/awid3) and keep this layout:

```text
CSV_ROOT/1.Deauth/        CSV_ROOT/4.Rogue_AP/
CSV_ROOT/2.Disas/         CSV_ROOT/12.Evil_Twin/
CSV_ROOT/3.(Re)Assoc/
```

`ewids-extract CSV_ROOT` reads the numbered files of a recording as one stream and writes to this folder:

| File | Content |
| --- | --- |
| `windows.npy` | The sums of all 13,286 windows, from which every experiment starts |
| `windows.parquet` | The 16 features and the label of every window, for other tools |
| `frames/*.npy` | The frame records that the C code reads in `tools/verify_features.py` |
| `windows_manifest.json` | Hashes of the input files, settings, lengths and missing fields |

The programs refuse windows whose hash or settings do not fit the manifest.

## Columns that must not be used

Some copies of the CSV files have passed through a spreadsheet program. Two columns are then wrong:

| Column | Damage | Used instead |
| --- | --- | --- |
| `radiotap.dbm_antsignal` | `-36-41-36` became `-113` | `wlan_radio.signal_dbm` |
| `frame.time_epoch` | Rounded to whole seconds | `frame.time_relative` |

`python tools/describe_data.py CSV_ROOT` counts the damaged files. In the copy used here they are 167 of 227.
