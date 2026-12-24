# Hardware

![Wiring](images/wiring.png)

| Part | Connection | Note |
| --- | --- | --- |
| ESP32-S3-DevKitC-1U N16R8 | USB | External 2.4 GHz antenna on the IPEX connector |
| 0.96 inch OLED, 128 × 64, SSD1315 or SSD1306 | SDA GPIO8, SCL GPIO9 | I²C address 0x3C, 100 kHz |
| Passive buzzer module with PNP transistor | GPIO4 | Active low |
| BOOT button | GPIO0 | On the board |
| RGB LED | GPIO48, copied to GPIO38 | The pin differs between revisions 1.0 and 1.1 of the board |
| 2 × 100 nF | 3.3 V to ground | Next to the board and to the buzzer |

The parts of one prototype cost about 240,000 VND in December 2026, without cables. The [parts list](../hardware/esp32s3_breadboard_wids_bom.csv) and the [KiCad project](../hardware/esp32s3_breadboard_wids.kicad_pro) are in [`hardware`](../hardware). The electrical rules check reports no error and no warning.

## Before you power it

- Read the pin names printed on the display. Modules with VCC and GND swapped look the same.
- On an MB-102 breadboard the power rails are interrupted in the middle. Bridge the gap, or place all parts on one side.
- J1 in the schematic is a two-pin jumper in series with the 3.3 V supply of the display and the buzzer. Replace it with an ammeter to measure their current.
- The buzzer must be silent during reset. If it is not, set *The buzzer module switches on at a low level* in menuconfig to match your module.

## Flash layout

| Partition | Offset | Size | Content |
| --- | --- | ---: | --- |
| nvs | 0x9000 | 24 KB | Protected network and learned model |
| phy_init | 0xF000 | 4 KB | Radio calibration |
| factory | 0x10000 | 1,920 KB | Application, 786 KB used |
| alert_log | 0x1f0000 | 1,792 KB | 28,672 alarm records in a ring of 448 sectors |

While the chip erases or writes flash, code in flash waits on both cores, the receive callback included. The log erases a sector only after the ring has come round, so this is rare.

## Check a new board

Send these commands on the serial port ([protocol](GUIDE.md#4-serial-protocol)), or run `tools/check_board.py`.

1. `STATUS` answers with `1` for the display and for the buzzer. This means that the driver started. Listen to the buzzer and look at the display yourself.
2. `SCAN` lists your network. If its signal is weaker than about −80 dBm, move the board closer to the access point.
3. `PROTECT:1:name` ends with `@LEARNED,1,…` after one minute, or later when the signal is weak.
4. After a restart, `STATUS` shows `monitoring` and the same threshold.
