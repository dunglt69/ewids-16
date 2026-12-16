# Hardware Schematic and Wiring

## 1. Schematic

![EWIDS-16 ESP32-S3 Schematic](../hardware/esp32s3_breadboard_wids_schematic.png)

Source files under `hardware/`:
- KiCad schematic: [esp32s3_breadboard_wids.kicad_sch](../hardware/esp32s3_breadboard_wids.kicad_sch)
- Exported PDF: [esp32s3_breadboard_wids_schematic.pdf](../hardware/esp32s3_breadboard_wids_schematic.pdf)
- ERC report (0 errors, 0 warnings): [esp32s3_breadboard_wids_erc.rpt](../hardware/esp32s3_breadboard_wids_erc.rpt)
- Bill of Materials: [esp32s3_breadboard_wids_bom.csv](../hardware/esp32s3_breadboard_wids_bom.csv)

## 2. Pinout and Connections

All external modules share the onboard `+3.3 V` LDO rail of the ESP32-S3-DevKitC-1U (powered over USB-C). Pins GPIO35–GPIO37 are left unconnected because they are reserved internally by the 8 MB Octal PSRAM on N16R8 modules.

| Module / Signal | ESP32-S3 Pin | Notes |
| :--- | :---: | :--- |
| 2.4 GHz External Antenna (`AE1`) | IPEX1 (`U.FL`) | Snaps directly onto the WROOM-1U RF connector |
| OLED `VCC` / `GND` (`MOD2`) | `+3.3 V` / `GND` | Decoupled with `C1`, `C2` (`100 nF` ceramic) |
| OLED `SDA` (`MOD2`) | `GPIO8` | I2C master (`100 kHz, fallback 50 kHz`, address `0x3C`, auto-swap fallback) |
| OLED `SCL` (`MOD2`) | `GPIO9` | I2C clock |
| Passive Buzzer `VCC` / `GND` (`MOD3`) | `+3.3 V` / `GND` | Must be powered from `+3.3 V` (not `5 V`) so PNP emitter matches `3.3 V` GPIO |
| Passive Buzzer `I/O` (`MOD3`) | `GPIO4` | Active-low PNP driver (`output_invert = 1` in LEDC PWM) |
| User Button (`BOOT`) | `GPIO0` (onboard) | Short press = wake display or mute buzzer; hold >= 2.5 s = start baseline calibration |
| Status RGB LED (WS2812B) | `GPIO48` (onboard) | Driven via RMT (`GPIO38` mirror supported in `Kconfig`) |
| Current Test Header (`J1`) | Series on the external `+3.3 V` rail | Keep jumpered during normal operation. Remove the jumper and place a DMM in series to measure the OLED and buzzer branch. Use the board supply input for whole-device power. |

## 3. Bill of Materials

| Ref | Component | Qty | Notes |
| :---: | :--- | :---: | :--- |
| `MOD1` | ESP32-S3-DevKitC-1U (N16R8) | 1 | Dual-core Xtensa LX7, 16 MB Flash, 8 MB PSRAM, IPEX1 |
| `AE1` | 2.4 GHz 3 dBi IPEX1 Antenna | 1 | External RF antenna |
| `MOD2` | 0.96" I2C OLED (`SSD1315`/`SSD1306`) | 1 | `128x64` monochrome display (`0x3C`) |
| `MOD3` | 3-Pin Passive Buzzer Module (PNP) | 1 | Active-low onboard transistor driver |
| `C1`, `C2` | `100 nF` Ceramic Capacitor (`104`) | 2 | Power-rail decoupling |
| `J1` | 2-Pin Header + Shunt Jumper | 1 | Optional series DMM measurement point for the external 3.3 V branch |

## Checking a rejected site calibration

After startup, hold BOOT for 2.5 s or longer. A 40-window fit requires at least 10 seconds of usable traffic. During a rejection, note the OLED reason, channel and fallback. After reconnecting, send `STATUS` at 115200 baud. Read the first row for the current calibration state. A separate `LAST_CAL_REJECT` row describes the most recent rejection and can predate a later successful fit. `SHARED SSID` alone does not establish impersonation. Repeated names can occur on multi-AP networks. See [calibration](ARCHITECTURE.md) for limits.
