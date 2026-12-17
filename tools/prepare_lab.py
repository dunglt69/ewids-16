"""Prepare an isolated, offline ESP-IDF benchmark build from the 75 s lab fixture."""

import argparse
import csv
import shutil
import struct
from pathlib import Path


def prepare(source, target, windows_count=1200, prewarm_windows=2880):
    import hashlib

    digest_file = Path(__file__).resolve().parents[1] / "results/device/fixture.sha256"
    files = {}
    for line in digest_file.read_text().splitlines():
        expected, name = line.split("  ")
        if Path(name).name != name:
            raise ValueError("Invalid fixture filename")
        with (source / name).open("rb") as stream:
            h = hashlib.sha256()
            for chunk in iter(lambda: stream.read(65536), b""):
                h.update(chunk)
        if h.hexdigest() != expected:
            raise ValueError(f"Different lab fixture: {name}")
        files[Path(name).suffix] = source / name
    windows = [bytearray() for _ in range(300)]
    attack = set()
    with (
        files[".pcap"].open("rb") as capture,
        files[".bin"].open("rb") as meta,
        files[".csv"].open() as truth,
    ):
        if struct.unpack("<I", capture.read(24)[20:])[0] != 127:
            raise ValueError("Expected radiotap")
        magic, version, count = struct.unpack("<4sII", meta.read(12))
        if magic != b"WIDS" or version != 1:
            raise ValueError("Invalid metadata")
        for idx, row in enumerate(csv.DictReader(truth), 1):
            _, _, size, _ = struct.unpack("<IIII", capture.read(16))
            frame = capture.read(size)
            mpdu = frame[struct.unpack_from("<H", frame, 2)[0] :]
            t, rssi, noise, rate, mode, state, length, n = struct.unpack("<QbbBBBHH", meta.read(17))
            if (
                len(mpdu) != length
                or mpdu[:n] != meta.read(n)
                or idx != int(row["frame_number"])
                or abs(t - float(row["rel_time_s"]) * 1e6) > 1
            ):
                raise ValueError("Fixture mismatch")
            win, offset = divmod(t, 250000)
            if row["Label"] != "Normal":
                attack.add(win)
            payload = mpdu[: 64 if mpdu[0] & 12 else 512] if not state else b""
            windows[win] += struct.pack(
                "<IbbBBBHH", offset, rssi, noise, rate, mode, state, length, len(payload)
            )
            windows[win] += payload
        if count != idx or capture.read(1) or meta.read(1) or not attack or min(attack) < 100:
            raise ValueError("Unexpected fixture length or warm-up")
    starts = [0]
    for w in windows:
        starts.append(starts[-1] + len(w))
    (target / "frames.bin").write_bytes(b"".join(windows))
    (target / "fixture.h").write_text(
        f"#define EWIDS_LAB_WINDOWS {int(windows_count)}U\n"
        f"#define EWIDS_LAB_PREWARM_WINDOWS {int(prewarm_windows)}U\n"
        "static const unsigned offsets[] = {" + ",".join(map(str, starts)) + "};\n"
        "static const unsigned stress[] = {" + ",".join(map(str, sorted(attack))) + "};\n"
    )
    print(idx, "frames,", len(attack), "stress windows,", starts[-1], "bytes")


def replace(path, old, new):
    s = path.read_text()
    if s.count(old) != 1:
        raise ValueError(old)
    path.write_text(s.replace(old, new))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--windows", type=int, default=1200)
    parser.add_argument("--prewarm-windows", type=int, default=2880)
    args = parser.parse_args()
    fw = args.destination / "firmware"
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "firmware",
        fw,
        ignore=shutil.ignore_patterns("build", "sdkconfig", "sdkconfig.old", "managed_components"),
    )
    main = fw / "main"
    prepare(args.fixture, main, windows_count=args.windows, prewarm_windows=args.prewarm_windows)
    shutil.copyfile(Path(__file__).with_name("lab_source.inc"), main / "lab_source.inc")
    replace(main / "CMakeLists.txt", "    SRCS", '    EMBED_FILES "frames.bin"\n    SRCS')
    replace(main / "wifi_sniffer.c", "esp_wifi_set_promiscuous(true)", "esp_wifi_set_promiscuous(false)")
    app = main / "app_main.c"
    replace(
        app,
        "static void core1_monitor_task(void* arg) {",
        '#include "lab_source.inc"\nstatic void core1_monitor_task(void* arg) {',
    )
    replace(
        app,
        "uint64_t window_epoch = g_live_epoch_us;",
        "uint64_t window_epoch = g_live_epoch_us;\n"
        '    ESP_ERROR_CHECK(xTaskCreatePinnedToCore(lab_source,"lab",4096,NULL,6,NULL,0)==pdPASS ? ESP_OK : ESP_FAIL);',
    )
    # Keep the real journal and the last rejected calibration isolated from lab traffic.
    replace(app, "ewids_alert_store_start();", "/* live journal disabled in lab */")
    replace(app, "ewids_nvs_save_reject(&rejected)", "false")
    replace(app, "ewids_nvs_load_reject(&g_last_reject)", "false")
    replace(app, "ewids_nvs_load_profile(&g_dsp_ctx)", "false")
    replace(app, "ewids_nvs_save_profile(&g_dsp_ctx)", "true /* RAM only */")
    replace(app, "CAL_SAVED_NVS", "LAB_CAL_RAM_ONLY")
    replace(app, "ewids_nvs_erase_profile()", "false")
    replace(
        app,
        "ewids_sniffer_start(&g_ringbuf, EWIDS_CFG_INIT_CHANNEL);",
        "lab_select();\n    g_hop_enabled=false;\n    g_current_channel=6;\n    ewids_sniffer_start(&g_ringbuf, 6);",
    )
    replace(
        app,
        "ewids_on_channel_hop(&g_dsp_ctx, EWIDS_CFG_INIT_CHANNEL);",
        "ewids_on_channel_hop(&g_dsp_ctx, 6);",
    )
