#!/usr/bin/env python3
"""EWIDS-16 Cross-Platform Host GCC, QEMU ESP32-S3, and ESP-IDF Build Verifier.

Discovers GCC, ESP-IDF (`IDF_PATH`, `IDF_TOOLS_PATH`), and Espressif QEMU (`QEMU_BIN`)
from CLI flags, environment variables, or system PATH (zero hardcoded local paths).

Stages:
  0. Host C17 strict build (`-std=c17 -O3 -Wall -Wextra -Werror -Wshadow -Wpointer-arith -Wcast-qual`)
     running `test_host_parity` and `test_edge_cases`.
  1. QEMU ESP32-S3 Xtensa LX7 PIE SIMD build & execution (`firmware/tests/qemu_bench_app`).
  2. Production ESP32-S3 firmware build & static RAM/Flash footprint audit (`firmware/`).

Outputs structured logs under `results/logs/` and machine-readable `verification_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def find_executable(explicit: str | None, env_var: str, candidates: Sequence[str]) -> str | None:
    if explicit and Path(explicit).exists():
        return str(Path(explicit).resolve())
    val = os.environ.get(env_var)
    if val and Path(val).exists():
        return str(Path(val).resolve())
    for cand in candidates:
        found = shutil.which(cand)
        if found:
            return found
    return None


def build_idf_env(
    idf_path: Path,
    idf_tools_path: Path | None,
    idf_python_env: Path | None,
    scratch_tmp: Path,
) -> dict[str, str]:
    env = os.environ.copy()
    env["IDF_PATH"] = str(idf_path)
    if idf_tools_path:
        env["IDF_TOOLS_PATH"] = str(idf_tools_path)
    if idf_python_env:
        env["IDF_PYTHON_ENV_PATH"] = str(idf_python_env)

    extra_paths: list[str] = [str(idf_path / "tools")]
    if idf_python_env:
        for sub in ("Scripts", "bin"):
            p = idf_python_env / sub
            if p.exists():
                extra_paths.append(str(p))
    if idf_tools_path and (idf_tools_path / "tools").exists():
        tools_root = idf_tools_path / "tools"
        for tool_name in ("cmake", "ninja", "xtensa-esp-elf", "xtensa-esp32s3-elf", "ccache"):
            tdir = tools_root / tool_name
            if not tdir.exists():
                continue
            bins = sorted(tdir.glob("**/bin"), key=lambda p: (len(p.parts), str(p)))
            if bins:
                extra_paths.extend(str(b) for b in bins)
            else:
                for ver_dir in sorted(tdir.iterdir(), reverse=True):
                    if ver_dir.is_dir():
                        extra_paths.append(str(ver_dir))
                        break
        rom_root = tools_root / "esp-rom-elfs"
        if rom_root.exists():
            for ver_dir in sorted(rom_root.iterdir(), reverse=True):
                if ver_dir.is_dir():
                    env["ESP_ROM_ELF_DIR"] = str(ver_dir)
                    break

    env["PATH"] = os.pathsep.join(extra_paths) + os.pathsep + env.get("PATH", "")
    env["TEMP"] = str(scratch_tmp)
    env["TMP"] = str(scratch_tmp)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def resolve_idf_python(idf_python_env: Path | None) -> str:
    if idf_python_env:
        for rel in ("Scripts/python.exe", "bin/python", "bin/python3"):
            cand = idf_python_env / rel
            if cand.exists():
                return str(cand)
    return shutil.which("python3") or shutil.which("python") or "python"


def run_host_tests(repo_root: Path, cc: str, logs_dir: Path, tmp_dir: Path) -> dict[str, Any]:
    core_dir = repo_root / "firmware" / "components" / "ewids_core"
    tests_dir = repo_root / "firmware" / "tests"
    core_srcs = [
        str(core_dir / "src" / "ewids_dsp.c"),
        str(core_dir / "src" / "ewids_simd.c"),
        str(core_dir / "src" / "ewids_engine.c"),
    ]
    cflags = [
        "-std=c17",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-DEWIDS_REFERENCE_KERNELS",
        "-Wshadow",
        "-Wpointer-arith",
        "-Wcast-qual",
        f"-I{core_dir / 'include'}",
        f"-I{tests_dir}",
    ]

    ext = ".exe" if os.name == "nt" else ""
    bin_parity = tmp_dir / f"test_host_parity{ext}"
    bin_edge = tmp_dir / f"test_edge_cases{ext}"

    subprocess.run([cc, *cflags, *core_srcs, str(tests_dir / "test_host_parity.c"), "-lm", "-o", str(bin_parity)], check=True)
    main_dir = repo_root / "firmware" / "main"
    subprocess.run([cc, *cflags, f"-I{main_dir}", *core_srcs, str(main_dir / "serial_cli.c"),
                    str(tests_dir / "test_edge_cases.c"), "-lm", "-o", str(bin_edge)], check=True)

    bin_log = tmp_dir / f"test_alert_log{ext}"
    subprocess.run([cc, *cflags, f"-I{main_dir}", str(main_dir / "alert_log.c"),
                    str(main_dir / "serial_cli.c"), str(tests_dir / "test_alert_log.c"),
                    "-lm", "-o", str(bin_log)], check=True)
    log_out = subprocess.run([str(bin_log)], capture_output=True, text=True, check=True).stdout
    p_out = subprocess.run([str(bin_parity)], capture_output=True, text=True, check=True).stdout
    e_out = subprocess.run([str(bin_edge)], capture_output=True, text=True, check=True).stdout

    combined = f"--- HOST PARITY ---\n{p_out}\n--- EDGE & LIVE-RF NOISE SUITE ---\n{e_out}\n{log_out}"
    (logs_dir / "host_verify.log").write_text(combined, encoding="utf-8")

    return parse_host_checks(p_out, e_out, log_out, cc)


def parse_host_checks(p_out: str, e_out: str, log_out: str, cc: str) -> dict[str, Any]:
    """Reject truncated logs before they can be published as a passing run."""
    if "ALL 9 PARITY & ATTACK CHECKS PASSED" not in p_out:
        raise RuntimeError("Incomplete host parity checks")
    if "[ALERT-LOG] PASS" not in log_out:
        raise RuntimeError("Alert log host checks failed")

    def grab_f(pattern: str, text: str) -> float:
        m = re.search(pattern, text)
        if not m or not math.isfinite(float(m.group(1))):
            raise RuntimeError(f"Missing or non-finite host metric: {pattern}")
        return float(m.group(1))

    m_edge = re.search(r"ALL\s+(\d+)\s*/\s*(\d+)\s+EDGE-CASE", e_out)
    if not m_edge or int(m_edge.group(1)) == 0 or m_edge.group(1) != m_edge.group(2):
        raise RuntimeError("Incomplete edge-case checks")
    return {
        "compiler": Path(cc).name,
        "parity_all_passed": True,
        "alert_log_pass": True,
        "edge_passed": int(m_edge.group(1)),
        "edge_total": int(m_edge.group(2)),
        "max_err_fp32": grab_f(r"max\|FP32-Py\|=([0-9.eE+-]+)", p_out),
        "max_err_s16": grab_f(r"max\|INT16-Py\|=([0-9.eE+-]+)", p_out),
        "max_err_s8": grab_f(r"max\|INT8-Py\|=([0-9.eE+-]+)", p_out),
        "scenario_smooth_scores": {
            "clean_12ap": grab_f(r"\[HOST-S1\].*?MaxSmooth=([+-]?\d+\.\d+)", p_out),
            "deauth_cal": grab_f(r"\[HOST-S2\].*?smooth=([+-]?\d+\.\d+)", p_out),
            "disas": grab_f(r"\[HOST-S3\].*?smooth=([+-]?\d+\.\d+)", p_out),
            "reassoc": grab_f(r"\[HOST-S4\].*?smooth=([+-]?\d+\.\d+)", p_out),
            "rogue_ap": grab_f(r"\[HOST-S5\].*?smooth=([+-]?\d+\.\d+)", p_out),
            "evil_twin": grab_f(r"\[HOST-S6\].*?smooth=([+-]?\d+\.\d+)", p_out),
        },
    }


def run_qemu_benchmark(
    repo_root: Path,
    idf_path: Path,
    idf_env: dict[str, str],
    idf_py_exe: str,
    qemu_bin: str,
    logs_dir: Path,
    tmp_dir: Path,
    icount_shift: int | None = 0,
) -> dict[str, Any]:
    app_dir = repo_root / "firmware" / "tests" / "qemu_bench_app"
    build_dir = tmp_dir / "qemu_bench_build"
    idf_py = str(idf_path / "tools" / "idf.py")

    subprocess.run(
        [idf_py_exe, idf_py, "-C", str(app_dir), "-B", str(build_dir), "-D", "IDF_TARGET=esp32s3",
         "-D", f"SDKCONFIG={build_dir / 'sdkconfig'}", "build"],
        env=idf_env,
        check=True,
    )

    flash_img = build_dir / "qemu_flash_4mb.bin"
    subprocess.run(
        [
            idf_py_exe,
            "-m",
            "esptool",
            "--chip",
            "esp32s3",
            "merge_bin",
            "-o",
            str(flash_img),
            "--fill-flash-size",
            "4MB",
            "0x0",
            str(build_dir / "bootloader" / "bootloader.bin"),
            "0x8000",
            str(build_dir / "partition_table" / "partition-table.bin"),
            "0x10000",
            str(build_dir / "ewids_qemu_bench.bin"),
        ],
        env=idf_env,
        check=True,
    )

    qemu_cmd = [
        qemu_bin,
        "-nographic",
        "-machine",
        "esp32s3",
        "-drive",
        f"file={flash_img},if=mtd,format=raw",
        "-serial",
        "mon:stdio",
    ]
    # Without -icount, CCOUNT follows host wall-clock time and varies between runs.
    # With -icount shift=N every guest instruction advances virtual time by 2^N ns, so CCOUNT
    # becomes a deterministic function of the retired instruction count.
    if icount_shift is not None:
        qemu_cmd += ["-icount", f"shift={icount_shift}"]
    try:
        proc = subprocess.run(qemu_cmd, check=False, capture_output=True, text=True, timeout=40, env=idf_env)
        q_out = proc.stdout + "\n" + proc.stderr
        if proc.returncode:
            (logs_dir / "qemu_esp32s3_verify.log").write_text(q_out, encoding="utf8")
            raise RuntimeError(f"QEMU exited with {proc.returncode}")
    except subprocess.TimeoutExpired as exc:
        out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        q_out = out_s + "\n" + err_s

    (logs_dir / "qemu_esp32s3_verify.log").write_text(q_out, encoding="utf-8")

    def gi(pat: str) -> int | None:
        m = re.search(pat, q_out)
        return int(m.group(1)) if m else None

    def gf(pat: str) -> float | None:
        m = re.search(pat, q_out)
        return float(m.group(1)) if m else None

    s16_ok = bool(re.search(r"\[EWIDS-SIMD-CHECK\].*?XTENSA_LX7_PIE_128B.*?S16-16:.*?BitExact=PASS", q_out))
    s8_ok = bool(re.search(r"\[EWIDS-SIMD-CHECK\]\s+S8-16\s*:.*?BitExact=PASS", q_out))
    tv_ok = bool(re.search(r"\[EWIDS-TV-PARITY\].*?->\s*PASS", q_out))
    cal_ok = bool(re.search(r"\[EWIDS-CAL-PROFILE\].*?->\s*PASS", q_out))
    journal_ok = bool(re.search(r"\[EWIDS-ALERT-LOG\].*?->\s*PASS", q_out))
    reject_ok = bool(re.search(r"\[EWIDS-REJECT-NVS\].*?->\s*PASS", q_out))
    window_ssid_ok = bool(re.search(r"\[EWIDS-WINDOW-SSID\].*?->\s*PASS", q_out))
    if not (s16_ok and s8_ok and tv_ok and cal_ok and journal_ok and reject_ok and window_ssid_ok):
        raise RuntimeError(f"QEMU verification check failed! Inspect {logs_dir / 'qemu_esp32s3_verify.log'}")

    return {
        "ccount_mode": "wall_clock" if icount_shift is None else f"icount_shift{icount_shift}",
        "s16_pie_bitexact": s16_ok,
        "s8_pie_bitexact": s8_ok,
        "tv_parity_pass": tv_ok,
        "calibration_profile_pass": cal_ok,
        "alert_log_pass": journal_ok,
        "rejection_storage_pass": reject_ok,
        "window_ssid_pass": window_ssid_ok,
        "microkernel_cycles": {
            "scale16": gi(r"1\.\s+Sym-log1p \+ Scale \(16-dim\)\s*:\s*(\d+)\s+cycles"),
            "fp32": gi(r"2\.\s+EWIDS-16 FP32\s*:\s*(\d+)\s+cycles"),
            "s16_scalar": gi(r"3\.\s+EWIDS-16 QAT INT16 Scalar\s*:\s*(\d+)\s+cycles"),
            "s16_simd": gi(r"4\.\s+EWIDS-16 QAT INT16 PIE SIMD\s*:\s*(\d+)\s+cycles"),
            "s16_simd_previous_kernel": gi(r"4b\.\s+INT16 PIE previous kernel\s*:\s*(\d+)\s+cycles"),
            "s8_scalar": gi(r"5\.\s+EWIDS-16 QAT INT8\s+Scalar\s*:\s*(\d+)\s+cycles"),
            "s8_simd": gi(r"6\.\s+EWIDS-16 QAT INT8\s+PIE SIMD\s*:\s*(\d+)\s+cycles"),
            "fft64_lut": gi(r"7\.\s+LUT Radix-2 FFT64\s*:\s*(\d+)\s+cycles"),
        },
        "dualcore_avg_cycles": {
            "dsp": gi(r"Avg Cycles Core 1 DSP\s*:\s*(\d+)\s+cycles"),
            "risk_gate": gi(r"Avg Cycles Risk Gate\s*:\s*(\d+)\s+cycles"),
            "fp32": gi(r"Avg Cycles EWIDS FP32\s*:\s*(\d+)\s+cycles"),
            "s16_scalar": gi(r"Avg Cycles EWIDS S16 Scal\s*:\s*(\d+)\s+cycles"),
            "s16_simd": gi(r"Avg Cycles EWIDS S16 SIMD\s*:\s*(\d+)\s+cycles"),
            "s8_scalar": gi(r"Avg Cycles EWIDS S8\s+Scal\s*:\s*(\d+)\s+cycles"),
            "s8_simd": gi(r"Avg Cycles EWIDS S8\s+SIMD\s*:\s*(\d+)\s+cycles"),
        },
        "total_core1_window_us": gf(r"Total Core 1 Window Time\s*:\s*([0-9.]+)\s*us"),
        "static_ctx_total_bytes": gi(r"Static Context Footprint\s*:.*?Total=(\d+)\s*B"),
        "sram_free_bytes": gi(r"Internal SRAM Free / Min\s*:\s*(\d+)\s*bytes"),
        "sram_min_bytes": gi(r"Internal SRAM Free / Min\s*:\s*\d+\s*bytes\s*/\s*(\d+)\s*bytes"),
    }


def run_production_idf_build(
    repo_root: Path,
    idf_path: Path,
    idf_env: dict[str, str],
    idf_py_exe: str,
    logs_dir: Path,
    tmp_dir: Path,
) -> dict[str, Any]:
    fw_dir = repo_root / "firmware"
    build_dir = tmp_dir / "prod_firmware_build"
    idf_py = str(idf_path / "tools" / "idf.py")

    b_proc = subprocess.run(
        [idf_py_exe, idf_py, "-C", str(fw_dir), "-B", str(build_dir), "-D", "IDF_TARGET=esp32s3",
         "-D", f"SDKCONFIG={build_dir / 'sdkconfig'}", "build"],
        env=idf_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if b_proc.returncode:
        failure_log = logs_dir / "idf_firmware_build_failure.log"
        failure_log.write_text(b_proc.stdout + "\n" + b_proc.stderr, encoding="utf-8")
        raise RuntimeError(f"ESP-IDF production build failed. See {failure_log}")
    sz_proc = subprocess.run(
        [idf_py_exe, idf_py, "-C", str(fw_dir), "-B", str(build_dir), "size"],
        env=idf_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    sc_proc = subprocess.run(
        [idf_py_exe, idf_py, "-C", str(fw_dir), "-B", str(build_dir), "size-components"],
        env=idf_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )

    def sanitize_log(text: str) -> str:
        # Strip host-specific directory prefixes so archived logs remain portable
        cleaned = text.replace(str(build_dir), "<BUILD_DIR>").replace(build_dir.as_posix(), "<BUILD_DIR>")
        cleaned = cleaned.replace(str(repo_root), "<REPO>").replace(repo_root.as_posix(), "<REPO>")
        cleaned = cleaned.replace(str(idf_path), "<IDF_PATH>").replace(idf_path.as_posix(), "<IDF_PATH>")
        cleaned = re.sub(r"[A-Za-z]:[/\\][^\s\"']+[/\\](?:python_env|tools)[/\\]", "<IDF_TOOLS>/", cleaned)
        return cleaned

    log_text = sanitize_log(
        "=== IDF PRODUCTION BUILD SUMMARY ===\n"
        + "\n".join(b_proc.stdout.splitlines()[-25:])
        + "\n\n=== IDF SIZE ===\n"
        + sz_proc.stdout
        + "\n=== IDF SIZE-COMPONENTS ===\n"
        + sc_proc.stdout
    )
    (logs_dir / "idf_firmware_size.log").write_text(log_text, encoding="utf-8")

    bin_path = build_dir / "ewids_esp32s3.bin"
    app_bin_bytes = bin_path.stat().st_size if bin_path.exists() else 0

    m_diram = re.search(r"DIRAM\s+\S+\s+(\d+)\s+\S+\s+[\d.]+\s+\S+\s+\d+\s+\S+\s+(\d+)", sz_proc.stdout)
    m_flash_code = re.search(r"Flash Code\s+\S+\s+(\d+)", sz_proc.stdout)
    m_flash_ro = re.search(r"Flash Data\s+\S+\s+(\d+)", sz_proc.stdout)

    if not app_bin_bytes or not (m_diram and m_flash_code and m_flash_ro):
        raise RuntimeError(f"Missing firmware image or size metrics. Inspect {logs_dir / 'idf_firmware_size.log'}")
    return {
        "build_ok": True,
        "app_bin_bytes": app_bin_bytes,
        "app_bin_kb": round(app_bin_bytes / 1024.0, 2),
        "diram_used_bytes": int(m_diram.group(1)),
        "diram_total_bytes": int(m_diram.group(2)),
        "flash_code_bytes": int(m_flash_code.group(1)),
        "flash_rodata_bytes": int(m_flash_ro.group(1)),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Verify EWIDS-16 host C17, QEMU ESP32-S3, and production IDF build.")
    parser.add_argument("--cc", type=str, default=None, help="Host C17 compiler (or CC env var).")
    parser.add_argument("--idf-path", type=Path, default=None, help="ESP-IDF path (or IDF_PATH env var).")
    parser.add_argument("--idf-tools-path", type=Path, default=None, help="ESP-IDF tools dir (or IDF_TOOLS_PATH).")
    parser.add_argument("--idf-python-env", type=Path, default=None, help="ESP-IDF python env (or IDF_PYTHON_ENV_PATH).")
    parser.add_argument("--qemu-bin", type=str, default=None, help="Espressif qemu-system-xtensa path (or QEMU_BIN).")
    parser.add_argument("--skip-qemu", action="store_true")
    parser.add_argument("--skip-idf-build", action="store_true")
    parser.add_argument(
        "--artifacts-dir", type=Path,
        help="Copy the tested production binaries and flash arguments to a new directory.",
    )
    parser.add_argument("--scratch-dir", type=Path, default=None, help="Temporary build scratch directory.")
    parser.add_argument(
        "--icount-shift",
        type=int,
        default=-1,
        help="QEMU -icount shift. Default -1 keeps wall-clock CCOUNT; with this QEMU build, shift=0 stalls at boot and shift=auto is not deterministic.",
    )
    parser.add_argument("--logs-dir", type=Path)
    parser.add_argument(
        "--publish-json",
        type=Path,
        default=None,
        help="Optional path to write clean published verification JSON (omitting QEMU wall-clock cycle dicts).",
    )
    args = parser.parse_args(argv)
    if (args.publish_json or args.artifacts_dir) and (args.skip_qemu or args.skip_idf_build):
        parser.error("Exporting artifacts or a verification summary requires both QEMU and an ESP-IDF build.")

    repo_root = Path(__file__).resolve().parents[1]
    logs_dir = args.logs_dir.resolve() if args.logs_dir else repo_root / "results" / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    cc = find_executable(args.cc, "CC", ("gcc", "clang"))
    if not cc:
        raise RuntimeError("No C compiler found. Pass --cc or set CC.")

    idf_path_raw = args.idf_path or (Path(os.environ["IDF_PATH"]) if "IDF_PATH" in os.environ else None)
    idf_tools_raw = args.idf_tools_path or (Path(os.environ["IDF_TOOLS_PATH"]) if "IDF_TOOLS_PATH" in os.environ else None)
    idf_py_env_raw = args.idf_python_env or (Path(os.environ["IDF_PYTHON_ENV_PATH"]) if "IDF_PYTHON_ENV_PATH" in os.environ else None)
    qemu_bin = find_executable(args.qemu_bin, "QEMU_BIN", ("qemu-system-xtensa", "qemu-system-xtensa.exe"))

    if args.scratch_dir:
        args.scratch_dir.mkdir(parents=True, exist_ok=True)
    tmp_ctx = (
        tempfile.TemporaryDirectory(dir=str(args.scratch_dir))
        if args.scratch_dir
        else tempfile.TemporaryDirectory()
    )
    with tmp_ctx as tmp_str:
        tmp_dir = Path(tmp_str)
        summary: dict[str, Any] = {}

        print("[STAGE 0] Compiling and running Host C17 parity and edge tests...")
        summary["host_parity"] = run_host_tests(repo_root, cc, logs_dir, tmp_dir)
        print(
            f"[STAGE 0 OK] Parity={summary['host_parity']['parity_all_passed']} | "
            f"Edge={summary['host_parity']['edge_passed']}/{summary['host_parity']['edge_total']} | "
            f"max|S16-Py|={summary['host_parity']['max_err_s16']}"
        )

        if (not args.skip_qemu or not args.skip_idf_build) and idf_path_raw is None:
            raise RuntimeError("IDF_PATH is required for QEMU / production ESP-IDF build. Pass --idf-path or set IDF_PATH.")

        if idf_path_raw is not None:
            idf_env = build_idf_env(idf_path_raw, idf_tools_raw, idf_py_env_raw, tmp_dir)
            idf_py_exe = resolve_idf_python(idf_py_env_raw)

            if not args.skip_qemu:
                if not qemu_bin:
                    raise RuntimeError("qemu-system-xtensa not found. Pass --qemu-bin or set QEMU_BIN.")
                print("[STAGE 1] Building and executing QEMU ESP32-S3 Xtensa LX7 PIE SIMD benchmark...")
                summary["qemu"] = run_qemu_benchmark(
                    repo_root, idf_path_raw, idf_env, idf_py_exe, qemu_bin, logs_dir, tmp_dir,
                    icount_shift=None if args.icount_shift < 0 else args.icount_shift,
                )
                mc = summary["qemu"]["microkernel_cycles"]
                print(
                    f"[STAGE 1 OK] S16_PIE={mc['s16_simd']} cyc | FP32={mc['fp32']} cyc | "
                    f"FFT64_LUT={mc['fft64_lut']} cyc | Core1_Win={summary['qemu']['total_core1_window_us']} us"
                )

            if not args.skip_idf_build:
                print("[STAGE 2] Building production ESP32-S3 firmware and measuring static footprint...")
                summary["idf_build"] = run_production_idf_build(repo_root, idf_path_raw, idf_env, idf_py_exe, logs_dir, tmp_dir)
                ib = summary["idf_build"]
                print(
                    f"[STAGE 2 OK] Binary={ib['app_bin_kb']} KB | "
                    f"DIRAM={ib['diram_used_bytes']}/{ib['diram_total_bytes']} B"
                )

        if args.artifacts_dir:
            built = tmp_dir / "prod_firmware_build"
            files = ("bootloader/bootloader.bin", "partition_table/partition-table.bin",
                     "ewids_esp32s3.bin", "flash_args")
            for name in files:
                if not (built / name).stat().st_size:
                    raise RuntimeError(f"Empty release artifact: {name}")
            args.artifacts_dir.mkdir(parents=True, exist_ok=False)
            for name in files:
                dest = args.artifacts_dir / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(built / name, dest)

        out_json = logs_dir / "verification_summary.json"
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[DONE] Verification summary written to {out_json}")

        if args.publish_json:
            published: dict[str, Any] = {}
            if "host_parity" in summary:
                published["host_parity"] = summary["host_parity"]
            if "idf_build" in summary:
                published["idf_build"] = summary["idf_build"]
            if "qemu" in summary:
                q = summary["qemu"]
                published["qemu"] = {
                    k: q[k]
                    for k in (
                        "s16_pie_bitexact",
                        "s8_pie_bitexact",
                        "tv_parity_pass",
                        "calibration_profile_pass",
                        "alert_log_pass",
                        "rejection_storage_pass",
                        "window_ssid_pass",
                    )
                }
            pub_path = args.publish_json.resolve()
            pub_path.parent.mkdir(parents=True, exist_ok=True)
            pub_path.write_text(json.dumps(published, indent=2) + "\n", encoding="utf-8")
            print(f"[DONE] Clean published verification JSON written to {pub_path}")


if __name__ == "__main__":
    main()
