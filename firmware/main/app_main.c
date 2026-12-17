/*
 * EWIDS-16 Production Firmware for ESP32-S3
 * Passive Dual-Core 2.4 GHz IEEE 802.11 Intrusion Detection Sensor
 *
 * Core 0 (PRO_CPU): Passive Wi-Fi promiscuous callback -> Layer-2 parser -> 512-slot SPSC ring.
 * Core 1 (APP_CPU): Multi-BSSID DSP front-end (Median + Mobility-Safe Dual-IIR + LUT FFT64 + Haar DWT),
 *                   EWIDS-16 FP32 two-row engine, risk-gated NVS calibration,
 *                   RTOS CPU/SRAM/Stack/Thermal telemetry, OLED/LED/Buzzer UX task.
 */

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"

#include "alert_io.h"
#include "alert_store.h"
#include "board_config.h"
#include "ewids_engine.h"
#include "ewids_fp32.h"
#include "nvs_store.h"
#include "oled_ui.h"
#include "serial_cli.h"
#include "wifi_sniffer.h"

/* EWIDS_FW_VERSION is provided by the ESP-IDF build. */
#define EWIDS_REPLAY_IDLE_TIMEOUT_US 30000000LL

typedef struct {
    char              attack_name[16];
    char              mac_str[18];
    char              ssid[EWIDS_SSID_MAX_LEN + 1U];
    float             smooth_score;
    float             infer_us;
    float             die_temp_c;
    float             cpu_pct;
    float             ram_pct;
    uint32_t          win_idx;
    uint32_t          pkt_count;
    uint8_t           channel;
    uint8_t           active_aps;
    uint8_t           dwell_lock;
    uint16_t          cal_clean_wins;
    uint16_t          cal_target_wins;
    ewids_cal_state_t cal_state;
    ewids_run_mode_t  run_mode;
} ewids_ui_snapshot_t;

static ewids_ringbuf_t g_ringbuf;
static ewids_dsp_ctx_t g_dsp_ctx;
static ewids_dsp_ctx_t g_replay_cal_ctx;
static ewids_ssid_cache_t g_ssids;
static uint64_t g_live_epoch_us;

static TaskHandle_t g_core1_task_hdl = NULL;
static TaskHandle_t g_ux_task_hdl    = NULL;

static portMUX_TYPE        g_ui_mux      = portMUX_INITIALIZER_UNLOCKED;
static ewids_buzzer_cue_t  g_pending_cue = EWIDS_CUE_NONE;
static ewids_ui_snapshot_t g_ui_snap     = {
    .attack_name     = "SAFE",
    .mac_str         = "00:00:00:00:00:00",
    .smooth_score    = 0.0f,
    .infer_us        = 0.0f,
    .die_temp_c      = NAN,
    .cpu_pct         = NAN,
    .ram_pct         = 0.0f,
    .win_idx         = 0U,
    .pkt_count       = 0U,
    .channel         = EWIDS_CFG_INIT_CHANNEL,
    .active_aps      = 0U,
    .cal_clean_wins  = 0U,
    .cal_target_wins = EWIDS_CFG_COLD_CAL_WINS,
    .cal_state       = EWIDS_CAL_RUNNING,
    .run_mode        = EWIDS_MODE_LIVE_RF
};

static uint8_t          g_hop_slot_idx          = 0U;
static uint8_t          g_hop_dwell_counter     = 0U;
static uint8_t          g_hop_dwell_target      = EWIDS_CFG_HOP_DWELL_WINS;
static uint8_t          g_current_channel       = EWIDS_CFG_INIT_CHANNEL;
static bool             g_hop_enabled           = true;
static uint8_t          g_dwell_lock_wins       = 0U;
/* Core 1 owns the record. The display takes a copy under g_ui_mux. */
static ewids_reject_info_t g_last_reject;
static bool g_reject_saved;

static bool             g_nvs_save_pending      = false;
static bool             g_cal_request_pending   = false;
static uint32_t         g_cal_request_wins      = 40U;
static float            g_die_temp_c            = NAN;
static uint32_t         g_led_alert_hold_ticks  = 0U;
static uint32_t         g_led_reject_hold_ticks = 0U;
static uint32_t         g_led_fitok_hold_ticks  = 0U;
static bool             g_alert_muted           = false;
#ifdef CONFIG_EWIDS_OLED_ALWAYS_ON
static bool             g_oled_always_on        = true;
#else
static bool             g_oled_always_on        = false;
#endif
static bool             g_live_telemetry_enabled = true;
static uint8_t          g_siren_style           = 1U;
static ewids_run_mode_t g_run_mode              = EWIDS_MODE_LIVE_RF;
static uint8_t          g_live_consec_alerts    = 0U;
static float            g_replay_prev_score     = 0.0f;
static bool             g_replay_has_prev       = false;
static bool             g_replay_cal_active     = false;
static int64_t          g_replay_last_rx_us     = 0;

static void format_mac_str(const uint8_t m[6], char out[18]) {
    snprintf(out, 18, "%02X:%02X:%02X:%02X:%02X:%02X",
             m[0], m[1], m[2], m[3], m[4], m[5]);
}

static bool mac_is_unset(const char* mac_str) {
    return mac_str[0] == '\0' || strcmp(mac_str, "00:00:00:00:00:00") == 0;
}

static void format_json_float(float value, char out[16]) {
    if (isfinite(value)) snprintf(out, 16, "%.1f", (double)value);
    else memcpy(out, "null", 5U);
}

/* Internal heap in use, as a percentage of the internal heap size. */
static float internal_ram_used_pct(void) {
    size_t total = heap_caps_get_total_size(MALLOC_CAP_INTERNAL);
    size_t free_b = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    return (total > 0U) ? 100.0f * (1.0f - (float)free_b / (float)total) : 0.0f;
}

static void post_cue(ewids_buzzer_cue_t cue) {
    taskENTER_CRITICAL(&g_ui_mux);
    g_pending_cue = cue;
    taskEXIT_CRITICAL(&g_ui_mux);
}

/* Compute per-core CPU utilization (%) from FreeRTOS IDLE0/IDLE1 runtime deltas */
static void sample_core_cpu_pct(float* out_cpu0_pct, float* out_cpu1_pct) {
    *out_cpu0_pct = NAN;
    *out_cpu1_pct = NAN;
#if defined(CONFIG_FREERTOS_GENERATE_RUN_TIME_STATS) && defined(CONFIG_FREERTOS_USE_TRACE_FACILITY)
    static uint32_t s_prev_total = 0U;
    static uint32_t s_prev_idle0 = 0U;
    static uint32_t s_prev_idle1 = 0U;
    static bool     s_init       = false;

    TaskStatus_t tasks[24];
    uint32_t total_rt = 0U;
    UBaseType_t n = uxTaskGetSystemState(tasks, 24, &total_rt);
    uint32_t idle0 = 0U, idle1 = 0U;
    bool found0 = false, found1 = false;
    for (UBaseType_t i = 0; i < n; ++i) {
        if (strcmp(tasks[i].pcTaskName, "IDLE0") == 0) {
            idle0 = tasks[i].ulRunTimeCounter;
            found0 = true;
        } else if (strcmp(tasks[i].pcTaskName, "IDLE1") == 0) {
            idle1 = tasks[i].ulRunTimeCounter;
            found1 = true;
        }
    }
    if (!found0 || !found1) {
        s_init = false;
        return;
    }
    if (s_init) {
        uint32_t dt = total_rt - s_prev_total;
        if (dt > 0U) {
            uint32_t di0 = idle0 - s_prev_idle0;
            uint32_t di1 = idle1 - s_prev_idle1;
            float u0 = 100.0f * (1.0f - (float)di0 / (float)dt);
            float u1 = 100.0f * (1.0f - (float)di1 / (float)dt);
            *out_cpu0_pct = (u0 < 0.0f) ? 0.0f : ((u0 > 100.0f) ? 100.0f : u0);
            *out_cpu1_pct = (u1 < 0.0f) ? 0.0f : ((u1 > 100.0f) ? 100.0f : u1);
        }
    }
    s_prev_total = total_rt;
    s_prev_idle0 = idle0;
    s_prev_idle1 = idle1;
    s_init       = true;
#endif
}

static bool g_wake_requested;
static uint32_t g_boot_presses;

static const char* rejection_label(uint32_t flags) {
    if (flags & EWIDS_UNCLEAN_DEAUTH_DISAS)  return "DEAUTH / DISASSOC";
    if (flags & EWIDS_UNCLEAN_SSID_CLONE)    return "SHARED SSID";
    if (flags & EWIDS_UNCLEAN_TSF_REWIND)    return "TSF REWIND";
    if (flags & EWIDS_UNCLEAN_IE_LENGTH)     return "IE LENGTH CHANGE";
    if (flags & EWIDS_UNCLEAN_PMF_DOWNGRADE) return "PMF CHANGE";
    if (flags & EWIDS_UNCLEAN_RSSI_JUMP)     return "RSSI CHANGE";
    if (flags & EWIDS_UNCLEAN_RSN_MISMATCH)  return "RSN MISMATCH";
    if (flags & EWIDS_UNCLEAN_EAPOL_ASYM)    return "EAPOL IMBALANCE";
    if (flags & EWIDS_UNCLEAN_RISK_GATE)     return "HIGH SCORE";
    return "CHECK CHANNEL";
}

static void render_rejection(const ewids_reject_info_t* info, bool saved) {
    char counts[24], detail[24], flags[24];
    snprintf(counts, sizeof(counts), "CLEAN %u/%u", (unsigned)info->clean, (unsigned)info->target);
    snprintf(detail, sizeof(detail), "BAD %u   LAST CH %u", (unsigned)info->bad, (unsigned)info->channel);
    snprintf(flags, sizeof(flags), "ALL FLAGS 0x%03X", (unsigned)info->seen_flags);
    const char* rows[8] = {
        "CALIBRATION REJECTED", counts, detail, "LAST WINDOW:",
        rejection_label(info->last_flags), flags,
        info->restored ? "PREVIOUS PROFILE" : "TRAINING DEFAULTS",
        saved ? "DIAGNOSTIC SAVED" : "DIAGNOSTIC RAM ONLY"
    };
    ewids_oled_render_rows(rows);
}

static void cli_wake(void) {
    taskENTER_CRITICAL(&g_ui_mux);
    g_wake_requested = true;
    taskEXIT_CRITICAL(&g_ui_mux);
    puts("@EWIDS_EVT:{\"evt\":\"OLED_WAKE\"}");
    fflush(stdout);
}

static void ux_peripherals_task(void* arg) {
    (void)arg;
    uint32_t           tick             = 0U;
    uint32_t           siren_tick       = 0U;
    int64_t            btn_down_since   = -1;
    const int64_t      wake_us          = CONFIG_EWIDS_OLED_WAKE_SECONDS * 1000000LL;
    int64_t            oled_awake_until = esp_timer_get_time() + wake_us;
    int64_t next_probe_us = 2000000LL;
    bool               long_press_fired = false;
    ewids_buzzer_cue_t active_cue       = EWIDS_CUE_NONE;
    uint8_t            cue_step         = 0U;

    while (1) {
        if (!ewids_oled_is_ready() && esp_timer_get_time() >= next_probe_us) {
            if (ewids_oled_reconnect()) oled_awake_until = esp_timer_get_time() + wake_us;
            next_probe_us = esp_timer_get_time() + 5000000LL;
        }
        tick++;
        const int64_t button_sample_us = esp_timer_get_time();
        if (ewids_io_read_button() == 0) {
            if (btn_down_since < 0) {
                btn_down_since = button_sample_us;
                taskENTER_CRITICAL(&g_ui_mux);
                g_boot_presses++;
                g_wake_requested = true;
                taskEXIT_CRITICAL(&g_ui_mux);
            }
            if (button_sample_us - btn_down_since >= 2500000LL && !long_press_fired) {
                long_press_fired = true;
                taskENTER_CRITICAL(&g_ui_mux);
                g_cal_request_wins    = 40U;
                g_cal_request_pending = true;
                g_alert_muted         = false;
                taskEXIT_CRITICAL(&g_ui_mux);
                post_cue(EWIDS_CUE_CAL_START);
            }
        } else if (btn_down_since >= 0) {
            if (button_sample_us - btn_down_since >= 20000LL && !long_press_fired) {
                taskENTER_CRITICAL(&g_ui_mux);
                const bool alarm_sounding = g_led_alert_hold_ticks && !g_alert_muted;
                if (alarm_sounding) g_alert_muted = true;
                taskEXIT_CRITICAL(&g_ui_mux);
                if (alarm_sounding) post_cue(EWIDS_CUE_MUTE);
                else oled_awake_until = button_sample_us + wake_us;
            }
            btn_down_since   = -1;
            long_press_fired = false;
        }

        ewids_ui_snapshot_t snap;
        ewids_buzzer_cue_t  new_cue;
        uint32_t            hold_atk, hold_rej, hold_fitok;
        bool                muted, replay_cal, oled_always;
        uint8_t             siren_style, dwell_lock;

        taskENTER_CRITICAL(&g_ui_mux);
        bool wake = g_wake_requested;
        g_wake_requested = false;
        snap          = g_ui_snap;
        const ewids_reject_info_t rejected = g_last_reject;
        const bool reject_saved = g_reject_saved;
        new_cue       = g_pending_cue;
        g_pending_cue = EWIDS_CUE_NONE;
        replay_cal    = g_replay_cal_active;
        hold_atk      = g_led_alert_hold_ticks;
        hold_rej      = g_led_reject_hold_ticks;
        hold_fitok    = g_led_fitok_hold_ticks;
        muted         = g_alert_muted;
        oled_always   = g_oled_always_on;
        siren_style   = g_siren_style;
        dwell_lock    = snap.dwell_lock;

        if (hold_rej > 0U) {
            g_led_reject_hold_ticks = hold_rej - 1U;
        } else if (hold_fitok > 0U) {
            g_led_fitok_hold_ticks = hold_fitok - 1U;
        } else if (hold_atk > 0U &&
                   !(snap.cal_state == EWIDS_CAL_RUNNING && (snap.run_mode == EWIDS_MODE_LIVE_RF || replay_cal))) {
            g_led_alert_hold_ticks = hold_atk - 1U;
        }
        taskEXIT_CRITICAL(&g_ui_mux);

        if (new_cue != EWIDS_CUE_NONE) {
            active_cue = new_cue;
            cue_step   = 0U;
        }

        bool     buz_on   = false;
        uint32_t buz_freq = EWIDS_BUZZER_FREQ_HIGH_HZ;
        uint8_t  led_r    = 255U, led_b = 0U;

        if (active_cue != EWIDS_CUE_NONE) {
            siren_tick = 0U;
            switch (active_cue) {
                case EWIDS_CUE_MUTE:
                    if (cue_step < 3U) { buz_on = true; buz_freq = 2200U; }
                    else               { active_cue = EWIDS_CUE_NONE; }
                    break;
                case EWIDS_CUE_CAL_START:
                    if (cue_step < 3U)                        { buz_on = true; buz_freq = 2000U; }
                    else if (cue_step >= 4U && cue_step < 7U) { buz_on = true; buz_freq = 2650U; }
                    else if (cue_step >= 7U)                  { active_cue = EWIDS_CUE_NONE; }
                    break;
                case EWIDS_CUE_CAL_OK:
                    if (cue_step < 5U)       { buz_on = true;  buz_freq = 2093U; }
                    else if (cue_step < 7U)  { buz_on = false; }
                    else if (cue_step < 12U) { buz_on = true;  buz_freq = 2637U; }
                    else if (cue_step < 14U) { buz_on = false; }
                    else if (cue_step < 19U) { buz_on = true;  buz_freq = 3136U; }
                    else                     { active_cue = EWIDS_CUE_NONE; }
                    break;
                case EWIDS_CUE_CAL_REJECT:
                    if (cue_step < 24U) { buz_on = ((cue_step % 8U) < 4U); buz_freq = 1600U; }
                    else                { active_cue = EWIDS_CUE_NONE; }
                    break;
                default:
                    active_cue = EWIDS_CUE_NONE;
                    break;
            }
            if (active_cue != EWIDS_CUE_NONE) cue_step++;
        } else if (hold_atk > 0U && !muted) {
            if (siren_style == 2U) {
                uint32_t ph = siren_tick % 110U;
                buz_on = true;
                if (ph < 50U)      { buz_freq = 520U + (1960U * ph) / 49U; led_r = (uint8_t)(40U + (215U * ph) / 49U); }
                else if (ph < 60U) { buz_freq = 2480U; led_r = 255U; }
                else               { uint32_t dn = ph - 60U; buz_freq = 2480U - (1960U * dn) / 49U; led_r = (uint8_t)(255U - (215U * dn) / 49U); }
            } else if (siren_style == 3U) {
                uint32_t ph = siren_tick % 30U;
                buz_on   = true;
                buz_freq = (ph < 15U) ? 1850U : 2480U;
                led_r    = (ph < 15U) ? 255U : 0U;
                led_b    = (ph < 15U) ? 0U : 180U;
            } else {
                uint32_t ph = siren_tick % 42U;
                if (ph < 28U)      { buz_on = true; buz_freq = 650U + (1900U * ph * ph) / (27U * 27U); led_r = (uint8_t)(30U + (225U * ph) / 27U); }
                else if (ph < 34U) { buz_on = true; buz_freq = 2550U; led_r = 255U; }
                else               { buz_on = false; led_r = 0U; led_b = 40U; }
            }
            siren_tick++;
        } else {
            siren_tick = 0U;
        }
        ewids_io_set_buzzer(buz_on, buz_freq);

        char row_source[24], row_status[24], row_bssid_label[24], row_bssid[24], row_load[24], row_temp[24];
        char row_ssid[22] = "", row_ssid_cont[22] = "";
        char line_detail[48];
        if (wake) {
            if (!ewids_oled_is_ready()) (void)ewids_oled_reconnect();
            ewids_oled_refresh();
            oled_awake_until = esp_timer_get_time() + wake_us;
        }
        if (snap.run_mode == EWIDS_MODE_LIVE_RF) {
            snprintf(row_source, sizeof(row_source), "EWIDS-16  CH: %u", (unsigned)snap.channel);
        } else {
            snprintf(row_source, sizeof(row_source), "EWIDS-16");
        }
        /* 21 characters per row on a 128 px wide display, so CPU and RAM share one row. */
        if (isfinite(snap.cpu_pct)) {
            snprintf(row_load, sizeof(row_load), "CPU:%4.1f%% RAM:%4.1f%%", (double)snap.cpu_pct, (double)snap.ram_pct);
        } else {
            snprintf(row_load, sizeof(row_load), "CPU: -- RAM:%4.1f%%", (double)snap.ram_pct);
        }
        /* The calibrated samples vary in whole-degree steps. Show the nearest degree. */
        if (isfinite(snap.die_temp_c)) {
            snprintf(row_temp, sizeof(row_temp), "TEMPERATURE: %ld C", lroundf(snap.die_temp_c));
        } else {
            snprintf(row_temp, sizeof(row_temp), "TEMP: UNAVAILABLE");
        }
        row_bssid_label[0] = '\0';
        row_bssid[0]       = '\0';

        typedef enum { SCREEN_MAIN, SCREEN_CAL_RUNNING, SCREEN_CAL_SAVED, SCREEN_CAL_REJECTED } screen_t;
        screen_t screen = SCREEN_MAIN;

        if (hold_rej > 0U) {
            ewids_io_set_rgb(((tick % 16U) < 8U) ? 180U : 0U, 0U, ((tick % 16U) < 8U) ? 180U : 0U);
            screen = SCREEN_CAL_REJECTED;
        } else if (hold_fitok > 0U) {
            ewids_io_set_rgb(0U, 96U, 32U);
            screen = SCREEN_CAL_SAVED;
        } else if (snap.cal_state == EWIDS_CAL_RUNNING && (snap.run_mode == EWIDS_MODE_LIVE_RF || replay_cal)) {
            ewids_io_set_rgb(0U, ((tick >> 3) & 1U) ? 28U : 0U, ((tick >> 3) & 1U) ? 64U : 0U);
            screen = SCREEN_CAL_RUNNING;
        } else if (hold_atk > 0U) {
            if (!muted) ewids_io_set_rgb(led_r, 0U, led_b);
            else        ewids_io_set_rgb(64U, 0U, 0U);
            snprintf(row_status, sizeof(row_status), "STATUS: ABNORMAL");
        } else {
            if (dwell_lock > 0U) {
                uint8_t lv = ((tick >> 3) & 1U) ? 64U : 18U;
                ewids_io_set_rgb(lv, (uint8_t)(lv / 3U), 0U);
            } else {
                ewids_io_set_rgb(0U, 28U, 0U);
            }
            snprintf(row_status, sizeof(row_status), "STATUS: IDLE");
        }
        if (snap.run_mode == EWIDS_MODE_LIVE_RF && hold_atk > 0U) {
            snprintf(row_bssid_label, sizeof(row_bssid_label), "BSSID:");
            snprintf(row_bssid, sizeof(row_bssid), "%s", mac_is_unset(snap.mac_str) ? "UNKNOWN" : snap.mac_str);
            const char* ssid = snap.ssid[0] ? snap.ssid : "UNKNOWN";
            snprintf(row_ssid, sizeof(row_ssid), "SSID: %.15s", ssid);
            if (strlen(ssid) > 15U) snprintf(row_ssid_cont, sizeof(row_ssid_cont), "%.17s", ssid + 15U);
        }

        if (hold_atk > 0U || hold_rej > 0U || hold_fitok > 0U || screen == SCREEN_CAL_RUNNING) {
            oled_awake_until = button_sample_us + wake_us;
        }
        bool show_panel = oled_always || button_sample_us < oled_awake_until;
        if (!show_panel) {
            ewids_oled_sleep();
        } else if (screen == SCREEN_CAL_RUNNING) {
            unsigned target = (snap.cal_target_wins > 0U) ? snap.cal_target_wins : 1U;
            int pct = (int)((100U * (unsigned)snap.cal_clean_wins) / target);
            snprintf(line_detail, sizeof(line_detail), "%u/%u WINDOWS  %u APS",
                     (unsigned)snap.cal_clean_wins, target, (unsigned)snap.active_aps);
            ewids_oled_render_splash("EWIDS-16", "LEARNING NETWORK...", pct, line_detail, row_source);
        } else if (screen == SCREEN_CAL_SAVED) {
            snprintf(line_detail, sizeof(line_detail), "%u APS PROFILED", (unsigned)snap.active_aps);
            ewids_oled_render_splash("EWIDS-16", "SETUP COMPLETE", 100, line_detail, "MONITORING STARTED");
        } else if (screen == SCREEN_CAL_REJECTED) {
            if (snap.run_mode == EWIDS_MODE_LIVE_RF && rejected.bad) {
                render_rejection(&rejected, reject_saved);
            } else {
                ewids_oled_render_splash("EWIDS-16", "CALIBRATION REJECTED", -1, "CHANNEL NOT CLEAN",
                                        "FALLBACK PROFILE");
            }
        } else {
            const char* const rows[8] = {
                row_source, row_status, row_bssid_label, row_bssid, row_ssid, row_ssid_cont, row_load, row_temp
            };
            ewids_oled_render_rows(rows);
        }

        vTaskDelay(pdMS_TO_TICKS(20));
    }
}

static void handle_replay_window(const float x16[EWIDS_DIM], uint32_t win_id) {
    ewids_window_result_t res;
    ewids_cal_state_t cal_st = EWIDS_CAL_LOCKED_CLEAN;
    uint16_t cal_clean = 0U, cal_tgt = 0U;

    if (g_run_mode != EWIDS_MODE_REPLAY_UART) {
        printf("@EWIDS_EVT:{\"evt\":\"RWIN_WRONG_MODE\"}\n");
        fflush(stdout);
        return;
    }
    g_replay_last_rx_us = esp_timer_get_time();

    if (g_replay_cal_active) {
        ewids_cal_state_t prev_st = g_replay_cal_ctx.cal_state;
        ewids_eval_replay_cal_step(&g_replay_cal_ctx, x16, win_id, &res);
        cal_st    = g_replay_cal_ctx.cal_state;
        cal_clean = (uint16_t)g_replay_cal_ctx.cal_clean_wins;
        cal_tgt   = (uint16_t)g_replay_cal_ctx.cal_target_wins;

        if (prev_st == EWIDS_CAL_RUNNING && cal_st == EWIDS_CAL_REJECTED_CONTAMINATED) {
            taskENTER_CRITICAL(&g_ui_mux);
            g_led_reject_hold_ticks = 175U;
            g_led_alert_hold_ticks  = 0U;
            g_alert_muted           = false;
            taskEXIT_CRITICAL(&g_ui_mux);
            post_cue(EWIDS_CUE_CAL_REJECT);
        } else if (prev_st == EWIDS_CAL_RUNNING && cal_st == EWIDS_CAL_LOCKED_CLEAN) {
            taskENTER_CRITICAL(&g_ui_mux);
            g_led_fitok_hold_ticks = 150U;
            taskEXIT_CRITICAL(&g_ui_mux);
            post_cue(EWIDS_CUE_CAL_OK);
        } else {
            taskENTER_CRITICAL(&g_ui_mux);
            if (g_led_reject_hold_ticks == 0U && res.is_alert) g_led_alert_hold_ticks = 20U;
            else if (!res.is_alert && g_led_alert_hold_ticks == 0U) g_alert_muted = false;
            taskEXIT_CRITICAL(&g_ui_mux);
        }
    } else {
        ewids_eval_feature_vector(x16, &g_replay_prev_score, &g_replay_has_prev,
                                  win_id, g_dsp_ctx.benchmark_all_backends, &res);
        taskENTER_CRITICAL(&g_ui_mux);
        if (res.is_alert) g_led_alert_hold_ticks = 20U;
        else if (g_led_alert_hold_ticks == 0U) g_alert_muted = false;
        taskEXIT_CRITICAL(&g_ui_mux);
    }

    static int64_t next_sample_us;
    static float cpu0 = NAN, cpu1 = NAN;
    if (esp_timer_get_time() >= next_sample_us) {
        sample_core_cpu_pct(&cpu0, &cpu1);
        if (!ewids_io_read_die_temp_c(&g_die_temp_c)) g_die_temp_c = NAN;
        next_sample_us = esp_timer_get_time() + 900000;
    }
    char t[16], a[16], b[16];
    format_json_float(g_die_temp_c, t);
    format_json_float(cpu0, a);
    format_json_float(cpu1, b);
    float ram = internal_ram_used_pct();
    float infer_us = (float)res.cycles_fp32 / 240.0f;
    taskENTER_CRITICAL(&g_ui_mux);
    snprintf(g_ui_snap.attack_name, sizeof(g_ui_snap.attack_name), "%s", res.attack_name ? res.attack_name : "SAFE");
    g_ui_snap.smooth_score    = res.smooth_score;
    g_ui_snap.infer_us        = infer_us;
    g_ui_snap.cpu_pct = (cpu0 + cpu1) * 0.5f;
    g_ui_snap.ram_pct = ram;
    g_ui_snap.die_temp_c = g_die_temp_c;
    g_ui_snap.win_idx         = win_id;
    g_ui_snap.run_mode        = EWIDS_MODE_REPLAY_UART;
    g_ui_snap.cal_state       = cal_st;
    g_ui_snap.cal_clean_wins  = cal_clean;
    g_ui_snap.cal_target_wins = cal_tgt;
    taskEXIT_CRITICAL(&g_ui_mux);

    printf("@EWIDS_REPLAY:{\"win\":%" PRIu32 ",\"model\":\"EWIDS-16 FP32\",\"s_fp32\":%.9g,"
           "\"smooth\":%.9g,\"tau\":%.9g,\"alert\":%d,\"atk\":\"%s\","
           "\"cal\":\"%s\",\"cal_ok\":%u,\"cal_bad\":%u,"
           "\"c_fp32\":%" PRIu32 ",\"infer_us\":%.3f,"
           "\"temp_c\":%s,\"cpu0_pct\":%s,\"cpu1_pct\":%s,\"ram_pct\":%.1f,"
           "\"sram_kb\":%.1f,\"sram_min_kb\":%.1f,\"oled\":%d}\n",
           win_id, (double)res.raw_score, (double)res.smooth_score, (double)FP32_TAU,
           res.is_alert ? 1 : 0, res.attack_name ? res.attack_name : "SAFE",
           ewids_cal_state_name(cal_st),
           (unsigned)(g_replay_cal_active ? g_replay_cal_ctx.cal_clean_wins : 0U),
           (unsigned)(g_replay_cal_active ? g_replay_cal_ctx.cal_contaminated_wins : 0U),
           res.cycles_fp32, (double)infer_us, t, a, b, (double)ram,
           heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024.0,
           heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL) / 1024.0,
           (int)ewids_oled_is_ready());
    fflush(stdout);
}

static void resume_live(void) {
    if (g_run_mode != EWIDS_MODE_LIVE_RF) {
        g_live_epoch_us = (uint64_t)esp_timer_get_time();
        ewids_reset_rx_history(&g_dsp_ctx);
    }
    g_run_mode           = EWIDS_MODE_LIVE_RF;
    g_live_consec_alerts = 0U;
    taskENTER_CRITICAL(&g_ui_mux);
    g_replay_cal_active     = false;
    g_led_alert_hold_ticks  = 0U;
    g_led_reject_hold_ticks = 0U;
    g_alert_muted           = false;
    g_ui_snap.run_mode      = EWIDS_MODE_LIVE_RF;
    g_ui_snap.cal_state     = g_dsp_ctx.cal_state;
    taskEXIT_CRITICAL(&g_ui_mux);
}

static void cli_mode_live(void) {
    resume_live();
    printf("@EWIDS_EVT:{\"evt\":\"MODE_LIVE\"}\n");
    fflush(stdout);
}

static void cli_mode_replay(void) {
    if (g_run_mode == EWIDS_MODE_LIVE_RF) ewids_alert_store_finish();
    g_run_mode          = EWIDS_MODE_REPLAY_UART;
    g_replay_last_rx_us = esp_timer_get_time();
    g_replay_has_prev   = false;
    g_replay_prev_score = 0.0f;
    taskENTER_CRITICAL(&g_ui_mux);
    g_replay_cal_active     = false;
    g_led_alert_hold_ticks  = 0U;
    g_led_reject_hold_ticks = 0U;
    g_alert_muted           = false;
    g_ui_snap.run_mode      = EWIDS_MODE_REPLAY_UART;
    g_ui_snap.cal_state     = EWIDS_CAL_LOCKED_CLEAN;
    snprintf(g_ui_snap.attack_name, sizeof(g_ui_snap.attack_name), "READY");
    g_ui_snap.smooth_score  = 0.0f;
    taskEXIT_CRITICAL(&g_ui_mux);
    printf("@EWIDS_EVT:{\"evt\":\"MODE_REPLAY\"}\n");
    fflush(stdout);
}

static void cli_replay_reset(void) {
    if (g_run_mode == EWIDS_MODE_REPLAY_UART) g_replay_last_rx_us = esp_timer_get_time();
    g_replay_has_prev   = false;
    g_replay_prev_score = 0.0f;
    taskENTER_CRITICAL(&g_ui_mux);
    g_led_alert_hold_ticks = 0U;
    taskEXIT_CRITICAL(&g_ui_mux);
    printf("@EWIDS_EVT:{\"evt\":\"REPLAY_RESET\"}\n");
    fflush(stdout);
}

static void cli_replay_cal(uint32_t target_wins) {
    ewids_dsp_init(&g_replay_cal_ctx);
    g_replay_cal_ctx.calibrated = true;
    g_replay_cal_ctx.cal_state  = EWIDS_CAL_LOCKED_CLEAN;
    ewids_request_calibration(&g_replay_cal_ctx, target_wins);
    if (g_run_mode == EWIDS_MODE_LIVE_RF) ewids_alert_store_finish();
    g_run_mode = EWIDS_MODE_REPLAY_UART;
    g_replay_last_rx_us = esp_timer_get_time();
    taskENTER_CRITICAL(&g_ui_mux);
    g_replay_cal_active       = true;
    g_led_alert_hold_ticks    = 0U;
    g_led_reject_hold_ticks   = 0U;
    g_alert_muted             = false;
    g_ui_snap.run_mode        = EWIDS_MODE_REPLAY_UART;
    g_ui_snap.cal_state       = EWIDS_CAL_RUNNING;
    g_ui_snap.cal_clean_wins  = 0U;
    g_ui_snap.cal_target_wins = (uint16_t)target_wins;
    g_ui_snap.smooth_score    = 0.0f;
    taskEXIT_CRITICAL(&g_ui_mux);
    post_cue(EWIDS_CUE_CAL_START);
    printf("@EWIDS_EVT:{\"evt\":\"RCAL_STARTED\",\"target_wins\":%" PRIu32 "}\n", target_wins);
    fflush(stdout);
}

static void cli_cal_request(uint32_t target_wins) {
    resume_live();
    taskENTER_CRITICAL(&g_ui_mux);
    g_cal_request_wins    = target_wins;
    g_cal_request_pending = true;
    g_alert_muted         = false;
    taskEXIT_CRITICAL(&g_ui_mux);
    post_cue(EWIDS_CUE_CAL_START);
    printf("@EWIDS_EVT:{\"evt\":\"CAL_REQUESTED\",\"target_wins\":%" PRIu32 "}\n", target_wins);
    fflush(stdout);
}

static void cli_nvs_erase(void) {
    bool ok = ewids_nvs_erase_profile();
    if (ok) {
        taskENTER_CRITICAL(&g_ui_mux);
        g_last_reject = (ewids_reject_info_t){0};
        g_reject_saved = false;
        g_led_reject_hold_ticks = 0U;
        taskEXIT_CRITICAL(&g_ui_mux);
    }
    printf("@EWIDS_EVT:{\"evt\":\"NVS_ERASED\",\"ok\":%d}\n", ok ? 1 : 0);
    fflush(stdout);
}

static void cli_set_hop(bool enabled) {
    g_hop_enabled = enabled;
    printf("@EWIDS_EVT:{\"evt\":\"HOP_MODE\",\"hop\":%d,\"ch\":%u,\"dwell_wins\":%u}\n",
           enabled ? 1 : 0, (unsigned)g_current_channel, (unsigned)g_hop_dwell_target);
    fflush(stdout);
}

static bool switch_channel(uint8_t ch) {
    if (ch == g_current_channel) return true;
    esp_err_t result = ewids_sniffer_set_channel(ch);
    if (result != ESP_OK) {
        printf("@EWIDS_EVT:{\"evt\":\"CH_SWITCH_FAILED\",\"requested\":%u,\"err\":%d}\n",
               (unsigned)ch, (int)result);
        return false;
    }
    g_current_channel = ch;
    g_live_epoch_us = (uint64_t)esp_timer_get_time();
    g_live_consec_alerts = 0U;
    ewids_on_channel_hop(&g_dsp_ctx, ch);
    return true;
}

static void cli_set_channel(uint8_t ch) {
    if (!switch_channel(ch)) return;
    g_hop_enabled        = false;
    g_dwell_lock_wins    = 0U;
    g_hop_dwell_counter  = 0U;
    g_live_consec_alerts = 0U;
    printf("@EWIDS_EVT:{\"evt\":\"CH_LOCKED\",\"ch\":%u}\n", (unsigned)ch);
    fflush(stdout);
}

static void cli_set_dwell(uint8_t dwell_wins) {
    g_hop_dwell_target = dwell_wins;
    printf("@EWIDS_EVT:{\"evt\":\"DWELL_SET\",\"dwell_wins\":%u,\"dwell_ms\":%u}\n",
           (unsigned)dwell_wins, (unsigned)dwell_wins * 250U);
    fflush(stdout);
}

static void cli_set_oled(bool always_on) {
    taskENTER_CRITICAL(&g_ui_mux);
    g_oled_always_on = always_on;
    if (always_on) g_wake_requested = true;
    taskEXIT_CRITICAL(&g_ui_mux);
    printf("@EWIDS_EVT:{\"evt\":\"OLED_MODE\",\"always_on\":%d}\n", always_on ? 1 : 0);
    fflush(stdout);
}

static void cli_set_telemetry(bool enabled) {
    g_live_telemetry_enabled = enabled;
    printf("@EWIDS_EVT:{\"evt\":\"TELEM_MODE\",\"enabled\":%d,\"interval_windows\":%u}\n",
           enabled ? 1 : 0, (unsigned)CONFIG_EWIDS_TELEM_INTERVAL_WINDOWS);
    fflush(stdout);
}

static void cli_set_siren(uint8_t style) {
    taskENTER_CRITICAL(&g_ui_mux);
    g_siren_style = style;
    taskEXIT_CRITICAL(&g_ui_mux);
    printf("@EWIDS_EVT:{\"evt\":\"SIREN_STYLE\",\"style\":%u}\n", (unsigned)style);
    fflush(stdout);
}

static void cli_mute(void) {
    taskENTER_CRITICAL(&g_ui_mux);
    g_led_alert_hold_ticks = 0U;
    g_alert_muted          = true;
    taskEXIT_CRITICAL(&g_ui_mux);
    post_cue(EWIDS_CUE_MUTE);
    printf("@EWIDS_EVT:{\"evt\":\"MUTED\"}\n");
    fflush(stdout);
}

static void cli_buzz_test(void) {
    taskENTER_CRITICAL(&g_ui_mux);
    g_alert_muted = false;
    taskEXIT_CRITICAL(&g_ui_mux);
    post_cue(EWIDS_CUE_CAL_OK);
    printf("@EWIDS_EVT:{\"evt\":\"BUZZ_TEST\",\"ready\":%d}\n", ewids_io_buzzer_ready() ? 1 : 0);
    fflush(stdout);
}

/* Called only from the monitor task, outside the UI critical section. */
static void report_last_rejection(void) {
    const ewids_reject_info_t* r = &g_last_reject;
    if (!r->bad) return;
    printf("@EWIDS_EVT:{\"evt\":\"LAST_CAL_REJECT\",\"clean\":%u,\"target\":%u,\"bad\":%u,"
           "\"settled\":%" PRIu32 ",\"last_ch\":%u,\"last_flags\":%" PRIu32 ",\"seen_flags\":%" PRIu32 ","
           "\"reason\":\"%s\",\"restored\":%u,\"saved\":%d}\n",
           (unsigned)r->clean, (unsigned)r->target, (unsigned)r->bad, r->settled,
           (unsigned)r->channel, r->last_flags, r->seen_flags, rejection_label(r->last_flags),
           (unsigned)r->restored, g_reject_saved ? 1 : 0);
}

static void cli_status(void) {
    taskENTER_CRITICAL(&g_ui_mux);
    uint32_t presses = g_boot_presses;
    bool always = g_oled_always_on;
    taskEXIT_CRITICAL(&g_ui_mux);
    size_t free_sram = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t min_sram  = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
    char temp_json[16];
    format_json_float(g_die_temp_c, temp_json);
    printf("@EWIDS_EVT:{\"evt\":\"STATUS\",\"model\":\"EWIDS-16 FP32\",\"awake\":%d,\"always\":%d,\"presses\":%u,\"fw\":\"%s\",\"mode\":%d,\"oled\":%d,\"buzzer\":%d,"
           "\"ch\":%u,\"hop\":%d,\"dwell_wins\":%u,\"dwell_lock\":%u,"
           "\"cal\":\"%s\",\"aps\":%u,\"cal_clean\":%u,\"cal_bad\":%u,\"cal_shared\":%u,\"cal_settled\":%u,\"temp_c\":%s,\"sram_kb\":%.1f,\"sram_min_kb\":%.1f}\n",
           (int)ewids_oled_is_awake(), (int)always, (unsigned)presses,
           EWIDS_FW_VERSION, (int)g_run_mode, ewids_oled_is_ready() ? 1 : 0, ewids_io_buzzer_ready() ? 1 : 0,
           (unsigned)g_current_channel, g_hop_enabled ? 1 : 0, (unsigned)g_hop_dwell_target,
           (unsigned)g_dwell_lock_wins,
           ewids_cal_state_name(g_dsp_ctx.cal_state), (unsigned)g_dsp_ctx.bssid_count,
           (unsigned)g_dsp_ctx.cal_clean_wins, (unsigned)g_dsp_ctx.cal_contaminated_wins,
           (unsigned)g_dsp_ctx.cal_shared_wins, (unsigned)g_dsp_ctx.cal_settle_wins,
           temp_json, (double)free_sram / 1024.0, (double)min_sram / 1024.0);
    report_last_rejection();
    fflush(stdout);
}

static const ewids_cli_callbacks_t CLI_CBS = {
    .on_mode_live     = cli_mode_live,
    .on_mode_replay   = cli_mode_replay,
    .on_replay_reset  = cli_replay_reset,
    .on_replay_cal    = cli_replay_cal,
    .on_replay_window = handle_replay_window,
    .on_cal_request   = cli_cal_request,
    .on_nvs_erase     = cli_nvs_erase,
    .on_set_hop       = cli_set_hop,
    .on_set_channel   = cli_set_channel,
    .on_set_dwell     = cli_set_dwell,
    .on_set_oled      = cli_set_oled,
    .on_set_telemetry = cli_set_telemetry,
    .on_set_siren     = cli_set_siren,
    .on_mute          = cli_mute,
    .on_buzz_test     = cli_buzz_test,
    .on_wake          = cli_wake,
    .on_log           = ewids_alert_store_query,
    .on_status        = cli_status
};

static void core1_monitor_task(void* arg) {
    (void)arg;
    printf("[EWIDS] Core %d monitor online (EWIDS-16 FP32, dwell=%u wins = %u ms)\n",
           xPortGetCoreID(), (unsigned)g_hop_dwell_target, (unsigned)g_hop_dwell_target * 250U);

    bool twdt_ok = false;
#if defined(CONFIG_ESP_TASK_WDT_EN) && CONFIG_ESP_TASK_WDT_EN
    twdt_ok = (esp_task_wdt_add(NULL) == ESP_OK);
#endif

    static ewids_pkt_event_t win_buf[EWIDS_RING_CAPACITY];
    uint32_t win_idx = 0U;
    g_live_epoch_us = (uint64_t)esp_timer_get_time();
    uint64_t window_epoch = g_live_epoch_us;
    ewids_rx_window_t window = { .start_us = window_epoch, .channel = g_current_channel };
    uint32_t win_overflow_pkts = 0U, win_discarded_pkts = 0U;

    while (1) {
#if defined(CONFIG_ESP_TASK_WDT_EN) && CONFIG_ESP_TASK_WDT_EN
        if (twdt_ok) (void)esp_task_wdt_reset();
#else
        (void)twdt_ok;
#endif
        ewids_cli_poll(&CLI_CBS);

        if (g_run_mode == EWIDS_MODE_REPLAY_UART) {
            for (uint32_t i = 0; i < EWIDS_RING_CAPACITY && ewids_ring_pop(&g_ringbuf, NULL); ++i) { }
            if (esp_timer_get_time() - g_replay_last_rx_us >= EWIDS_REPLAY_IDLE_TIMEOUT_US) {
                printf("@EWIDS_EVT:{\"evt\":\"REPLAY_IDLE_TIMEOUT\"}\n");
                cli_mode_live();
            }
            vTaskDelay(pdMS_TO_TICKS(5));
            continue;
        }

        bool cal_req = false;
        uint32_t cal_wins = 40U;
        taskENTER_CRITICAL(&g_ui_mux);
        if (g_cal_request_pending) {
            cal_req               = true;
            cal_wins              = g_cal_request_wins;
            g_cal_request_pending = false;
            g_led_reject_hold_ticks = 0U;
            g_led_fitok_hold_ticks = 0U;
        }
        taskEXIT_CRITICAL(&g_ui_mux);
        if (cal_req) {
            ewids_alert_store_finish();
            g_live_consec_alerts = 0U;
            g_nvs_save_pending = true;
            /* Discard any partial window that predates the request. */
            g_live_epoch_us = (uint64_t)esp_timer_get_time();
            g_hop_dwell_counter = 0U;
            ewids_request_calibration(&g_dsp_ctx, cal_wins);
            ewids_reset_rx_history(&g_dsp_ctx);
        }

        if (window_epoch != g_live_epoch_us) {
            win_discarded_pkts += window.count + window.discarded;
            win_overflow_pkts += window.overflow;
            window_epoch = g_live_epoch_us;
            window = (ewids_rx_window_t){ .start_us = window_epoch, .channel = g_current_channel };
        }

        const uint64_t now_us = (uint64_t)esp_timer_get_time();
        ewids_collect_window(&g_ringbuf, &window, win_buf, EWIDS_RING_CAPACITY);
        if (now_us >= window.start_us + EWIDS_WINDOW_US) {
            const uint32_t win_cnt = window.count;
            win_overflow_pkts += window.overflow;
            win_discarded_pkts += window.discarded;
            int32_t rssi_sum = 0, noise_sum = 0;
            for (uint32_t i = 0; i < win_cnt; ++i) {
                const ewids_pkt_event_t* event = &win_buf[i];
                rssi_sum  += event->rssi_dbm;
                noise_sum += event->noise_floor_dbm;
                if (!event->rx_state && event->fc_type == 0U &&
                    (event->fc_subtype == 8U || event->fc_subtype == 5U) && event->beacon_interval_tu > 0U) {
                    ewids_ssid_remember(&g_ssids, event);
                }
            }
            float rssi_avg  = (win_cnt > 0U) ? ((float)rssi_sum  / (float)win_cnt) : NAN;
            float noise_avg = (win_cnt > 0U) ? ((float)noise_sum / (float)win_cnt) : NAN;

            ewids_cal_state_t prev_cal_state = g_dsp_ctx.cal_state;
            ewids_window_result_t res;
            ewids_core1_process_window(&g_dsp_ctx, win_buf, win_cnt, window.start_us, win_idx, &res);

            /* Live confirmation gate: ignore post-hop settle window unless attack persists on window 2 */
            bool raw_for_debounce = res.is_alert && !res.in_hop_warmup;
            bool confirmed_alert  = ewids_debounce_step(raw_for_debounce, &g_live_consec_alerts, EWIDS_CFG_DEBOUNCE_WINS);

            const char* tag = confirmed_alert ? (res.attack_name ? res.attack_name : "L2_ANOMALY") : NULL;
            ewids_alert_store_window(window.start_us, window.channel, tag, res.smooth_score);

            if (prev_cal_state == EWIDS_CAL_RUNNING && g_dsp_ctx.cal_state == EWIDS_CAL_REJECTED_CONTAMINATED) {
                const ewids_reject_info_t rejected = {
                    .seen_flags = g_dsp_ctx.cal_reject_flags,
                    .last_flags = res.unclean_flags,
                    .settled = g_dsp_ctx.cal_settle_wins,
                    .clean = (uint16_t)g_dsp_ctx.cal_clean_wins,
                    .bad = (uint16_t)g_dsp_ctx.cal_contaminated_wins,
                    .target = (uint16_t)g_dsp_ctx.cal_target_wins,
                    .channel = g_current_channel,
                    .restored = g_dsp_ctx.backup_valid ? 1U : 0U
                };
                const bool saved = ewids_nvs_save_reject(&rejected);
                taskENTER_CRITICAL(&g_ui_mux);
                g_last_reject = rejected;
                g_reject_saved = saved;
                g_led_reject_hold_ticks = 150U;
                g_nvs_save_pending      = false;
                taskEXIT_CRITICAL(&g_ui_mux);
                post_cue(EWIDS_CUE_CAL_REJECT);
                printf("@EWIDS_EVT:{\"evt\":\"CAL_REJECTED_CONTAMINATED\"}\n");
                report_last_rejection();
            } else if (g_nvs_save_pending && g_dsp_ctx.cal_state == EWIDS_CAL_LOCKED_CLEAN) {
                g_nvs_save_pending = false;
                bool saved = ewids_nvs_save_profile(&g_dsp_ctx);
                if (saved) {
                    taskENTER_CRITICAL(&g_ui_mux);
                    g_led_fitok_hold_ticks = 150U;
                    taskEXIT_CRITICAL(&g_ui_mux);
                    post_cue(EWIDS_CUE_CAL_OK);
                }
                printf("@EWIDS_EVT:{\"evt\":\"CAL_SAVED_NVS\",\"ok\":%d,\"aps\":%u,\"clean\":%u,\"bad\":%u,\"shared\":%u,\"settled\":%u}\n",
                       saved ? 1 : 0, (unsigned)g_dsp_ctx.bssid_count,
                       (unsigned)g_dsp_ctx.cal_clean_wins, (unsigned)g_dsp_ctx.cal_contaminated_wins,
                       (unsigned)g_dsp_ctx.cal_shared_wins, (unsigned)g_dsp_ctx.cal_settle_wins);
            }

            char ui_mac[18] = "", ui_ssid[EWIDS_SSID_MAX_LEN + 1U] = "";
            if (confirmed_alert) {
                const bool rogue = res.attack_name && strcmp(res.attack_name, "ROGUE_AP") == 0;
                const uint8_t* bssid = rogue ? g_dsp_ctx.last_target_mac : g_dsp_ctx.last_victim_bssid;
                if ((bssid[0] & 1U) == 0U) {
                    format_mac_str(bssid, ui_mac);
                    ewids_ssid_display(&g_ssids, bssid, now_us, ui_ssid);
                }
            }

            float dsp_us   = (float)res.cycles_dsp / 240.0f;
            float infer_us = (float)res.cycles_fp32 / 240.0f;
            float gate_us  = (float)res.cycles_risk_gate / 240.0f;
            float win_us   = dsp_us + gate_us + infer_us;

            if ((win_idx & 3U) == 0U) {
                if (!ewids_io_read_die_temp_c(&g_die_temp_c)) g_die_temp_c = NAN;
            }

            taskENTER_CRITICAL(&g_ui_mux);
            snprintf(g_ui_snap.attack_name, sizeof(g_ui_snap.attack_name), "%s", res.attack_name ? res.attack_name : "NORMAL");
            if (confirmed_alert) {
                /* Keep the first attributed AP during a continuous alert display. */
                if (g_led_alert_hold_ticks == 0U || mac_is_unset(g_ui_snap.mac_str)) {
                    memcpy(g_ui_snap.mac_str, ui_mac, sizeof(g_ui_snap.mac_str));
                    memcpy(g_ui_snap.ssid, ui_ssid, sizeof(g_ui_snap.ssid));
                } else if (!g_ui_snap.ssid[0] && strcmp(g_ui_snap.mac_str, ui_mac) == 0) {
                    memcpy(g_ui_snap.ssid, ui_ssid, sizeof(g_ui_snap.ssid));
                }
                g_led_alert_hold_ticks = 75U; /* 1.5 s at 20 ms UX tick */
            } else if (!res.is_alert && !res.is_suspicious && g_led_alert_hold_ticks == 0U) {
                g_alert_muted = false;
            }
            g_ui_snap.smooth_score    = res.smooth_score;
            g_ui_snap.infer_us        = infer_us;
            g_ui_snap.die_temp_c      = g_die_temp_c;
            g_ui_snap.win_idx         = win_idx;
            g_ui_snap.pkt_count       = res.pkt_count;
            g_ui_snap.channel         = g_current_channel;
            g_ui_snap.active_aps      = (uint8_t)res.active_aps;
            g_ui_snap.dwell_lock      = g_dwell_lock_wins;
            g_ui_snap.cal_clean_wins  = (uint16_t)g_dsp_ctx.cal_clean_wins;
            g_ui_snap.cal_target_wins = (uint16_t)g_dsp_ctx.cal_target_wins;
            g_ui_snap.cal_state       = g_dsp_ctx.cal_state;
            g_ui_snap.run_mode        = EWIDS_MODE_LIVE_RF;
            taskEXIT_CRITICAL(&g_ui_mux);

            static float s_cpu0_pct = NAN, s_cpu1_pct = NAN;
            if ((win_idx & 3U) == 0U) {
                sample_core_cpu_pct(&s_cpu0_pct, &s_cpu1_pct);
            }
            float cpu0_pct = s_cpu0_pct, cpu1_pct = s_cpu1_pct;
            float ram_pct  = internal_ram_used_pct();
            taskENTER_CRITICAL(&g_ui_mux);
            g_ui_snap.cpu_pct = 0.5f * (cpu0_pct + cpu1_pct);
            g_ui_snap.ram_pct = ram_pct;
            taskEXIT_CRITICAL(&g_ui_mux);
            size_t   free_sram   = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
            size_t   min_sram    = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
            uint32_t stk_core1_b = g_core1_task_hdl ? (uint32_t)uxTaskGetStackHighWaterMark(g_core1_task_hdl) : 0U;
            uint32_t stk_ux_b    = g_ux_task_hdl    ? (uint32_t)uxTaskGetStackHighWaterMark(g_ux_task_hdl)    : 0U;

            if (g_live_telemetry_enabled && win_idx % CONFIG_EWIDS_TELEM_INTERVAL_WINDOWS == 0U &&
                ewids_console_tx_ready()) {
                char tgt_s[18], vic_s[18];
                char rssi_json[16], noise_json[16], temp_json[16];
                char cpu0_json[16], cpu1_json[16];
                format_json_float(rssi_avg, rssi_json);
                format_json_float(noise_avg, noise_json);
                format_json_float(g_die_temp_c, temp_json);
                format_json_float(cpu0_pct, cpu0_json);
                format_json_float(cpu1_pct, cpu1_json);
                format_mac_str(g_dsp_ctx.last_target_mac,   tgt_s);
                format_mac_str(g_dsp_ctx.last_victim_bssid, vic_s);

                printf("@EWIDS_TELEM:{\"win\":%" PRIu32 ",\"ch\":%u,\"hop\":%d,\"dwell\":%u,"
                       "\"aps\":%" PRIu32 ",\"pkts\":%" PRIu32 ",\"valid_pkts\":%" PRIu32 ","
                       "\"bad_fcs\":%" PRIu32 ",\"fcs_pct\":%.1f,"
                       "\"drops\":%" PRIu32 ",\"shed\":%" PRIu32 ",\"win_ovf\":%" PRIu32 ","
                       "\"rx_discarded\":%" PRIu32 ",\"win_start_us\":%" PRIu64 ","
                       "\"rssi\":%s,\"noise\":%s,\"air_pct\":%.2f,\"nav_pct\":%.2f,"
                       "\"s_fp32\":%.4f,\"smooth\":%.4f,\"tau\":%.3f,"
                       "\"alert\":%d,\"raw_alert\":%d,\"consec\":%u,\"atk\":\"%s\",\"cal\":\"%s\","
                       "\"unclean\":%" PRIu32 ",\"target_mac\":\"%s\",\"victim_bssid\":\"%s\","
                       "\"c_dsp\":%" PRIu32 ",\"c_fp32\":%" PRIu32 ","
                       "\"dsp_us\":%.2f,\"gate_us\":%.2f,\"infer_us\":%.2f,\"win_us\":%.2f,"
                       "\"cpu0_pct\":%s,\"cpu1_pct\":%s,\"ram_pct\":%.1f,"
                       "\"temp_c\":%s,\"sram_kb\":%.1f,\"sram_min_kb\":%.1f,"
                       "\"stk_core1_b\":%" PRIu32 ",\"stk_ux_b\":%" PRIu32 ",\"x16\":[",
                       win_idx, (unsigned)g_current_channel, g_hop_enabled ? 1 : 0, (unsigned)g_dwell_lock_wins,
                       res.active_aps, res.pkt_count, res.valid_pkt_count,
                       res.n_bad_fcs, (double)res.fcs_fail_pct,
                       ewids_ring_dropped(&g_ringbuf), ewids_ring_flood_shed(&g_ringbuf), win_overflow_pkts,
                       win_discarded_pkts, window.start_us,
                       rssi_json, noise_json, (double)res.airtime_pct, (double)res.nav_pct,
                       (double)res.raw_score, (double)res.smooth_score, (double)g_dsp_ctx.alert_threshold,
                       confirmed_alert ? 1 : 0, res.is_alert ? 1 : 0, (unsigned)g_live_consec_alerts,
                       confirmed_alert ? (res.attack_name ? res.attack_name : "L2_ANOMALY")
                                       : (res.is_alert ? "VERIFYING" : (res.attack_name ? res.attack_name : "SAFE")),
                       ewids_cal_state_name(g_dsp_ctx.cal_state),
                       res.unclean_flags, tgt_s, vic_s,
                       res.cycles_dsp, res.cycles_fp32,
                       (double)dsp_us, (double)gate_us, (double)infer_us, (double)win_us,
                       cpu0_json, cpu1_json, (double)ram_pct,
                       temp_json, (double)free_sram / 1024.0, (double)min_sram / 1024.0,
                       stk_core1_b, stk_ux_b);
                for (int fi = 0; fi < EWIDS_DIM; ++fi) {
                    printf(fi == 0 ? "%.3f" : ",%.3f", (double)g_dsp_ctx.x16_raw[fi]);
                }
                printf("]}\n");
                fflush(stdout);
            }

            /* Threat-aware dwell-lock channel hopper (default 4 windows = 1.0 s/channel) */
            if (res.is_alert || res.is_suspicious) {
                g_dwell_lock_wins   = 20U;
                g_hop_dwell_counter = 0U;
            } else if (g_dwell_lock_wins > 0U) {
                g_dwell_lock_wins--;
            } else if (g_hop_enabled) {
                g_hop_dwell_counter++;
                /* Even DWELL:1 must leave a full window after settling. */
                const bool need_sample = g_dsp_ctx.cal_state == EWIDS_CAL_RUNNING && res.in_hop_warmup;
                if (!need_sample && g_hop_dwell_counter >= g_hop_dwell_target) {
                    g_hop_dwell_counter = 0U;
                    uint8_t next_ch = ewids_sniffer_next_hop_channel(&g_hop_slot_idx);
                    switch_channel(next_ch);
                }
            }

            win_idx++;
            window = (ewids_rx_window_t){ .start_us = window.start_us + EWIDS_WINDOW_US,
                                         .channel = window.channel };
        } else {
            vTaskDelay(pdMS_TO_TICKS(10));
        }
    }
}

void app_main(void) {
    printf("\n=== EWIDS-16 v%s | ESP32-S3 Passive Dual-Core Wi-Fi IDS ===\n", EWIDS_FW_VERSION);
    ewids_ring_init(&g_ringbuf);
    ewids_dsp_init(&g_dsp_ctx);

    ewids_io_init();
    ewids_oled_init();
    ewids_oled_render_splash("EWIDS-16", "PASSIVE WI-FI IDS", 10, "SETTING UP...", "FW " EWIDS_FW_VERSION);

    ewids_nvs_init();
    ewids_alert_store_start();
    g_reject_saved = ewids_nvs_load_reject(&g_last_reject);
    bool profile_loaded = ewids_nvs_load_profile(&g_dsp_ctx);
    if (profile_loaded) {
        printf("[NVS] Loaded CRC-32 verified profile (%u known APs)\n", (unsigned)g_dsp_ctx.bssid_count);
    } else {
        printf("[NVS] No stored profile; running clean %u-window cold calibration\n",
               (unsigned)EWIDS_CFG_COLD_CAL_WINS);
        g_dsp_ctx.cal_target_wins = EWIDS_CFG_COLD_CAL_WINS;
        g_nvs_save_pending        = true;
    }
    ewids_oled_render_splash("EWIDS-16", "PASSIVE WI-FI IDS", 45,
                             profile_loaded ? "PROFILE LOADED" : "NO SAVED PROFILE", "FW " EWIDS_FW_VERSION);

    ewids_sniffer_start(&g_ringbuf, EWIDS_CFG_INIT_CHANNEL);
    ewids_on_channel_hop(&g_dsp_ctx, EWIDS_CFG_INIT_CHANNEL);
    ewids_oled_render_splash("EWIDS-16", "PASSIVE WI-FI IDS", 80, "RADIO LISTENING", "FW " EWIDS_FW_VERSION);
    vTaskDelay(pdMS_TO_TICKS(400));
    ewids_oled_render_splash("EWIDS-16", "PASSIVE WI-FI IDS", 100, "READY", "FW " EWIDS_FW_VERSION);
    vTaskDelay(pdMS_TO_TICKS(600));

    BaseType_t ux_ok = xTaskCreatePinnedToCore(ux_peripherals_task, "ewids_ux", 4096, NULL, 6, &g_ux_task_hdl, 1);
    if (ux_ok != pdPASS) puts("[EWIDS] UX task unavailable. Monitoring will run without local alert peripherals.");
    BaseType_t monitor_ok = xTaskCreatePinnedToCore(core1_monitor_task, "ewids_core1", 8192, NULL, 5, &g_core1_task_hdl, 1);
    ESP_ERROR_CHECK(monitor_ok == pdPASS ? ESP_OK : ESP_ERR_NO_MEM);
}
