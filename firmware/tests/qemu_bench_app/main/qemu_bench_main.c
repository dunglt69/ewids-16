/*
 * Standalone ESP32-S3 QEMU Xtensa LX7 Verification & CCOUNT Microbenchmark Suite.
 * Kept strictly separated from production firmware/main/ so production flash contains zero test bloat.
 */

#include "nvs_store.h"
#include "alert_store.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "ewids_engine.h"
#include "ewids_model_weights.h"
#include "test_vectors.h"

static ewids_ringbuf_t g_rb;
static ewids_dsp_ctx_t g_ctx;
static atomic_bool     g_core0_done;

static uint16_t mk_beacon(
    uint8_t* out, const uint8_t bssid[6], const char* ssid,
    uint8_t ch, uint64_t tsf_us, uint16_t seq_num, bool include_rsn, bool mfpc
) {
    memset(out, 0, 128);
    out[0] = 0x80;
    memset(&out[4], 0xFF, 6);
    memcpy(&out[10], bssid, 6);
    memcpy(&out[16], bssid, 6);
    uint16_t sc = (uint16_t)((seq_num & 0x0FFFU) << 4);
    out[22] = (uint8_t)(sc & 0xFFU);
    out[23] = (uint8_t)(sc >> 8);
    for (int b = 0; b < 8; ++b) out[24 + b] = (uint8_t)((tsf_us >> (8 * b)) & 0xFFU);
    out[32] = 100; out[34] = include_rsn ? 0x31 : 0x21; out[35] = 0x04;
    uint16_t p = 36;
    uint8_t slen = (uint8_t)strlen(ssid);
    out[p++] = 0; out[p++] = slen;
    memcpy(&out[p], ssid, slen); p += slen;
    out[p++] = 3; out[p++] = 1; out[p++] = ch;
    if (include_rsn) {
        out[p++] = 48; out[p++] = 20;
        out[p++] = 1; out[p++] = 0;
        out[p++] = 0x00; out[p++] = 0x0F; out[p++] = 0xAC; out[p++] = 0x04;
        out[p++] = 1; out[p++] = 0;
        out[p++] = 0x00; out[p++] = 0x0F; out[p++] = 0xAC; out[p++] = 0x04;
        out[p++] = 1; out[p++] = 0;
        out[p++] = 0x00; out[p++] = 0x0F; out[p++] = 0xAC; out[p++] = 0x02;
        uint16_t cap = mfpc ? 0x00C0U : 0x0000U;
        out[p++] = (uint8_t)(cap & 0xFFU);
        out[p++] = (uint8_t)(cap >> 8);
    }
    return p;
}

static uint16_t mk_mgmt(uint8_t* out, uint8_t sub, const uint8_t bssid[6], const uint8_t ra[6], const uint8_t ta[6], uint16_t seq) {
    memset(out, 0, 48);
    out[0] = (uint8_t)((sub & 0x0FU) << 4);
    memcpy(&out[4], ra, 6); memcpy(&out[10], ta, 6); memcpy(&out[16], bssid, 6);
    uint16_t sc = (uint16_t)((seq & 0x0FFFU) << 4);
    out[22] = (uint8_t)(sc & 0xFFU); out[23] = (uint8_t)(sc >> 8);
    if (sub == 12 || sub == 10) { out[24] = 7; return 26; }
    out[24] = 0x31; out[25] = 0x04; out[26] = 10; return 32;
}

static uint16_t mk_data(uint8_t* out, const uint8_t bssid[6], const uint8_t sta[6], uint16_t seq, bool enc, bool m1) {
    memset(out, 0, 64);
    out[0] = 0x08; out[1] = enc ? 0x42 : 0x02;
    memcpy(&out[4], sta, 6); memcpy(&out[10], bssid, 6); memcpy(&out[16], bssid, 6);
    uint16_t sc = (uint16_t)((seq & 0x0FFFU) << 4);
    out[22] = (uint8_t)(sc & 0xFFU); out[23] = (uint8_t)(sc >> 8);
    if (!enc && m1) {
        out[24] = 0xAA; out[25] = 0xAA; out[26] = 0x03;
        out[30] = 0x88; out[31] = 0x8E; out[32] = 0x02; out[33] = 0x03;
        out[37] = 0x00; out[38] = 0x8A;
    }
    return 48;
}

static void feed_12ap(ewids_ringbuf_t* rb, uint64_t t0, uint16_t* seq) {
    uint8_t raw[128];
    for (int ap = 0; ap < 12; ++ap) {
        uint8_t bssid[6] = { 0x10, 0x22, 0x33, 0x44, 0x55, (uint8_t)(0x10 + ap) };
        uint8_t sta[6]   = { 0x60, 0x77, 0x88, 0x99, 0xAA, (uint8_t)(0x20 + ap) };
        char ssid[20]; snprintf(ssid, sizeof(ssid), "Bench_AP_%02d", ap + 1);
        int8_t rssi = (int8_t)(-54 - ap * 2);
        for (int b = 0; b < 3; ++b) {
            uint64_t ts = t0 + (uint64_t)(ap * 1500 + b * 82000);
            uint16_t len = mk_beacon(raw, bssid, ssid, 1, ts, seq[ap]++, true, true);
            while (!ewids_core0_parse_and_push(rb, ts, rssi, -94, 24, 1, 0, (uint16_t)(len + 4), raw, len)) vTaskDelay(1);
        }
        for (int d = 0; d < 2; ++d) {
            uint64_t ts = t0 + 25000ULL + (uint64_t)(ap * 2100 + d * 95000);
            uint16_t len = mk_data(raw, bssid, sta, seq[ap]++, true, false);
            while (!ewids_core0_parse_and_push(rb, ts, rssi, -94, 108, 1, 0, 520, raw, len)) vTaskDelay(1);
        }
    }
}

/* Previous INT16 kernel (one log1pf() per element), kept only in this benchmark app for an
 * A/B comparison against the production kernel in ewids_engine.c. */
static float infer_s16_reference_log1p(const float z[EWIDS_DIM]) {
    int16_t z_q9[EWIDS_DIM]   __attribute__((aligned(16)));
    int16_t zc_q9[EWIDS_DIM]  __attribute__((aligned(16)));
    int16_t h1_q9[EWIDS_D_H1] __attribute__((aligned(16)));
    int16_t h2_q9[EWIDS_D_BN] __attribute__((aligned(16)));
    int16_t h3_q9[EWIDS_D_H1] __attribute__((aligned(16)));
    int64_t acc[16];

    for (int i = 0; i < EWIDS_DIM; ++i) {
        float a = rintf(z[i] * 512.0f), b = rintf((z[i] - EWIDS_MU_Z[i]) * 512.0f);
        z_q9[i]  = (int16_t)(a > 32767.0f ? 32767 : (a < -32767.0f ? -32767 : (int)a));
        zc_q9[i] = (int16_t)(b > 32767.0f ? 32767 : (b < -32767.0f ? -32767 : (int)b));
    }
    const float inv_nu = 1.0f / EWIDS_NU_F;
    float e = 0.0f, r = 0.0f;
    ewids_matvec_s16_w16(zc_q9, EWIDS_P_S16, EWIDS_DIM, acc, 1);
    for (int j = 0; j < EWIDS_DIM; ++j) {
        float y = (float)acc[j] * (1.0f / (512.0f * 2048.0f));
        e += log1pf((y * y) * inv_nu);
    }
#define REQ(dst, n, bias, relu)                                                   \
    for (int j = 0; j < (n); ++j) {                                               \
        int64_t q = (acc[j] + (int64_t)(bias)[j] + 1024LL) >> 11;                 \
        if ((relu) && q < 0) q = 0;                                               \
        (dst)[j] = (int16_t)(q > 32767 ? 32767 : (q < -32767 ? -32767 : q));      \
    }
    ewids_matvec_s16_w16(z_q9, EWIDS_W1_S16, EWIDS_D_H1, acc, 1);  REQ(h1_q9, EWIDS_D_H1, EWIDS_B1_Q20, 1)
    ewids_matvec_s16_w16(h1_q9, EWIDS_W2_S16, EWIDS_D_BN, acc, 1); REQ(h2_q9, EWIDS_D_BN, EWIDS_B2_Q20, 1)
    ewids_matvec_s16_w8(h2_q9, EWIDS_W3_S16, EWIDS_D_H1, acc, 1);  REQ(h3_q9, EWIDS_D_H1, EWIDS_B3_Q20, 1)
    ewids_matvec_s16_w16(h3_q9, EWIDS_W4_S16, EWIDS_DIM, acc, 1);
    for (int j = 0; j < EWIDS_DIM; ++j) {
        int64_t q = (acc[j] + (int64_t)EWIDS_B4_Q20[j] + 1024LL) >> 11;
        int16_t zhat = (int16_t)(q > 32767 ? 32767 : (q < -32767 ? -32767 : q));
        float d = (float)((int32_t)z_q9[j] - (int32_t)zhat) * (1.0f / 512.0f);
        r += log1pf((d * d) * inv_nu);
    }
#undef REQ
    return 0.5f * (e - EWIDS_ME_F) / EWIDS_SE_F + 0.5f * (r - EWIDS_MR_F) / EWIDS_SR_F;
}

static void core0_injector_task(void* arg) {
    (void)arg;
    uint16_t seq[12] = {0}; uint64_t t_us = 1000000ULL; uint8_t raw[128];
    uint8_t ap0[6] = { 0x10, 0x22, 0x33, 0x44, 0x55, 0x10 };
    uint8_t vic[6] = { 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x01 };
    uint8_t bcast[6] = { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
    for (int w = 0; w < 40; ++w) {
        feed_12ap(&g_rb, t_us, seq);
        if (w >= 30 && w < 36) {
            for (int k = 0; k < 32; ++k) {
                uint64_t ts = t_us + 3000ULL + (uint64_t)(k * 6500);
                uint16_t len = mk_mgmt(raw, 12, ap0, (k & 1) ? bcast : vic, ap0, (uint16_t)(900 + k));
                while (!ewids_core0_parse_and_push(&g_rb, ts, -46, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len)) vTaskDelay(1);
            }
        }
        t_us += 250000ULL;
        vTaskDelay(3);
    }
    atomic_store_explicit(&g_core0_done, true, memory_order_release);
    vTaskDelete(NULL);
}

static void run_simd_and_parity_bench(void) {
    int16_t s16_a[16] __attribute__((aligned(16))), s16_b[16] __attribute__((aligned(16)));
    int8_t  s8_a[16]  __attribute__((aligned(16))), s8_b[16]  __attribute__((aligned(16)));
    for (int i = 0; i < 16; ++i) {
        s16_a[i] = (int16_t)((i * 311) - 2100); s16_b[i] = (int16_t)(1850 - (i * 277));
        s8_a[i]  = (int8_t)((i * 11) - 85);     s8_b[i]  = (int8_t)(72 - (i * 9));
    }

    uint32_t c0 = (uint32_t)esp_cpu_get_cycle_count();
    volatile int64_t d16_sc = 0;
    for (int r = 0; r < 128; ++r) d16_sc = ewids_dotprod_s16_scalar(s16_a, s16_b, 16);
    uint32_t cyc_d16_sc = ((uint32_t)esp_cpu_get_cycle_count() - c0) / 128U;

    c0 = (uint32_t)esp_cpu_get_cycle_count();
    volatile int64_t d16_sm = 0;
    for (int r = 0; r < 128; ++r) d16_sm = ewids_dotprod_s16_pie_simd(s16_a, s16_b, 16);
    uint32_t cyc_d16_sm = ((uint32_t)esp_cpu_get_cycle_count() - c0) / 128U;

    int64_t d16_8_sc = ewids_dotprod_s16_scalar(s16_a, s16_b, 8);
    int64_t d16_8_sm = ewids_dotprod_s16_pie_simd(s16_a, s16_b, 8);

    c0 = (uint32_t)esp_cpu_get_cycle_count();
    volatile int32_t d8_sc = 0;
    for (int r = 0; r < 128; ++r) d8_sc = ewids_dotprod_s8_scalar(s8_a, s8_b, 16);
    uint32_t cyc_d8_sc = ((uint32_t)esp_cpu_get_cycle_count() - c0) / 128U;

    c0 = (uint32_t)esp_cpu_get_cycle_count();
    volatile int32_t d8_sm = 0;
    for (int r = 0; r < 128; ++r) d8_sm = ewids_dotprod_s8_pie_simd(s8_a, s8_b, 16);
    uint32_t cyc_d8_sm = ((uint32_t)esp_cpu_get_cycle_count() - c0) / 128U;

    printf("[EWIDS-SIMD-CHECK] Backend=%s | S16-16: Scalar=%" PRId64 " (%" PRIu32 " cyc) PIE=%" PRId64 " (%" PRIu32 " cyc) BitExact=%s\n",
           EWIDS_PIE_SIMD_ENABLED ? "XTENSA_LX7_PIE_128B" : "SCALAR_FALLBACK",
           d16_sc, cyc_d16_sc, d16_sm, cyc_d16_sm, (d16_sc == d16_sm && d16_8_sc == d16_8_sm) ? "PASS" : "FAIL");
    printf("[EWIDS-SIMD-CHECK] S8-16 : Scalar=%" PRId32 " (%" PRIu32 " cyc) PIE=%" PRId32 " (%" PRIu32 " cyc) BitExact=%s\n",
           d8_sc, cyc_d8_sc, d8_sm, cyc_d8_sm, (d8_sc == d8_sm) ? "PASS" : "FAIL");

    float max_e32 = 0.0f, max_e16 = 0.0f, max_e8 = 0.0f, max_d16 = 0.0f, max_d8 = 0.0f;
    for (int i = 0; i < EWIDS_TV_COUNT; ++i) {
        float z[EWIDS_DIM] __attribute__((aligned(16)));
        ewids_scale_raw16(EWIDS_TV_X[i], EWIDS_FEAT_MED, EWIDS_FEAT_SCALE, z);
        float a = ewids_infer_fp32(z), b = ewids_infer_s16_scalar(z), c = ewids_infer_s16_pie_simd(z);
        float d = ewids_infer_s8_scalar(z), e = ewids_infer_s8_pie_simd(z);
        if (fabsf(a - EWIDS_TV_REF_FP32[i]) > max_e32) max_e32 = fabsf(a - EWIDS_TV_REF_FP32[i]);
        if (fabsf(c - EWIDS_TV_REF_S16[i])  > max_e16) max_e16 = fabsf(c - EWIDS_TV_REF_S16[i]);
        if (fabsf(e - EWIDS_TV_REF_S8[i])   > max_e8)  max_e8  = fabsf(e - EWIDS_TV_REF_S8[i]);
        if (fabsf(c - b) > max_d16) max_d16 = fabsf(c - b);
        if (fabsf(e - d) > max_d8)  max_d8  = fabsf(e - d);
    }
    printf("[EWIDS-TV-PARITY] N=%d | max|FP32-Py|=%.3e | max|S16-Py|=%.3e | max|S8-Py|=%.3e | max|S16_PIE-Scal|=%.3e -> %s\n",
           EWIDS_TV_COUNT, (double)max_e32, (double)max_e16, (double)max_e8, (double)max_d16,
           (max_e32 < 1e-5f && max_e16 < 1e-5f && max_e8 < 1e-5f && max_d16 == 0.0f && max_d8 == 0.0f) ? "PASS" : "FAIL");

    const uint32_t passes = 8U;
    const uint32_t total  = (uint32_t)EWIDS_TV_COUNT * passes;
    uint64_t sum_scale = 0, sum_fp32 = 0, sum_s16_sc = 0, sum_s16_sm = 0, sum_s8_sc = 0, sum_s8_sm = 0, sum_fft = 0;
    uint64_t sum_s16_ref = 0;
    float max_ref_diff = 0.0f;
    volatile float sink = 0.0f;
    float re[64], im[64];

    for (uint32_t p = 0; p < passes; ++p) {
        for (int i = 0; i < EWIDS_TV_COUNT; ++i) {
            float z[EWIDS_DIM] __attribute__((aligned(16)));
            uint32_t t0 = (uint32_t)esp_cpu_get_cycle_count();
            ewids_scale_raw16(EWIDS_TV_X[i], EWIDS_FEAT_MED, EWIDS_FEAT_SCALE, z);
            sum_scale += (uint32_t)esp_cpu_get_cycle_count() - t0;

            t0 = (uint32_t)esp_cpu_get_cycle_count();
            sink = ewids_infer_fp32(z);
            sum_fp32 += (uint32_t)esp_cpu_get_cycle_count() - t0;

            t0 = (uint32_t)esp_cpu_get_cycle_count();
            sink = ewids_infer_s16_scalar(z);
            sum_s16_sc += (uint32_t)esp_cpu_get_cycle_count() - t0;

            t0 = (uint32_t)esp_cpu_get_cycle_count();
            sink = ewids_infer_s16_pie_simd(z);
            sum_s16_sm += (uint32_t)esp_cpu_get_cycle_count() - t0;

            float new_s = sink;
            t0 = (uint32_t)esp_cpu_get_cycle_count();
            sink = infer_s16_reference_log1p(z);
            sum_s16_ref += (uint32_t)esp_cpu_get_cycle_count() - t0;
            if (fabsf(sink - new_s) > max_ref_diff) max_ref_diff = fabsf(sink - new_s);

            t0 = (uint32_t)esp_cpu_get_cycle_count();
            sink = ewids_infer_s8_scalar(z);
            sum_s8_sc += (uint32_t)esp_cpu_get_cycle_count() - t0;

            t0 = (uint32_t)esp_cpu_get_cycle_count();
            sink = ewids_infer_s8_pie_simd(z);
            sum_s8_sm += (uint32_t)esp_cpu_get_cycle_count() - t0;
        }
    }
    for (int r = 0; r < 256; ++r) {
        for (int i = 0; i < 64; ++i) { re[i] = (float)(i & 7); im[i] = 0.0f; }
        uint32_t t0 = (uint32_t)esp_cpu_get_cycle_count();
        ewids_fft64_radix2(re, im);
        sum_fft += (uint32_t)esp_cpu_get_cycle_count() - t0;
        sink = re[8];
    }
    (void)sink;

    uint32_t c_scale  = (uint32_t)(sum_scale  / total);
    uint32_t c_fp32   = (uint32_t)(sum_fp32   / total);
    uint32_t c_s16_sc = (uint32_t)(sum_s16_sc / total);
    uint32_t c_s16_sm = (uint32_t)(sum_s16_sm / total);
    uint32_t c_s16_ref = (uint32_t)(sum_s16_ref / total);
    uint32_t c_s8_sc  = (uint32_t)(sum_s8_sc  / total);
    uint32_t c_s8_sm  = (uint32_t)(sum_s8_sm  / total);
    uint32_t c_fft    = (uint32_t)(sum_fft    / 256U);

    printf("[EWIDS-INFER-BENCH] Exact Xtensa LX7 CCOUNT @ 240 MHz:\n");
    printf("  1. Sym-log1p + Scale (16-dim)  : %6" PRIu32 " cycles (%6.2f us)\n", c_scale,  (double)c_scale  / 240.0);
    printf("  2. EWIDS-16 FP32               : %6" PRIu32 " cycles (%6.2f us)\n", c_fp32,   (double)c_fp32   / 240.0);
    printf("  3. EWIDS-16 QAT INT16 Scalar   : %6" PRIu32 " cycles (%6.2f us)\n", c_s16_sc, (double)c_s16_sc / 240.0);
    printf("  4. EWIDS-16 QAT INT16 PIE SIMD : %6" PRIu32 " cycles (%6.2f us) [%.2fx vs FP32]\n",
           c_s16_sm, (double)c_s16_sm / 240.0, (double)c_fp32 / (double)(c_s16_sm ? c_s16_sm : 1));
    printf("  4b. INT16 PIE previous kernel  : %6" PRIu32 " cycles (%6.2f us) max|diff|=%.3e\n",
           c_s16_ref, (double)c_s16_ref / 240.0, (double)max_ref_diff);
    printf("  5. EWIDS-16 QAT INT8  Scalar   : %6" PRIu32 " cycles (%6.2f us)\n", c_s8_sc,  (double)c_s8_sc  / 240.0);
    printf("  6. EWIDS-16 QAT INT8  PIE SIMD : %6" PRIu32 " cycles (%6.2f us) [%.2fx vs FP32]\n",
           c_s8_sm,  (double)c_s8_sm  / 240.0, (double)c_fp32 / (double)(c_s8_sm ? c_s8_sm : 1));
    printf("  7. LUT Radix-2 FFT64           : %6" PRIu32 " cycles (%6.2f us)\n", c_fft,    (double)c_fft    / 240.0);
}


/* Runs on the disposable QEMU flash only. */
static bool check_alert_log(void) {
    ewids_alert_log_t log;
    ewids_log_record_t row;
    /* Two opens of the same disposable flash model a restart. */
    if (!ewids_alert_partition_init(&log, 1) || log.newest != 0) return false;
    if (!ewids_log_step(&log, 0, 250, 1, "DEAUTH", 15, 0) ||
        !ewids_log_step(&log, 500, 250, 6, "DISAS", 17, 0) ||
        !ewids_log_close(&log) ||
        !ewids_log_step(&log, 20000, 250, 1, "REASSOC", 18, 0)) return false;
    if (!ewids_alert_partition_init(&log, 2) || log.newest != 2) return false;
    if (ewids_log_get(&log, 1, &row) != EWIDS_LOG_COMPLETE ||
        row.end.hits != 2 || row.end.bursts != 2 || row.end.last_ms != 750) return false;
    return ewids_log_get(&log, 2, &row) == EWIDS_LOG_INCOMPLETE;
}

static bool check_reject_storage(void) {
    const ewids_reject_info_t sample = {
        .seen_flags = EWIDS_UNCLEAN_RSSI_JUMP | EWIDS_UNCLEAN_RISK_GATE,
        .last_flags = EWIDS_UNCLEAN_RISK_GATE, .settled = 3U,
        .clean = 12U, .bad = 4U, .target = 40U, .channel = 6U, .restored = 1U,
    };
    ewids_reject_info_t loaded = {0};
    ewids_nvs_init();
    ewids_dsp_init(&g_ctx);
    g_ctx.calib_subtype_hist[0] = 42.0f;
    if (!ewids_nvs_save_profile(&g_ctx) || !ewids_nvs_save_reject(&sample)) return false;
    ewids_dsp_init(&g_ctx);
    if (!ewids_nvs_load_profile(&g_ctx) || g_ctx.calib_subtype_hist[0] != 42.0f ||
        !ewids_nvs_load_reject(&loaded) || memcmp(&loaded, &sample, sizeof(sample))) return false;
    loaded.channel = 0U;
    if (ewids_nvs_save_reject(&loaded) || !ewids_nvs_save_profile(&g_ctx) ||
        !ewids_nvs_load_reject(&loaded) || memcmp(&loaded, &sample, sizeof(sample))) return false;
    return ewids_nvs_erase_profile() && !ewids_nvs_load_reject(&loaded) && !ewids_nvs_load_profile(&g_ctx);
}

static bool check_calibration_profile(void) {
    bool storage_ok = check_reject_storage();
    printf("[EWIDS-REJECT-NVS] Save, reload, isolation and erase -> %s\n", storage_ok ? "PASS" : "FAIL");
    if (!storage_ok) return false;
    static ewids_nvs_cal_blob_t profile;
    ewids_window_result_t res;
    ewids_dsp_init(&g_ctx);
    for (uint32_t w = 0; w < g_ctx.cal_target_wins + 1U; ++w) {
        ewids_core1_process_window(&g_ctx, NULL, 0U, (uint64_t)w * 250000ULL, w, &res);
        if (g_ctx.cal_state != EWIDS_CAL_RUNNING || g_ctx.cal_clean_wins ||
            g_ctx.cal_contaminated_wins || res.is_alert ||
            !(res.unclean_flags & EWIDS_UNCLEAN_NO_VALID_RX)) return false;
    }
    g_ctx.calib_subtype_hist[8] = 42.0f;
    g_ctx.base_ie_len = 112.0f;
    g_ctx.base_pmf_enabled = 0.75f;
    ewids_export_nvs_blob(&g_ctx, &profile);
    ewids_dsp_init(&g_ctx);
    if (!ewids_import_nvs_blob(&g_ctx, &profile) || g_ctx.cal_state != EWIDS_CAL_LOCKED_CLEAN ||
        memcmp(g_ctx.calib_subtype_hist, profile.subtype_hist, sizeof(profile.subtype_hist)) != 0 ||
        g_ctx.base_ie_len != profile.base_ie_len || g_ctx.base_pmf_enabled != profile.base_pmf_enabled) {
        return false;
    }
    ewids_on_channel_hop(&g_ctx, 6U);
    const ewids_pkt_event_t frame = { .timestamp_us = 8000000ULL, .fc_type = 1U, .rate_half_mbps = 12U };
    ewids_core1_process_window(&g_ctx, &frame, 1U, frame.timestamp_us, 0U, &res);
    return res.in_hop_warmup && res.cycles_risk_gate > 0U && res.cycles_fp32 == 0U &&
           res.raw_score == ewids_score_fp32(g_ctx.z16_norm);
}

static bool check_window_and_ssid(void) {
    static ewids_ssid_cache_t names;
    const uint8_t bssid[6] = {0x10, 0x22, 0x33, 0x44, 1, 2};
    uint8_t raw[128] = {0};
    const uint64_t start = 1000000ULL, end = start + EWIDS_WINDOW_US;
    ewids_ring_init(&g_rb);
    raw[0] = 0x80;
    memcpy(&raw[16], bssid, sizeof(bssid));
    raw[32] = 100U;
    raw[36] = 0U;
    raw[37] = 8U;
    memcpy(&raw[38], "Lab-WiFi", 8U);
    for (uint8_t channel = 1; channel <= 2; ++channel) {
        ewids_core0_parse_and_push_on_channel(&g_rb, end - 1U + channel - 1U, -45, -94,
                                             2U, 0U, 0U, 50U, raw, 46U, channel);
    }
    ewids_pkt_event_t packet;
    ewids_rx_window_t before = { .start_us = start, .channel = 1U };
    ewids_collect_window(&g_rb, &before, &packet, 1U);
    if (before.count != 1U || packet.timestamp_us != end - 1U || before.discarded) return false;
    ewids_ssid_remember(&names, &packet);
    char display[EWIDS_SSID_MAX_LEN + 1U];
    ewids_rx_window_t after = { .start_us = end, .channel = 2U };
    ewids_collect_window(&g_rb, &after, &packet, 1U);
    return after.count == 1U && packet.timestamp_us == end && !after.discarded &&
           ewids_ssid_display(&names, bssid, end, display) && strcmp(display, "Lab-WiFi") == 0;
}

static void core1_bench_task(void* arg) {
    (void)arg;
    static ewids_pkt_event_t win_buf[512];
    uint32_t win_cnt = 0, win_idx = 0, evaluated = 0, alerts = 0;
    uint64_t cur_start = 1000000ULL;
    bool has_start = false;
    uint64_t sum_dsp = 0, sum_fp32 = 0, sum_s16_sc = 0, sum_s16_sm = 0, sum_s8_sc = 0, sum_s8_sm = 0;
    uint64_t sum_gate = 0U;

    while (1) {
        ewids_pkt_event_t ev;
        while (ewids_ring_pop(&g_rb, &ev)) {
            if (!has_start) { cur_start = (ev.timestamp_us / 250000ULL) * 250000ULL; has_start = true; }
            if (ev.timestamp_us >= cur_start + 250000ULL) {
                ewids_window_result_t res;
                ewids_core1_process_window(&g_ctx, win_buf, win_cnt, cur_start, win_idx++, &res);
                sum_dsp += res.cycles_dsp; sum_fp32 += res.cycles_fp32;
                sum_gate += res.cycles_risk_gate;
                sum_s16_sc += res.cycles_s16_scalar; sum_s16_sm += res.cycles_s16_simd;
                sum_s8_sc  += res.cycles_s8_scalar;  sum_s8_sm  += res.cycles_s8_simd;
                evaluated++; if (res.is_alert) alerts++;
                cur_start = (ev.timestamp_us / 250000ULL) * 250000ULL;
                win_cnt = 0;
            }
            if (win_cnt < 512U) win_buf[win_cnt++] = ev;
        }
        if (atomic_load_explicit(&g_core0_done, memory_order_acquire) &&
            atomic_load_explicit(&g_rb.tail, memory_order_relaxed) ==
            atomic_load_explicit(&g_rb.head, memory_order_acquire)) {
            if (win_cnt > 0U) {
                ewids_window_result_t res;
                ewids_core1_process_window(&g_ctx, win_buf, win_cnt, cur_start, win_idx++, &res);
                sum_dsp += res.cycles_dsp; sum_fp32 += res.cycles_fp32;
                sum_gate += res.cycles_risk_gate;
                sum_s16_sc += res.cycles_s16_scalar; sum_s16_sm += res.cycles_s16_simd;
                sum_s8_sc  += res.cycles_s8_scalar;  sum_s8_sm  += res.cycles_s8_simd;
                evaluated++; if (res.is_alert) alerts++;
            }
            break;
        }
        vTaskDelay(1);
    }

    run_simd_and_parity_bench();

    size_t free_sram = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    size_t min_sram  = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
    uint32_t d = evaluated ? evaluated : 1U;
    uint32_t avg_dsp    = (uint32_t)(sum_dsp    / d);
    uint32_t avg_fp32   = (uint32_t)(sum_fp32   / d);
    uint32_t avg_s16_sc = (uint32_t)(sum_s16_sc / d);
    uint32_t avg_s16_sm = (uint32_t)(sum_s16_sm / d);
    uint32_t avg_s8_sc  = (uint32_t)(sum_s8_sc  / d);
    uint32_t avg_s8_sm  = (uint32_t)(sum_s8_sm  / d);
    uint32_t avg_gate = (uint32_t)(sum_gate / d);
    double tot_us = (double)(sum_dsp + sum_gate + sum_s16_sm) / (240.0 * d);

    printf("\n==================== ESP32-S3 QEMU DUAL-CORE PIPELINE SUMMARY ====================\n");
    printf("Evaluated Live Windows   : %" PRIu32 " (Alerts: %" PRIu32 ", SPSC Drops: %" PRIu32 ")\n",
           evaluated, alerts, ewids_ring_dropped(&g_rb));
    printf("Avg Cycles Core 1 DSP    : %6" PRIu32 " cycles (%6.2f us @ 240 MHz)\n", avg_dsp,    (double)avg_dsp    / 240.0);
    printf("Avg Cycles Risk Gate     : %6" PRIu32 " cycles (%6.2f us @ 240 MHz)\n", avg_gate,   (double)avg_gate   / 240.0);
    printf("Avg Cycles EWIDS FP32    : %6" PRIu32 " cycles (%6.2f us @ 240 MHz)\n", avg_fp32,   (double)avg_fp32   / 240.0);
    printf("Avg Cycles EWIDS S16 Scal: %6" PRIu32 " cycles (%6.2f us @ 240 MHz)\n", avg_s16_sc, (double)avg_s16_sc / 240.0);
    printf("Avg Cycles EWIDS S16 SIMD: %6" PRIu32 " cycles (%6.2f us @ 240 MHz)\n", avg_s16_sm, (double)avg_s16_sm / 240.0);
    printf("Avg Cycles EWIDS S8  Scal: %6" PRIu32 " cycles (%6.2f us @ 240 MHz)\n", avg_s8_sc,  (double)avg_s8_sc  / 240.0);
    printf("Avg Cycles EWIDS S8  SIMD: %6" PRIu32 " cycles (%6.2f us @ 240 MHz)\n", avg_s8_sm,  (double)avg_s8_sm  / 240.0);
    printf("Total Core 1 Window Time : %.2f us = %.4f ms / 250.0 ms (%.4f%% CPU budget)\n",
           tot_us, tot_us / 1000.0, (tot_us / 250000.0) * 100.0);
    printf("Static Context Footprint : RingBuf=%u B + DSP_Ctx=%u B (Total=%u B = %.2f KB)\n",
           (unsigned)sizeof(g_rb), (unsigned)sizeof(g_ctx),
           (unsigned)(sizeof(g_rb) + sizeof(g_ctx)),
           (double)(sizeof(g_rb) + sizeof(g_ctx)) / 1024.0);
    printf("Internal SRAM Free / Min : %u bytes / %u bytes\n", (unsigned)free_sram, (unsigned)min_sram);
    printf("==================================================================================\n");
    printf("[EWIDS-ALERT-LOG] Append, reopen and interrupted record -> %s\n",
           check_alert_log() ? "PASS" : "FAIL");
    printf("[EWIDS-CAL-PROFILE] No valid RX, profile round-trip and gate score reuse -> %s\n",
           check_calibration_profile() ? "PASS" : "FAIL");
    printf("[EWIDS-WINDOW-SSID] Timestamp boundary and SSID lookup -> %s\n",
           check_window_and_ssid() ? "PASS" : "FAIL");
    fflush(stdout);
    vTaskDelay(pdMS_TO_TICKS(200));
    vTaskDelete(NULL);
}

void app_main(void) {
    printf("\n=== EWIDS-16 ESP32-S3 QEMU Verification & CCOUNT Benchmark ===\n");
    ewids_ring_init(&g_rb);
    atomic_init(&g_core0_done, false);
    ewids_dsp_init(&g_ctx);
    g_ctx.benchmark_all_backends = true;
    xTaskCreatePinnedToCore(core1_bench_task,    "qemu_core1", 12288, NULL, 6, NULL, 1);
    xTaskCreatePinnedToCore(core0_injector_task, "qemu_core0",  8192, NULL, 5, NULL, 0);
}
