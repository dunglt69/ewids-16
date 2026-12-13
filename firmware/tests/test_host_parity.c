/*
 * EWIDS-16 Host C17 Bit-Exact Parity & 5-Attack Pipeline Verification
 */

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ewids_engine.h"
#include "ewids_model_weights.h"
#include "test_vectors.h"

static uint16_t build_beacon(
    uint8_t* out, const uint8_t bssid[6], const char* ssid,
    uint8_t ds_chan, uint64_t tsf_us, uint16_t seq_num,
    bool include_rsn, bool mfpc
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
    out[p++] = 3; out[p++] = 1; out[p++] = ds_chan;

    if (include_rsn) {
        out[p++] = 48; out[p++] = 20;
        out[p++] = 1;  out[p++] = 0;
        out[p++] = 0x00; out[p++] = 0x0F; out[p++] = 0xAC; out[p++] = 0x04;
        out[p++] = 1;  out[p++] = 0;
        out[p++] = 0x00; out[p++] = 0x0F; out[p++] = 0xAC; out[p++] = 0x04;
        out[p++] = 1;  out[p++] = 0;
        out[p++] = 0x00; out[p++] = 0x0F; out[p++] = 0xAC; out[p++] = 0x02;
        uint16_t rsn_cap = mfpc ? 0x00C0U : 0x0000U;
        out[p++] = (uint8_t)(rsn_cap & 0xFFU);
        out[p++] = (uint8_t)(rsn_cap >> 8);
    }
    return p;
}

static uint16_t build_mgmt_flood(
    uint8_t* out, uint8_t subtype, const uint8_t bssid[6],
    const uint8_t ra[6], const uint8_t ta[6], uint16_t seq_num
) {
    memset(out, 0, 48);
    out[0] = (uint8_t)((subtype & 0x0FU) << 4);
    memcpy(&out[4],  ra,    6);
    memcpy(&out[10], ta,    6);
    memcpy(&out[16], bssid, 6);
    uint16_t sc = (uint16_t)((seq_num & 0x0FFFU) << 4);
    out[22] = (uint8_t)(sc & 0xFFU);
    out[23] = (uint8_t)(sc >> 8);
    if (subtype == 12 || subtype == 10) {
        out[24] = 7; out[25] = 0;
        return 26;
    }
    out[24] = 0x31; out[25] = 0x04; out[26] = 10; out[27] = 0;
    return 32;
}

static uint16_t build_data_frame(
    uint8_t* out, const uint8_t bssid[6], const uint8_t sta[6],
    uint16_t seq_num, bool encrypted, bool is_eapol_m1
) {
    memset(out, 0, 64);
    out[0] = 0x08;
    out[1] = encrypted ? 0x42 : 0x02;
    memcpy(&out[4],  sta,   6);
    memcpy(&out[10], bssid, 6);
    memcpy(&out[16], bssid, 6);
    uint16_t sc = (uint16_t)((seq_num & 0x0FFFU) << 4);
    out[22] = (uint8_t)(sc & 0xFFU);
    out[23] = (uint8_t)(sc >> 8);
    if (!encrypted && is_eapol_m1) {
        out[24] = 0xAA; out[25] = 0xAA; out[26] = 0x03;
        out[30] = 0x88; out[31] = 0x8E;
        out[32] = 0x02; out[33] = 0x03;
        out[37] = 0x00; out[38] = 0x8A;
    }
    return 48;
}

static void feed_dense_12ap(ewids_ringbuf_t* rb, uint64_t win_start_us, uint16_t* seq_by_ap) {
    uint8_t raw[128];
    for (int ap = 0; ap < 12; ++ap) {
        uint8_t bssid[6] = { 0x10, 0x22, 0x33, 0x44, 0x55, (uint8_t)(0x10 + ap) };
        uint8_t sta[6]   = { 0x60, 0x77, 0x88, 0x99, 0xAA, (uint8_t)(0x20 + ap) };
        char ssid[20];
        snprintf(ssid, sizeof(ssid), "Office_AP_%02d", ap + 1);
        int8_t base_rssi = (int8_t)(-54 - (ap * 2));

        for (int b = 0; b < 3; ++b) {
            uint64_t ts = win_start_us + (uint64_t)(ap * 1500 + b * 82000);
            uint16_t len = build_beacon(raw, bssid, ssid, 1, ts, seq_by_ap[ap]++, true, true);
            ewids_core0_parse_and_push(rb, ts, base_rssi, -94, 24, 1, 0, (uint16_t)(len + 4), raw, len);
        }
        for (int d = 0; d < 2; ++d) {
            uint64_t ts = win_start_us + 25000ULL + (uint64_t)(ap * 2100 + d * 95000);
            uint16_t len = build_data_frame(raw, bssid, sta, seq_by_ap[ap]++, true, false);
            ewids_core0_parse_and_push(rb, ts, base_rssi, -94, 108, 1, 0, 520, raw, len);
        }
    }
}

static uint32_t drain_rb(ewids_ringbuf_t* rb, ewids_pkt_event_t* out, uint32_t max_n) {
    uint32_t n = 0;
    while (n < max_n && ewids_ring_pop(rb, &out[n])) n++;
    return n;
}

int main(void) {
    printf("=== EWIDS-16 HOST C17 PARITY & 5-ATTACK PIPELINE SUITE ===\n");

    float re[64], im[64];
    for (int i = 0; i < 64; ++i) {
        re[i] = cosf(6.28318530718f * 8.0f * (float)i / 64.0f);
        im[i] = 0.0f;
    }
    ewids_fft64_radix2(re, im);
    float bin8_e = re[8] * re[8] + im[8] * im[8];
    float tot_e  = 0.0f;
    for (int k = 1; k <= 32; ++k) tot_e += re[k] * re[k] + im[k] * im[k];
    bool fft_ok = (bin8_e / (tot_e + 1e-12f)) > 0.9999f;
    printf("[HOST-FFT64-LUT] Pure k=8 Tone Concentration: %.6f -> %s\n",
           (double)(bin8_e / (tot_e + 1e-12f)), fft_ok ? "PASS" : "FAIL");

    float max_err_fp32 = 0.0f, max_err_s16 = 0.0f, max_err_s8 = 0.0f;
    uint32_t tp = 0, tn = 0, fp = 0, fn = 0;
    uint32_t scen_tp[6] = {0}, scen_pos[6] = {0};
    float prev_a = 0.0f;
    bool has_prev = false;
    uint8_t last_scen = 0;

    for (int i = 0; i < EWIDS_TV_COUNT; ++i) {
        if (EWIDS_TV_SCENARIO[i] != last_scen) {
            last_scen = EWIDS_TV_SCENARIO[i];
            has_prev  = false;
        }
        float z[EWIDS_DIM] __attribute__((aligned(16)));
        ewids_scale_raw16(EWIDS_TV_X[i], EWIDS_FEAT_MED, EWIDS_FEAT_SCALE, z);

        float s_fp32 = ewids_infer_fp32(z);
        float s_s16  = ewids_infer_s16_scalar(z);
        float s_s8   = ewids_infer_s8_scalar(z);

        float e32 = fabsf(s_fp32 - EWIDS_TV_REF_FP32[i]);
        float e16 = fabsf(s_s16  - EWIDS_TV_REF_S16[i]);
        float e8  = fabsf(s_s8   - EWIDS_TV_REF_S8[i]);
        if (e32 > max_err_fp32) max_err_fp32 = e32;
        if (e16 > max_err_s16)  max_err_s16  = e16;
        if (e8  > max_err_s8)   max_err_s8   = e8;

        float sm  = ewids_causal_spike_step(s_s16, &prev_a, &has_prev);
        bool pred = (sm >= EWIDS_TAU_INT16_F);
        bool y    = (EWIDS_TV_LABEL[i] != 0);
        uint8_t sc = EWIDS_TV_SCENARIO[i];
        if (y) {
            scen_pos[sc]++;
            if (pred) { tp++; scen_tp[sc]++; } else { fn++; }
        } else {
            if (pred) fp++; else tn++;
        }
    }

    printf("[HOST-TV-PARITY] N=%d | max|FP32-Py|=%.3e | max|INT16-Py|=%.3e | max|INT8-Py|=%.3e\n",
           EWIDS_TV_COUNT, (double)max_err_fp32, (double)max_err_s16, (double)max_err_s8);
    printf("[HOST-TV-CONFUSION] TP=%u TN=%u FP=%u FN=%u | Deauth=%u/%u Disas=%u/%u ReAssoc=%u/%u RogueAP=%u/%u EvilTwin=%u/%u\n",
           tp, tn, fp, fn,
           scen_tp[1], scen_pos[1], scen_tp[2], scen_pos[2], scen_tp[3], scen_pos[3],
           scen_tp[4], scen_pos[4], scen_tp[5], scen_pos[5]);

    static ewids_ringbuf_t      rb;
    static ewids_dsp_ctx_t      ctx;
    static ewids_pkt_event_t    win_ev[160];
    static ewids_nvs_cal_blob_t nvs_blob;
    ewids_ring_init(&rb);
    ewids_dsp_init(&ctx);

    uint16_t seq_ap[12] = {0};
    uint64_t t_us = 1000000ULL;
    uint32_t win_id = 0, s1_fp = 0;
    float s1_max = -99.0f;
    ewids_window_result_t res;
    uint8_t raw[128];

    for (int w = 0; w < 30; ++w) {
        feed_dense_12ap(&rb, t_us, seq_ap);
        uint32_t np = drain_rb(&rb, win_ev, 160);
        ewids_core1_process_window(&ctx, win_ev, np, t_us, win_id++, &res);
        if (ctx.calibrated && res.is_alert) s1_fp++;
        if (ctx.calibrated && res.smooth_score > s1_max) s1_max = res.smooth_score;
        t_us += 250000ULL;
    }
    bool pass1 = (ctx.cal_state == EWIDS_CAL_LOCKED_CLEAN) && (ctx.bssid_count == 12) && (s1_fp == 0);
    printf("[HOST-S1] 12-AP Clean Baseline: APs=%u | FP=%u | MaxSmooth=%.3f -> %s\n",
           (unsigned)ctx.bssid_count, s1_fp, (double)s1_max, pass1 ? "PASS" : "FAIL");

    ewids_export_nvs_blob(&ctx, &nvs_blob);
    bool crc_ok = ewids_import_nvs_blob(&ctx, &nvs_blob);
    nvs_blob.feat_med[7] += 0.125f;
    bool crc_rej = !ewids_import_nvs_blob(&ctx, &nvs_blob);
    bool pass_crc = crc_ok && crc_rej;

    float med7_before = ctx.feat_med[EWIDS_FEAT_MAC_SSID_CARDINALITY];
    ewids_request_calibration(&ctx, 24);
    uint8_t ap0[6]   = { 0x10, 0x22, 0x33, 0x44, 0x55, 0x10 };
    uint8_t vic[6]   = { 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0x01 };
    uint8_t bcast[6] = { 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF };
    bool cal_rej = false, deauth_caught = false;

    for (int w = 0; w < 4; ++w) {
        feed_dense_12ap(&rb, t_us, seq_ap);
        for (int k = 0; k < 32; ++k) {
            uint64_t ts = t_us + 3000ULL + (uint64_t)(k * 6500);
            const uint8_t* dst = (k & 1) ? bcast : vic;
            uint16_t len = build_mgmt_flood(raw, 12, ap0, dst, ap0, (uint16_t)(900 + k));
            ewids_core0_parse_and_push(&rb, ts, -46, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
        }
        uint32_t np = drain_rb(&rb, win_ev, 160);
        ewids_core1_process_window(&ctx, win_ev, np, t_us, win_id++, &res);
        if (ctx.cal_state == EWIDS_CAL_REJECTED_CONTAMINATED) cal_rej = true;
        if (res.is_alert) deauth_caught = true;
        t_us += 250000ULL;
    }
    bool unpoisoned = (fabsf(ctx.feat_med[EWIDS_FEAT_MAC_SSID_CARDINALITY] - med7_before) < 1e-6f);
    bool pass2 = cal_rej && unpoisoned && deauth_caught && (strcmp(res.attack_name, "DEAUTH") == 0);
    printf("[HOST-S2] Contaminated Cal + Deauth: Rej=%d | Unpoisoned=%d | Alert=%d (%s, smooth=%.2f) -> %s\n",
           cal_rej ? 1 : 0, unpoisoned ? 1 : 0, deauth_caught ? 1 : 0, res.attack_name, (double)res.smooth_score, pass2 ? "PASS" : "FAIL");

    ctx.cal_state = EWIDS_CAL_LOCKED_CLEAN;
    for (int w = 0; w < 4; ++w) {
        feed_dense_12ap(&rb, t_us, seq_ap);
        uint32_t np = drain_rb(&rb, win_ev, 160);
        ewids_core1_process_window(&ctx, win_ev, np, t_us, win_id++, &res);
        t_us += 250000ULL;
    }

    for (int w = 0; w < 2; ++w) {
        feed_dense_12ap(&rb, t_us, seq_ap);
        for (int k = 0; k < 20; ++k) {
            uint64_t ts = t_us + 4000ULL + (uint64_t)(k * 8500);
            uint16_t len = build_mgmt_flood(raw, 10, ap0, bcast, ap0, (uint16_t)(1400 + k));
            ewids_core0_parse_and_push(&rb, ts, -47, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
        }
        uint32_t np = drain_rb(&rb, win_ev, 160);
        ewids_core1_process_window(&ctx, win_ev, np, t_us, win_id++, &res);
        t_us += 250000ULL;
    }
    bool pass3 = res.is_alert && (strcmp(res.attack_name, "DISAS") == 0);
    printf("[HOST-S3] Disas Flood: Alert=%d (%s, smooth=%.2f) -> %s\n",
           res.is_alert ? 1 : 0, res.attack_name, (double)res.smooth_score, pass3 ? "PASS" : "FAIL");

    for (int w = 0; w < 4; ++w) {
        feed_dense_12ap(&rb, t_us, seq_ap);
        uint32_t np = drain_rb(&rb, win_ev, 160);
        ewids_core1_process_window(&ctx, win_ev, np, t_us, win_id++, &res);
        t_us += 250000ULL;
    }

    for (int w = 0; w < 2; ++w) {
        feed_dense_12ap(&rb, t_us, seq_ap);
        for (int k = 0; k < 24; ++k) {
            uint8_t spoof_sta[6] = { 0xA2, 0x11, 0x22, 0x33, (uint8_t)w, (uint8_t)k };
            uint64_t ts = t_us + 3000ULL + (uint64_t)(k * 7000);
            uint16_t len = build_mgmt_flood(raw, 2, ap0, ap0, spoof_sta, (uint16_t)(1800 + k));
            ewids_core0_parse_and_push(&rb, ts, -50, -94, 12, 0, 0, (uint16_t)(len + 4), raw, len);
        }
        for (int k = 0; k < 10; ++k) {
            uint64_t ts = t_us + 9000ULL + (uint64_t)(k * 16000);
            uint16_t len = build_data_frame(raw, ap0, vic, (uint16_t)(1900 + k), false, true);
            ewids_core0_parse_and_push(&rb, ts, -50, -94, 24, 1, 0, (uint16_t)(len + 4), raw, len);
        }
        uint32_t np = drain_rb(&rb, win_ev, 160);
        ewids_core1_process_window(&ctx, win_ev, np, t_us, win_id++, &res);
        t_us += 250000ULL;
    }
    bool pass4 = res.is_alert && (strcmp(res.attack_name, "REASSOC") == 0);
    printf("[HOST-S4] (Re)Assoc & EAPOL M1 Storm: Alert=%d (%s, smooth=%.2f) -> %s\n",
           res.is_alert ? 1 : 0, res.attack_name, (double)res.smooth_score, pass4 ? "PASS" : "FAIL");

    for (int w = 0; w < 4; ++w) {
        feed_dense_12ap(&rb, t_us, seq_ap);
        uint32_t np = drain_rb(&rb, win_ev, 160);
        ewids_core1_process_window(&ctx, win_ev, np, t_us, win_id++, &res);
        t_us += 250000ULL;
    }

    uint8_t rogue_ap[6] = { 0xDE, 0xAD, 0xBE, 0xEF, 0x99, 0x01 };
    for (int w = 0; w < 2; ++w) {
        feed_dense_12ap(&rb, t_us, seq_ap);
        for (int k = 0; k < 8; ++k) {
            uint64_t ts = t_us + 6000ULL + (uint64_t)(k * 24000);
            uint16_t len = build_beacon(raw, rogue_ap, "Open_Guest_Hotspot", 1, ts, (uint16_t)(2500 + k), false, false);
            ewids_core0_parse_and_push(&rb, ts, -44, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
        }
        for (int k = 0; k < 18; ++k) {
            uint64_t ts = t_us + 10000ULL + (uint64_t)(k * 11000);
            uint16_t len = build_data_frame(raw, rogue_ap, vic, (uint16_t)(2600 + k), false, false);
            ewids_core0_parse_and_push(&rb, ts, -44, -94, 48, 1, 0, 320, raw, len);
        }
        uint32_t np = drain_rb(&rb, win_ev, 160);
        ewids_core1_process_window(&ctx, win_ev, np, t_us, win_id++, &res);
        t_us += 250000ULL;
    }
    bool pass5 = res.is_alert && (strcmp(res.attack_name, "ROGUE_AP") == 0);
    printf("[HOST-S5] Open Rogue AP: Alert=%d (%s, smooth=%.2f) -> %s\n",
           res.is_alert ? 1 : 0, res.attack_name, (double)res.smooth_score, pass5 ? "PASS" : "FAIL");

    for (int w = 0; w < 4; ++w) {
        feed_dense_12ap(&rb, t_us, seq_ap);
        uint32_t np = drain_rb(&rb, win_ev, 160);
        ewids_core1_process_window(&ctx, win_ev, np, t_us, win_id++, &res);
        t_us += 250000ULL;
    }

    uint8_t ap7[6] = { 0x10, 0x22, 0x33, 0x44, 0x55, 0x16 };
    for (int w = 0; w < 2; ++w) {
        feed_dense_12ap(&rb, t_us, seq_ap);
        for (int k = 0; k < 6; ++k) {
            uint64_t ts = t_us + 8000ULL + (uint64_t)(k * 35000);
            uint16_t len = build_beacon(raw, ap7, "Office_AP_07", 1, ts + 900000ULL, (uint16_t)(3300 + k), true, false);
            ewids_core0_parse_and_push(&rb, ts, -46, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
        }
        uint32_t np = drain_rb(&rb, win_ev, 160);
        ewids_core1_process_window(&ctx, win_ev, np, t_us, win_id++, &res);
        t_us += 250000ULL;
    }
    bool pass6 = res.is_alert && (strcmp(res.attack_name, "EVIL_TWIN") == 0);
    printf("[HOST-S6] Cross-Network Evil Twin: Alert=%d (%s, smooth=%.2f) -> %s\n",
           res.is_alert ? 1 : 0, res.attack_name, (double)res.smooth_score, pass6 ? "PASS" : "FAIL");

    if (fft_ok && max_err_fp32 < 1e-5f && max_err_s16 < 1e-5f && max_err_s8 < 1e-5f &&
        pass1 && pass_crc && pass2 && pass3 && pass4 && pass5 && pass6) {
        printf("[HOST-VERIFY] ALL 9 PARITY & ATTACK CHECKS PASSED.\n");
        return 0;
    }
    printf("[HOST-VERIFY] CHECK FAILED.\n");
    return 1;
}
