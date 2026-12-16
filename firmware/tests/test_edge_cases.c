/*
 * EWIDS-16 edge, radio-fixture, mobility and command parsing checks.
 * Covers: Silent windows, malformed frames/WDS, extreme RSSI, 10k-pkt floods, 64-BSSID LRU,
 * channel-hop isolation, 5-tier poisoned calibration rollback, exhaustive NVS CRC-32,
 * NaN/Inf stress, 2.4 GHz Bluetooth/BLE CRC-fail isolation, jumbo Wi-Fi 6/WPA3 beacons (>240 B),
 * benign user mobility Huber re-lock vs Evil Twin bimodal lock, and mobile Probe Request isolation.
 */

#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ewids_engine.h"
#include "serial_cli.h"
#include "ewids_model_weights.h"
#include "test_vectors.h"

static uint32_t g_rng = 0x5EED1624U;
static uint32_t cli_cal_windows;
static uint8_t cli_channel;

static void capture_cli_cal(uint32_t count) { cli_cal_windows = count; }
static void capture_cli_channel(uint8_t channel) { cli_channel = channel; }

static uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    g_rng = x;
    return x;
}
static float rand_uniform(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32() & 0x00FFFFFFU) / 16777216.0f);
}

static uint32_t crc32_ref(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) crc = (crc >> 1) ^ (0xEDB88320U & (uint32_t)(-(int32_t)(crc & 1U)));
    }
    return ~crc;
}

static bool result_is_finite(const ewids_window_result_t* r, const ewids_dsp_ctx_t* ctx) {
    if (!isfinite(r->score_fp32) || !isfinite(r->score_s16) || !isfinite(r->score_s8) ||
        !isfinite(r->raw_score) || !isfinite(r->smooth_score) ||
        !isfinite(r->airtime_pct) || !isfinite(r->nav_pct) || !isfinite(r->fcs_fail_pct)) {
        return false;
    }
    for (int i = 0; i < EWIDS_DIM; ++i) {
        if (!isfinite(ctx->x16_raw[i]) || !isfinite(ctx->z16_norm[i])) return false;
    }
    return true;
}

static uint16_t mk_beacon(
    uint8_t* out, const uint8_t bssid[6], const char* ssid,
    uint8_t ch, uint64_t tsf_us, uint16_t seq_num, bool mfpc, uint16_t vendor_pad_len
) {
    memset(out, 0, 512);
    out[0] = 0x80;
    memset(&out[4], 0xFF, 6);
    memcpy(&out[10], bssid, 6);
    memcpy(&out[16], bssid, 6);
    uint16_t sc = (uint16_t)((seq_num & 0x0FFFU) << 4);
    out[22] = (uint8_t)(sc & 0xFFU);
    out[23] = (uint8_t)(sc >> 8);
    for (int b = 0; b < 8; ++b) out[24 + b] = (uint8_t)((tsf_us >> (8 * b)) & 0xFFU);
    out[32] = 100; out[34] = 0x31; out[35] = 0x04;

    uint16_t p = 36;
    uint8_t slen = (uint8_t)strlen(ssid);
    out[p++] = 0; out[p++] = slen;
    memcpy(&out[p], ssid, slen); p += slen;
    out[p++] = 3; out[p++] = 1; out[p++] = ch;

    /* Optional vendor IE padding before Tag 48 to emulate jumbo Wi-Fi 6 / WPA3 beacons */
    uint16_t rem = vendor_pad_len;
    while (rem > 0U && p + 4U < 460U) {
        uint8_t chunk = (rem > 200U) ? 200U : (uint8_t)rem;
        out[p++] = 221; out[p++] = chunk;
        memset(&out[p], 0x55, chunk);
        p = (uint16_t)(p + chunk);
        rem = (uint16_t)(rem - chunk);
    }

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
    return p;
}

static uint16_t mk_deauth(uint8_t* out, const uint8_t bssid[6], uint16_t seq_num) {
    memset(out, 0, 32);
    out[0] = 0xC0;
    memset(&out[4], 0xFF, 6);
    memcpy(&out[10], bssid, 6);
    memcpy(&out[16], bssid, 6);
    uint16_t sc = (uint16_t)((seq_num & 0x0FFFU) << 4);
    out[22] = (uint8_t)(sc & 0xFFU);
    out[23] = (uint8_t)(sc >> 8);
    out[24] = 7;
    return 26;
}

static uint32_t drain_ring(ewids_ringbuf_t* rb, ewids_pkt_event_t* dst, uint32_t max_n, uint32_t* ovf_out) {
    uint32_t n = 0;
    ewids_pkt_event_t ev;
    while (ewids_ring_pop(rb, &ev)) {
        if (n < max_n) dst[n++] = ev;
        else if (ovf_out) (*ovf_out)++;
    }
    return n;
}

static void feed_clean_12ap(ewids_ringbuf_t* rb, uint64_t t_us, uint8_t ch, uint16_t seq_ap[12]) {
    uint8_t raw[512];
    for (int ap = 0; ap < 12; ++ap) {
        uint8_t bssid[6] = { 0x10, 0x22, 0x33, 0x44, ch, (uint8_t)(0x10 + ap) };
        char ssid[20];
        snprintf(ssid, sizeof(ssid), "Env_CH%02u_AP%02d", (unsigned)ch, ap);
        int8_t rssi = (int8_t)(-52 - (ap % 5) * 4);
        for (int k = 0; k < 2; ++k) {
            uint64_t ts = t_us + (uint64_t)(ap * 4000 + k * 102400);
            uint16_t len = mk_beacon(raw, bssid, ssid, ch, ts, seq_ap[ap]++, true, 0);
            ewids_core0_parse_and_push(rb, ts, rssi, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
        }
    }
}

int main(void) {
    static ewids_ringbuf_t   rb;
    static ewids_dsp_ctx_t   ctx;
    static ewids_pkt_event_t win[512];
    ewids_window_result_t    res;
    int passed = 0;
    const int total_checks = 23;

    printf("=== EWIDS-16 EDGE-CASE, NOISE & MOBILITY SUITE (%d CHECKS) ===\n", total_checks);

    /* EDGE-1: Silent / NULL windows */
    {
        ewids_dsp_init(&ctx);
        bool ok = true;
        ewids_core1_process_window(&ctx, NULL, 0, 1000000ULL, 0, &res);
        if (!result_is_finite(&res, &ctx) || res.is_alert || res.is_suspicious) ok = false;
        ewids_core1_process_window(&ctx, NULL, 5, 1250000ULL, 1, &res);
        if (!result_is_finite(&res, &ctx) || res.is_alert || res.is_suspicious) ok = false;
        ewids_pkt_event_t bad_fcs = { .rx_state = 1U };
        for (uint32_t w = 2; w < 32; ++w) {
            ewids_core1_process_window(&ctx, &bad_fcs, w % 2U, 1000000ULL + (uint64_t)w * 250000ULL, w, &res);
            if (!result_is_finite(&res, &ctx) || res.is_alert || res.is_suspicious) ok = false;
            if (!(res.unclean_flags & EWIDS_UNCLEAN_NO_VALID_RX) || ctx.calibrated ||
                ctx.cal_state != EWIDS_CAL_RUNNING || ctx.cal_clean_wins || ctx.cal_contaminated_wins) ok = false;
        }
        printf("[EDGE-01] No valid RF frames cannot complete or reject calibration (32 windows): -> %s\n",
               ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-2: Malformed lengths, RSN Tag 48 overflow fuzz, WDS 4-addr ToDS/FromDS */
    {
        ewids_ring_init(&rb);
        ewids_dsp_init(&ctx);
        static uint8_t big_buf[4096];
        for (size_t i = 0; i < sizeof(big_buf); ++i) big_buf[i] = (uint8_t)(xorshift32() & 0xFFU);
        const uint16_t lens[] = { 0, 1, 9, 10, 15, 16, 23, 24, 25, 26, 35, 36, 40, 192, 512, 4096 };
        uint64_t ts = 2000000ULL;
        bool ok = true;
        ewids_core0_parse_and_push(&rb, ts, -70, -95, 0, 0, 1, 0, NULL, 0);
        for (size_t i = 0; i < sizeof(lens) / sizeof(lens[0]); ++i) {
            big_buf[0] = 0x80; big_buf[1] = 0x00;
            if (lens[i] >= 46) { big_buf[36] = 48; big_buf[37] = 16; big_buf[44] = 0xFF; big_buf[45] = 0xFF; }
            ewids_core0_parse_and_push(&rb, ts + i * 1000ULL, -65, -95, 2, 0, 0, lens[i], big_buf, lens[i]);
        }
        uint8_t wds[80] = {0};
        const uint8_t a1[6] = { 0xA1, 1, 2, 3, 4, 5 }, a2[6] = { 0xA2, 1, 2, 3, 4, 5 }, a3[6] = { 0xA3, 1, 2, 3, 4, 5 };
        memcpy(&wds[4], a1, 6); memcpy(&wds[10], a2, 6); memcpy(&wds[16], a3, 6);
        const uint8_t* exp[4] = { a3, a1, a2, a2 };
        for (uint8_t ds = 0; ds < 4; ++ds) {
            ewids_ringbuf_t chk; ewids_ring_init(&chk);
            wds[0] = 0x88; wds[1] = ds;
            uint32_t hdr = (ds == 3) ? 32U : 26U;
            wds[hdr + 0] = 0xAA; wds[hdr + 1] = 0xAA; wds[hdr + 2] = 0x03;
            wds[hdr + 6] = 0x88; wds[hdr + 7] = 0x8E;
            wds[hdr + 9] = 3; wds[hdr + 13] = 0x00; wds[hdr + 14] = 0x8A;
            ewids_core0_parse_and_push(&chk, ts, -60, -95, 108, 1, 0, 80, wds, 80);
            if (memcmp(chk.slots[0].bssid_mac, exp[ds], 6) != 0 || chk.slots[0].eapol_msg_nr != 1) ok = false;
        }
        uint32_t np = drain_ring(&rb, win, 512, NULL);
        ewids_core1_process_window(&ctx, win, np, ts, 0, &res);
        if (!result_is_finite(&res, &ctx)) ok = false;
        /* Partial 802.11 headers must not count towards a clean calibration. */
        ewids_ring_init(&rb);
        ewids_dsp_init(&ctx);
        const uint8_t types[] = { 0x80, 0x08, 0x88, 0x88 };
        const uint16_t lengths[] = { 23, 23, 25, 31 };
        for (size_t i = 0; i < sizeof(types); ++i) {
            uint8_t partial[32] = { types[i], i == 3 ? 3 : 0 };
            ewids_core0_parse_and_push(&rb, ts, -60, -95, 12, 0, 0, lengths[i], partial, lengths[i]);
        }
        np = drain_ring(&rb, win, 512, NULL);
        ewids_core1_process_window(&ctx, win, np, ts, 0, &res);
        if (np != 4U || res.valid_pkt_count || ctx.cal_clean_wins || ctx.cal_contaminated_wins) ok = false;
        uint8_t ack[10] = { 0xD4 };
        ewids_core0_parse_and_push(&rb, ts, -60, -95, 12, 0, 0, sizeof(ack), ack, sizeof(ack));
        np = drain_ring(&rb, win, 512, NULL);
        if (np != 1U || win[0].fc_type != 1U) ok = false;
        printf("[EDGE-02] Malformed Lengths, RSN Fuzz & WDS ToDS/FromDS: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-3: Extreme RSSI & Noise Floor */
    {
        ewids_ring_init(&rb); ewids_dsp_init(&ctx);
        uint8_t raw[512]; uint8_t ap_mac[6] = { 0x02, 0xAA, 0xBB, 0xCC, 0xDD, 0x01 };
        const int8_t rv[] = { -128, -127, -100, -60, -1, 0, 127 };
        uint64_t ts = 3000000ULL;
        for (size_t i = 0; i < sizeof(rv); ++i) {
            uint16_t len = mk_beacon(raw, ap_mac, "ExtremeRSSI", 1, ts + i * 20000ULL, (uint16_t)(10 + i), true, 0);
            ewids_core0_parse_and_push(&rb, ts + i * 20000ULL, rv[i], (int8_t)(-128 + (int)i * 20), 2, 0, 0, (uint16_t)(len + 4), raw, len);
        }
        uint32_t np = drain_ring(&rb, win, 512, NULL);
        ewids_core1_process_window(&ctx, win, np, ts, 0, &res);
        bool ok = result_is_finite(&res, &ctx);
        printf("[EDGE-03] Extreme RSSI (-128..+127): -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-4: 10,000-Packet Single-Window Flood */
    {
        ewids_ring_init(&rb); ewids_dsp_init(&ctx);
        uint8_t raw[48]; uint8_t ap_mac[6] = { 0x10, 0x22, 0x33, 0x44, 0x55, 0x01 };
        uint64_t win_t0 = 4000000ULL;
        uint32_t win_cnt = 0, win_ovf = 0;
        for (uint32_t k = 0; k < 10000U; ++k) {
            uint16_t len = mk_deauth(raw, ap_mac, (uint16_t)k);
            ewids_core0_parse_and_push(&rb, win_t0 + (uint64_t)(k * 20U), -45, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
            if ((k & 255U) == 255U) {
                ewids_pkt_event_t ev;
                while (ewids_ring_pop(&rb, &ev)) {
                    if (win_cnt < 512U) win[win_cnt++] = ev; else win_ovf++;
                }
            }
        }
        ewids_pkt_event_t ev;
        while (ewids_ring_pop(&rb, &ev)) { if (win_cnt < 512U) win[win_cnt++] = ev; else win_ovf++; }
        ewids_core1_process_window(&ctx, win, win_cnt, win_t0, 0, &res);
        bool ok = (ewids_ring_flood_shed(&rb) == (10000U - EWIDS_FLOOD_MAX_PER_WIN)) &&
                  (win_cnt == 512U) && (win_ovf == (EWIDS_FLOOD_MAX_PER_WIN - 512U)) &&
                  result_is_finite(&res, &ctx);
        printf("[EDGE-04] 10,000-Pkt Flood Token Bucket: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-5: 64-BSSID Overload -> 32-Slot LRU + 12 Trusted AP Pinning */
    {
        ewids_ring_init(&rb); ewids_dsp_init(&ctx);
        uint16_t seq12[12] = {0}; uint64_t ts = 5000000ULL; uint32_t wid = 0;
        for (int w = 0; w < 26; ++w) {
            feed_clean_12ap(&rb, ts, 1, seq12);
            uint32_t np = drain_ring(&rb, win, 512, NULL);
            ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
            ts += 250000ULL;
        }
        ewids_request_calibration(&ctx, 40);
        uint8_t raw[512];
        for (int batch = 0; batch < 13; ++batch) {
            for (int k = 0; k < 4; ++k) {
                int idx = batch * 4 + k;
                uint8_t rogue[6] = { 0xCA, 0xFE, 0x00, 0x01, (uint8_t)(idx >> 4), (uint8_t)(idx & 0x0F) };
                char ssid[20]; snprintf(ssid, sizeof(ssid), "Nbr_%02d", idx);
                uint16_t len = mk_beacon(raw, rogue, ssid, 1, ts + (uint64_t)(k * 50000), 100, true, 0);
                ewids_core0_parse_and_push(&rb, ts + (uint64_t)(k * 50000), -75, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
            }
            uint32_t np = drain_ring(&rb, win, 512, NULL);
            ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
            ts += 250000ULL;
        }
        int pinned = 0;
        for (int ap = 0; ap < 12; ++ap) {
            uint8_t bssid[6] = { 0x10, 0x22, 0x33, 0x44, 1, (uint8_t)(0x10 + ap) };
            for (uint32_t s = 0; s < EWIDS_BSSID_MAX; ++s) {
                if (ctx.bssid_table[s].active && ctx.bssid_table[s].trusted &&
                    memcmp(ctx.bssid_table[s].bssid, bssid, 6) == 0) { pinned++; break; }
            }
        }
        bool ok = (ctx.bssid_count <= EWIDS_BSSID_MAX) && (pinned == 12);
        printf("[EDGE-05] 64-BSSID Overload (32-Slot LRU): Pinned=%d/12 -> %s\n", pinned, ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-6: Channel-Hop Isolation */
    {
        ewids_ring_init(&rb); ewids_dsp_init(&ctx);
        uint16_t s1[12] = {0}, s6[12] = {0}; uint64_t ts = 6000000ULL;
        for (int w = 0; w < 6; ++w) {
            feed_clean_12ap(&rb, ts, 1, s1);
            uint32_t np = drain_ring(&rb, win, 512, NULL);
            ewids_core1_process_window(&ctx, win, np, ts, (uint32_t)w, &res);
            ts += 250000ULL;
        }
        float ch1_iir = ctx.bssid_table[0].iir_slow;
        ewids_on_channel_hop(&ctx, 6);
        bool warmup_set = (ctx.post_hop_warmup == 1U) && (!ctx.has_prev_score);
        feed_clean_12ap(&rb, ts, 6, s6);
        uint32_t np = drain_ring(&rb, win, 512, NULL);
        ewids_core1_process_window(&ctx, win, np, ts, 6, &res);
        bool iso = (fabsf(ctx.bssid_table[0].iir_slow - ch1_iir) < 1e-6f) && res.in_hop_warmup && (ctx.post_hop_warmup == 0U);
        bool ok = warmup_set && iso && result_is_finite(&res, &ctx);
        printf("[EDGE-06] Channel-Hop Isolation + Warmup Padding: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-7: Poisoned Calibration Rollback (10%..100%) */
    {
        const int pcts[5] = { 10, 25, 50, 75, 100 };
        int tiers = 0; uint8_t raw[48]; uint8_t ap0[6] = { 0x10, 0x22, 0x33, 0x44, 1, 0x10 };
        for (int c = 0; c < 5; ++c) {
            ewids_ring_init(&rb); ewids_dsp_init(&ctx);
            uint16_t seq12[12] = {0}; uint64_t ts = 7000000ULL; uint32_t wid = 0;
            for (int w = 0; w < 26; ++w) {
                feed_clean_12ap(&rb, ts, 1, seq12);
                uint32_t np = drain_ring(&rb, win, 512, NULL);
                ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
                ts += 250000ULL;
            }
            ewids_nvs_cal_blob_t saved, restored;
            ewids_export_nvs_blob(&ctx, &saved);
            ewids_request_calibration(&ctx, 40);
            int n_bad = (40 * pcts[c]) / 100;
            bool accepted_prefix = false, rej = false, exact = false;
            /* Prepend one clean window, then retain every scheduled contamination trial. */
            for (int w = 0; w <= 40; ++w) {
                feed_clean_12ap(&rb, ts, 1, seq12);
                if (w >= 1 && w <= n_bad) {
                    for (int k = 0; k < 16; ++k) {
                        uint16_t len = mk_deauth(raw, ap0, (uint16_t)(500 + w * 16 + k));
                        ewids_core0_parse_and_push(&rb, ts + (uint64_t)(k * 10000), -46, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
                    }
                }
                uint32_t np = drain_ring(&rb, win, 512, NULL);
                ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
                if (w == 0) accepted_prefix = ctx.cal_clean_wins == 1U;
                if (!rej && ctx.cal_state == EWIDS_CAL_REJECTED_CONTAMINATED) {
                    rej = true;
                    ewids_export_nvs_blob(&ctx, &restored);
                    exact = (memcmp(&saved, &restored, sizeof(saved)) == 0);
                }
                ts += 250000ULL;
            }
            if (accepted_prefix && rej && exact) tiers++;
        }
        bool ok = (tiers == 5);
        printf("[EDGE-07] Poisoned Cal Rollback (5 tiers): %d/5 -> %s\n", tiers, ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-8: NVS CRC, field validation, and full RF reference restoration. */
    {
        ewids_dsp_init(&ctx);
        ctx.calib_subtype_hist[8] = 33.0f;
        ctx.base_ie_len = 112.0f;
        ctx.base_pmf_enabled = 0.75f;
        ewids_nvs_cal_blob_t blob, corrupt;
        ewids_export_nvs_blob(&ctx, &blob);
        size_t sz = sizeof(blob), rej = 0;
        for (size_t b = 0; b < sz; ++b) {
            corrupt = blob; ((uint8_t*)&corrupt)[b] ^= 0x01U;
            if (!ewids_import_nvs_blob(&ctx, &corrupt)) rej++;
        }
        corrupt = blob; corrupt.feat_scale[0] = 0.0f;
        corrupt.crc32 = crc32_ref(&corrupt, offsetof(ewids_nvs_cal_blob_t, crc32));
        bool z_rej = !ewids_import_nvs_blob(&ctx, &corrupt);
        corrupt = blob; corrupt.feat_med[3] = NAN;
        corrupt.crc32 = crc32_ref(&corrupt, offsetof(ewids_nvs_cal_blob_t, crc32));
        bool nan_rej = !ewids_import_nvs_blob(&ctx, &corrupt);
        corrupt = blob; corrupt.subtype_hist[8] = NAN;
        corrupt.crc32 = crc32_ref(&corrupt, offsetof(ewids_nvs_cal_blob_t, crc32));
        bool bad_hist_rej = !ewids_import_nvs_blob(&ctx, &corrupt);
        corrupt = blob; corrupt.version = 6U;
        corrupt.crc32 = crc32_ref(&corrupt, offsetof(ewids_nvs_cal_blob_t, crc32));
        bool old_version_rej = !ewids_import_nvs_blob(&ctx, &corrupt);
        ewids_dsp_init(&ctx);
        bool restored = ewids_import_nvs_blob(&ctx, &blob) &&
                        memcmp(ctx.calib_subtype_hist, blob.subtype_hist, sizeof(blob.subtype_hist)) == 0 &&
                        ctx.base_ie_len == blob.base_ie_len && ctx.base_pmf_enabled == blob.base_pmf_enabled;
        bool ok = restored && (rej == sz) && z_rej && nan_rej && bad_hist_rej && old_version_rej;
        printf("[EDGE-08] NVS CRC-32 Exhaustive Bit-Flip (%u/%u B): -> %s\n", (unsigned)rej, (unsigned)sz, ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-9: 1,000 Random + NaN/Inf/FLT_MAX Stress Vectors */
    {
        float max_s16 = 0.0f, max_s8 = 0.0f; int nf = 0;
        float x_raw[EWIDS_DIM], z[EWIDS_DIM], bad_sc[EWIDS_DIM];
        memcpy(bad_sc, EWIDS_FEAT_SCALE, sizeof(bad_sc));
        for (int n = 0; n < 1005; ++n) {
            for (int d = 0; d < EWIDS_DIM; ++d) {
                if (n < 1000)      x_raw[d] = rand_uniform(-50.0f, 5000.0f);
                else if (n == 1000) x_raw[d] = NAN;
                else if (n == 1001) x_raw[d] = INFINITY;
                else if (n == 1002) x_raw[d] = -INFINITY;
                else if (n == 1003) x_raw[d] = FLT_MAX;
                else { x_raw[d] = 10.0f; bad_sc[d] = 0.0f; }
            }
            ewids_scale_raw16(x_raw, EWIDS_FEAT_MED, (n == 1004) ? bad_sc : EWIDS_FEAT_SCALE, z);
            float a = ewids_infer_fp32(z), b = ewids_infer_s16_scalar(z), c = ewids_infer_s16_pie_simd(z);
            float d = ewids_infer_s8_scalar(z), e = ewids_infer_s8_pie_simd(z);
            if (!isfinite(a) || !isfinite(b) || !isfinite(c) || !isfinite(d) || !isfinite(e)) nf++;
            if (fabsf(c - b) > max_s16) max_s16 = fabsf(c - b);
            if (fabsf(e - d) > max_s8)  max_s8  = fabsf(e - d);
        }
        bool ok = (nf == 0) && (max_s16 == 0.0f) && (max_s8 == 0.0f);
        printf("[EDGE-09] 1,005 Random/NaN/Inf Stress Vectors: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-10: Live-RF Anti-Noise Regression (1-pkt +30 dB spike, Client Mgmt, WPA2 neighbor, 5.5s gap) */
    {
        ewids_ring_init(&rb); ewids_dsp_init(&ctx);
        uint16_t seq12[12] = {0}; uint64_t ts = 8000000ULL; uint32_t wid = 0;
        for (int w = 0; w < 26; ++w) {
            feed_clean_12ap(&rb, ts, 1, seq12);
            uint32_t np = drain_ring(&rb, win, 512, NULL);
            ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
            ts += 250000ULL;
        }
        uint8_t raw[512];
        uint8_t ap0[6] = { 0x10, 0x22, 0x33, 0x44, 1, 0x10 };
        uint8_t phone[6] = { 0x92, 0x11, 0x22, 0x33, 0x44, 0x55 };
        uint8_t nbr[6]   = { 0xE8, 0x94, 0xF6, 0x12, 0x34, 0x56 };
        ewids_on_channel_hop(&ctx, 6); ts += 5500000ULL; ewids_on_channel_hop(&ctx, 1);

        uint16_t len = mk_beacon(raw, ap0, "Env_CH01_AP00", 1, ts + 500ULL, seq12[0]++, true, 0);
        ewids_core0_parse_and_push(&rb, ts, -52, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
        len = mk_beacon(raw, ap0, "Env_CH01_AP00", 1, ts + 102900ULL, seq12[0]++, true, 0);
        ewids_core0_parse_and_push(&rb, ts + 102400ULL, -22, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
        len = mk_beacon(raw, ap0, "Env_CH01_AP00", 1, ts + 205300ULL, seq12[0]++, true, 0);
        ewids_core0_parse_and_push(&rb, ts + 204800ULL, -52, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
        memset(raw, 0, 32); raw[0] = 0xD0;
        memcpy(&raw[4], ap0, 6); memcpy(&raw[10], phone, 6); memcpy(&raw[16], ap0, 6);
        raw[22] = (uint8_t)((3000U << 4) & 0xFFU); raw[23] = (uint8_t)((3000U << 4) >> 8);
        ewids_core0_parse_and_push(&rb, ts + 120000ULL, -22, -94, 12, 0, 0, 36, raw, 32);
        len = mk_beacon(raw, nbr, "Neighbor_WPA2", 1, ts + 50000ULL, 777, false, 0);
        ewids_core0_parse_and_push(&rb, ts + 50000ULL, -74, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);

        uint32_t np = drain_ring(&rb, win, 512, NULL);
        ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
        bool ok = (ctx.x16_raw[EWIDS_FEAT_RSSI_DUAL_IIR_RES] < 1e-4f) &&
                  (res.seq_jumps == 0U) && (ctx.x16_raw[EWIDS_FEAT_IE_RSN_MISMATCH] < 1e-4f) &&
                  (ctx.x16_raw[EWIDS_FEAT_TSF_CLOCK_SKEW] < 0.1f) && !res.is_alert;
        printf("[EDGE-10] Live-RF Anti-Noise Regression: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-11: 2-Window Debounce FSM */
    {
        uint8_t consec = 0; uint32_t iso_fp = 0;
        for (int i = 0; i < 40; ++i) if (ewids_debounce_step((i & 1) == 0, &consec, 2U)) iso_fp++;
        consec = 0;
        const bool in[7] = { false, true, true, true, false, true, false };
        const bool ex[7] = { false, false, true, true, false, false, false };
        bool seq_ok = true;
        for (int i = 0; i < 7; ++i) if (ewids_debounce_step(in[i], &consec, 2U) != ex[i]) seq_ok = false;
        bool ok = (iso_fp == 0U) && seq_ok;
        printf("[EDGE-11] 2-Window Debounce FSM: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-12: Blind Feature-Only Replay API */
    {
        float prev_a = 0.0f; bool has_p = false; uint8_t last_sc = 0;
        float max_fp32 = 0.0f; uint32_t tp = 0, fp = 0;
        for (int i = 0; i < EWIDS_TV_COUNT; ++i) {
            if (EWIDS_TV_SCENARIO[i] != last_sc) { last_sc = EWIDS_TV_SCENARIO[i]; has_p = false; }
            ewids_eval_feature_vector(EWIDS_TV_X[i], &prev_a, &has_p, (uint32_t)i, false, &res);
            float e = fabsf(res.raw_score - EWIDS_TV_REF_FP32[i]);
            if (e > max_fp32) max_fp32 = e;
            if (EWIDS_TV_LABEL[i]) { if (res.is_alert) tp++; }
            else                   { if (res.is_alert) fp++; }
        }
        bool ok = (max_fp32 < 1e-5f) && (tp >= 55U) && (fp == 0U);
        printf("[EDGE-12] Blind Feature-Only Replay API (N=%d): TP=%u FP=%u -> %s\n", EWIDS_TV_COUNT, tp, fp, ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-13: 2.4 GHz Bluetooth / BLE / Microwave CRC-Fail (rx_state != 0) Isolation */
    {
        ewids_ring_init(&rb); ewids_dsp_init(&ctx);
        uint16_t seq12[12] = {0}; uint64_t ts = 9000000ULL; uint32_t wid = 0;
        for (int w = 0; w < 26; ++w) {
            feed_clean_12ap(&rb, ts, 1, seq12);
            uint32_t np = drain_ring(&rb, win, 512, NULL);
            ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
            ts += 250000ULL;
        }
        /* Inject 40 CRC-corrupted frames (rx_state=1) whose corrupted bytes mimic a Deauth flood */
        uint8_t ap0[6] = { 0x10, 0x22, 0x33, 0x44, 1, 0x10 };
        uint8_t raw[48];
        feed_clean_12ap(&rb, ts, 1, seq12);
        for (int k = 0; k < 40; ++k) {
            uint16_t len = mk_deauth(raw, ap0, (uint16_t)(999 + k * 37));
            ewids_core0_parse_and_push(&rb, ts + (uint64_t)(k * 5000), -58, -90, 2, 0, 1 /* FCS FAIL */, (uint16_t)(len + 4), raw, len);
        }
        uint32_t np = drain_ring(&rb, win, 512, NULL);
        ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
        bool ok = (res.n_bad_fcs == 40U) && (res.fcs_fail_pct > 50.0f) &&
                  (ctx.x16_raw[EWIDS_FEAT_DEAUTH_DISAS_RATE] == 0.0f) && !res.is_alert;
        printf("[EDGE-13] BLE/2.4GHz CRC-Fail Isolation: BadFCS=%u (%.1f%%) DeauthRate=%.1f Alert=%d -> %s\n",
               res.n_bad_fcs, (double)res.fcs_fail_pct, (double)ctx.x16_raw[EWIDS_FEAT_DEAUTH_DISAS_RATE],
               res.is_alert ? 1 : 0, ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-14: Jumbo Wi-Fi 6 / WPA3 320-Byte Beacon (Tag 48 past byte 240) + Truncation Safety */
    {
        ewids_ring_init(&rb); ewids_dsp_init(&ctx);
        uint8_t raw[512]; uint8_t ax_ap[6] = { 0x44, 0x55, 0x66, 0x77, 0x88, 0x01 };
        uint64_t ts = 10000000ULL;
        uint16_t len = mk_beacon(raw, ax_ap, "WiFi6_Mesh_WPA3", 6, ts, 42, true, 220); /* ~295 bytes */
        ewids_core0_parse_and_push(&rb, ts, -58, -94, 12, 3, 0, (uint16_t)(len + 4), raw, len);
        ewids_pkt_event_t ev;
        bool popped = ewids_ring_pop(&rb, &ev);
        bool full_ok = popped && (len > 240U) && (ev.has_rsn == 1U) && (ev.has_mfpc == 1U) && (ev.ie_truncated == 0U);

        /* Also test a forced 160-byte truncation: ie_truncated MUST be 1 so it is never mislabeled Open Rogue */
        ewids_core0_parse_and_push(&rb, ts + 1000ULL, -58, -94, 12, 3, 0, (uint16_t)(len + 4), raw, 160);
        ewids_pkt_event_t ev_t;
        bool popped_t = ewids_ring_pop(&rb, &ev_t);
        bool trunc_ok = popped_t && (ev_t.ie_truncated == 1U);
        bool ok = full_ok && trunc_ok;
        printf("[EDGE-14] Jumbo Wi-Fi 6/WPA3 Beacon (%u B): RSN=%u MFPC=%u TruncGuard=%u -> %s\n",
               (unsigned)len, (unsigned)ev.has_rsn, (unsigned)ev.has_mfpc, (unsigned)ev_t.ie_truncated,
               ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-15: Benign User Mobility (+14 dB Unimodal Drift) vs. Evil Twin Bimodal Interleaving */
    {
        ewids_ring_init(&rb); ewids_dsp_init(&ctx);
        uint16_t seq12[12] = {0}; uint64_t ts = 11000000ULL; uint32_t wid = 0;
        for (int w = 0; w < 26; ++w) {
            feed_clean_12ap(&rb, ts, 1, seq12);
            uint32_t np = drain_ring(&rb, win, 512, NULL);
            ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
            ts += 250000ULL;
        }
        uint8_t raw[512]; uint8_t ap0[6] = { 0x10, 0x22, 0x33, 0x44, 1, 0x10 };
        float slow_before = ctx.bssid_table[0].iir_slow; /* ~ -52 dBm */

        /* Simulate benign smooth relocation of sensor/AP to -66 dBm (-14 dB shift, unimodal, 0 proto anomalies) */
        for (int w = 0; w < 60; ++w) {
            for (int k = 0; k < 2; ++k) {
                uint64_t t = ts + (uint64_t)(k * 102400);
                uint16_t len = mk_beacon(raw, ap0, "Env_CH01_AP00", 1, t, seq12[0]++, true, 0);
                ewids_core0_parse_and_push(&rb, t, -66, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
            }
            uint32_t np = drain_ring(&rb, win, 512, NULL);
            ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
            ts += 250000ULL;
        }
        float slow_after_mob = ctx.bssid_table[0].iir_slow;
        bool mobility_relocked = (fabsf(slow_after_mob - (-66.0f)) < 3.5f);

        /* Now inject interleaved bimodal Evil Twin (-66 dBm real AP vs -42 dBm attacker + TSF skew) */
        float slow_before_et = ctx.bssid_table[0].iir_slow;
        for (int w = 0; w < 4; ++w) {
            for (int k = 0; k < 4; ++k) {
                uint64_t t = ts + (uint64_t)(k * 50000);
                int8_t r_cur = (k & 1) ? -42 : -66;
                uint64_t tsf_cur = (k & 1) ? (t + 800000ULL) : t;
                uint16_t len = mk_beacon(raw, ap0, "Env_CH01_AP00", 1, tsf_cur, (uint16_t)(seq12[0]++ + (k & 1 ? 50 : 0)), !(k & 1), 0);
                ewids_core0_parse_and_push(&rb, t, r_cur, -94, 2, 0, 0, (uint16_t)(len + 4), raw, len);
            }
            uint32_t np = drain_ring(&rb, win, 512, NULL);
            ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
            ts += 250000ULL;
        }
        bool et_caught = res.is_alert && (fabsf(ctx.bssid_table[0].iir_slow - slow_before_et) < 1.5f);
        bool ok = mobility_relocked && et_caught;
        printf("[EDGE-15] Mobility Re-Lock (%.1f->%.1f dBm) vs Evil-Twin Lock (Alert=%d): -> %s\n",
               (double)slow_before, (double)slow_after_mob, res.is_alert ? 1 : 0, ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-16: Passing Mobile Phone Probe Requests (subtype=4) Seq-Jump Isolation */
    {
        ewids_ring_init(&rb); ewids_dsp_init(&ctx);
        uint16_t seq12[12] = {0}; uint64_t ts = 12000000ULL; uint32_t wid = 0;
        for (int w = 0; w < 26; ++w) {
            feed_clean_12ap(&rb, ts, 1, seq12);
            uint32_t np = drain_ring(&rb, win, 512, NULL);
            ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
            ts += 250000ULL;
        }
        feed_clean_12ap(&rb, ts, 1, seq12);
        uint8_t probe[32] = {0};
        uint8_t phone[6] = { 0xDA, 0xA1, 0x19, 0x01, 0x02, 0x03 };
        probe[0] = 0x40; /* Management Probe Request (type=0, subtype=4) */
        memset(&probe[4], 0xFF, 6); memcpy(&probe[10], phone, 6); memset(&probe[16], 0xFF, 6);
        for (int k = 0; k < 12; ++k) {
            uint16_t sc = (uint16_t)(((100 + k * 27) & 0x0FFFU) << 4);
            probe[22] = (uint8_t)(sc & 0xFFU); probe[23] = (uint8_t)(sc >> 8);
            ewids_core0_parse_and_push(&rb, ts + (uint64_t)(k * 15000), -64, -94, 2, 0, 0, 36, probe, 32);
        }
        uint32_t np = drain_ring(&rb, win, 512, NULL);
        ewids_core1_process_window(&ctx, win, np, ts, wid++, &res);
        bool ok = (res.seq_jumps == 0U) && !res.is_alert;
        printf("[EDGE-16] Mobile Probe-Req Cross-Channel SN Jumps: SeqJumps=%u Alert=%d -> %s\n",
               res.seq_jumps, res.is_alert ? 1 : 0, ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    {
        ewids_ring_init(&rb);
        const uint64_t start = 50000000ULL;
        const uint64_t end = start + EWIDS_WINDOW_US;
        const uint64_t timestamps[] = {start - 1U, start, start + 1U, end - 1U, end, end + 1U};
        const uint8_t channels[] = {1U, 1U, 6U, 1U, 1U, 6U};
        for (size_t i = 0; i < sizeof(channels); ++i) {
            ewids_core0_parse_and_push_on_channel(&rb, timestamps[i], -50, -95, 2U, 0U, 1U,
                                                 20U, NULL, 0U, channels[i]);
        }
        ewids_rx_window_t first = { .start_us = start, .channel = 1U };
        ewids_collect_window(&rb, &first, win, 1U);
        bool ok = first.count == 1U && first.discarded == 2U && first.overflow == 1U &&
                  win[0].timestamp_us == start;
        ewids_rx_window_t next = { .start_us = end, .channel = 6U };
        ewids_collect_window(&rb, &next, win, 512U);
        ok = ok && next.count == 1U && next.discarded == 1U && !next.overflow &&
             win[0].timestamp_us == end + 1U && !ewids_ring_pop(&rb, NULL);
        printf("[EDGE-17] Timestamp boundary, channel isolation and overflow: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    {
        ewids_ring_init(&rb);
        static ewids_ssid_cache_t cache;
        const uint8_t ap[] = {0x10, 0x22, 0x33, 0x44, 1, 0x16};
        const uint8_t other[] = {0x10, 0x22, 0x33, 0x44, 1, 0x17};
        const char name[] = "Lab-WiFi_abcdefghijklmnopqrstuvw";
        uint8_t raw[512];
        const uint64_t when = 51000000ULL;
        uint16_t len = mk_beacon(raw, ap, name, 1U, when, 0U, true, 0U);
        ewids_core0_parse_and_push(&rb, when, -50, -94, 2, 0, 0, (uint16_t)(len + 4U), raw, len);
        bool ok = ewids_ring_pop(&rb, &win[0]) && win[0].ssid_len == EWIDS_SSID_MAX_LEN;
        ewids_ssid_remember(&cache, &win[0]);
        char rendered[EWIDS_SSID_MAX_LEN + 1U];
        ok = ok && ewids_ssid_display(&cache, ap, when, rendered) && strcmp(rendered, name) == 0 &&
             !ewids_ssid_display(&cache, other, when, rendered);
        win[0].ssid[0] = 0U;
        win[0].ssid_len = 1U;
        ewids_ssid_remember(&cache, &win[0]);
        ok = ok && ewids_ssid_display(&cache, ap, when, rendered) && strcmp(rendered, name) == 0;
        win[0].ssid_len = 2U;
        win[0].ssid[1] = 'A';
        ewids_ssid_remember(&cache, &win[0]);
        ok = ok && ewids_ssid_display(&cache, ap, when, rendered) && strcmp(rendered, "?A") == 0 &&
             !ewids_ssid_display(&cache, ap, when + 60000001ULL, rendered);
        printf("[EDGE-18] SSID length, case, BSSID matching, hidden name, binary byte and expiry: -> %s\n",
               ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    {
        ewids_dsp_init(&ctx);
        ctx.cal_state = EWIDS_CAL_LOCKED_CLEAN;
        ctx.calibrated = true;
        ewids_on_channel_hop(&ctx, 6U);
        ewids_pkt_event_t frame = { .timestamp_us = 53000000ULL, .fc_type = 1U, .rate_half_mbps = 12U };
        ewids_core1_process_window(&ctx, &frame, 1U, frame.timestamp_us, 0U, &res);
        bool ok = res.in_hop_warmup && res.cycles_risk_gate && !res.cycles_fp32 &&
                  res.raw_score == ewids_score_fp32(ctx.z16_norm);
        ewids_core1_process_window(&ctx, NULL, 0U, frame.timestamp_us + EWIDS_WINDOW_US, 1U, &res);
        ok = ok && !res.cycles_risk_gate && res.cycles_fp32 && !res.is_alert &&
             res.raw_score == ewids_score_fp32(ctx.z16_norm);
        /* A rejected first calibration still has the training reference. */
        ewids_dsp_init(&ctx);
        ewids_pkt_event_t bad = { .fc_type = 0U, .fc_subtype = 12U, .rate_half_mbps = 12U };
        for (uint32_t i = 0; i < 3U; ++i) {
            bad.timestamp_us = 54000000ULL + i * EWIDS_WINDOW_US;
            ewids_core1_process_window(&ctx, &bad, 1U, bad.timestamp_us, i, &res);
        }
        ok = ok && ctx.cal_state == EWIDS_CAL_REJECTED_CONTAMINATED && ctx.calibrated && !ctx.backup_valid;
        frame.timestamp_us = bad.timestamp_us + EWIDS_WINDOW_US;
        ewids_core1_process_window(&ctx, &frame, 1U, frame.timestamp_us, 3U, &res);
        ok = ok && res.cycles_risk_gate && res.raw_score == ewids_score_fp32(ctx.z16_norm);
        printf("[EDGE-19] Single score when scaling is unchanged: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    {
        const ewids_cli_callbacks_t callbacks = {
            .on_cal_request = capture_cli_cal, .on_replay_cal = capture_cli_cal,
            .on_set_channel = capture_cli_channel,
        };
        char commands[][48] = {"cal:32", "ch:6", "CAL:65536", "CAL:8junk",
                               "CALX", "RCAL:-8", "CAL:999999999999999999999999", "CH:1junk"};
        for (size_t i = 0; i < sizeof(commands) / sizeof(commands[0]); ++i) {
            ewids_cli_dispatch_line(commands[i], &callbacks);
        }
        bool ok = cli_cal_windows == 32U && cli_channel == 6U;
        printf("[EDGE-20] Complete decimal arguments and bounded calibration: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-21: transitions cannot train the baseline or hide protocol events. */
    {
        ewids_dsp_init(&ctx);
        ewids_request_calibration(&ctx, 40U);
        ewids_pkt_event_t pkt = { .fc_type = 1U, .rate_half_mbps = 12U };
        ewids_on_channel_hop(&ctx, 6U);
        ewids_core1_process_window(&ctx, &pkt, 1U, 0U, 0U, &res);
        bool ok = res.in_hop_warmup && ctx.cal_settle_wins == 1U &&
                  !ctx.cal_clean_wins && !ctx.cal_contaminated_wins;
        for (uint32_t i = 1; i <= 8; ++i) {
            pkt.timestamp_us = i * EWIDS_WINDOW_US;
            pkt.fc_type = i % 2U ? 1U : 0U;
            pkt.fc_subtype = i % 2U ? 13U : 12U;
            if (!(i % 2U)) ewids_on_channel_hop(&ctx, i % 4U ? 11U : 6U);
            ewids_core1_process_window(&ctx, &pkt, 1U, pkt.timestamp_us, i, &res);
            if (ctx.cal_clean_wins != (i + 1U) / 2U || ctx.cal_contaminated_wins != i / 2U ||
                (i < 8U && ctx.cal_state != EWIDS_CAL_RUNNING)) ok = false;
        }
        ok = ok && ctx.cal_state == EWIDS_CAL_REJECTED_CONTAMINATED &&
             (ctx.cal_reject_flags & EWIDS_UNCLEAN_DEAUTH_DISAS);
        ewids_request_calibration(&ctx, 40U);
        ok = ok && !ctx.cal_reject_flags && !ctx.cal_settle_wins && !ctx.cal_contaminated_wins;
        printf("[EDGE-21] Calibration transition isolation and cumulative rejection: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-22: equal short bitmap slots are not proof of a shared SSID.
     * test-005 and test-070 collide in slot 87. test-174 maps to zero. */
    {
        const char* names[][2] = {
            {"test-005", "test-070"}, {"test-005", "test-005"}, {"test-174", "test-174"}
        };
        bool ok = true;
        for (unsigned k = 0; k < 3; ++k) {
            ewids_dsp_init(&ctx);
            ewids_ring_init(&rb);
            for (unsigned j = 0; j < 2; ++j) {
                uint8_t buf[512], mac[6] = {2, 3, 4, 5, 6, (uint8_t)(7 + j)};
                uint64_t ts = 1000000ULL + j * EWIDS_WINDOW_US;
                uint16_t len = mk_beacon(buf, mac, names[k][j], 1, ts, 10, true, 0);
                ewids_core0_parse_and_push(&rb, ts, -60, -95, 12, 0, 0, len + 4U, buf, len);
                if (drain_ring(&rb, win, 512, NULL) != 1U) { ok = false; break; }
                ewids_core1_process_window(&ctx, win, 1U, ts, j, &res);
                if (!j) {
                    if (!ctx.bssid_table[0].active) ok = false;
                    ctx.bssid_table[0].trusted = 1U;
                }
            }
            if (!!(res.unclean_flags & EWIDS_UNCLEAN_SSID_CLONE) != (k != 0U)) ok = false;
        }
        printf("[EDGE-22] SSID slot collision, true match and zero slot: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    /* EDGE-23: same-name windows can neither train an unknown AP into
     * the profile nor defer rejection indefinitely on a fixed channel. */
    {
        ewids_dsp_init(&ctx);
        ewids_ring_init(&rb);
        uint8_t buf[512], mac[6] = {2, 3, 4, 5, 6, 7};
        bool ok = true;
        for (unsigned w = 0; w < 12; ++w) {
            uint64_t ts = 1000000ULL + w * EWIDS_WINDOW_US;
            uint16_t len = mk_beacon(buf, mac, "Lab", 1, ts, (uint16_t)w, true, 0);
            ewids_core0_parse_and_push(&rb, ts, -60, -95, 12, 0, 0, len + 4U, buf, len);
            if (drain_ring(&rb, win, 512, NULL) != 1U) { ok = false; break; }
            ewids_core1_process_window(&ctx, win, 1U, ts, w, &res);
            if (!w) {
                ctx.bssid_table[0].trusted = 1U;
                ctx.cal_state = EWIDS_CAL_LOCKED_CLEAN;
                ctx.calibrated = true;
                ewids_request_calibration(&ctx, 8U);
                mac[5]++;
            } else {
                if (res.unclean_flags != EWIDS_UNCLEAN_SSID_CLONE || ctx.cal_clean_wins ||
                    ctx.bssid_count != 1U || ctx.cal_shared_wins != (w > 8U ? 8U : w) ||
                    ctx.cal_contaminated_wins != (w > 8U ? w - 8U : 0U)) ok = false;
            }
        }
        ok = ok && ctx.cal_state == EWIDS_CAL_REJECTED_CONTAMINATED;
        printf("[EDGE-23] Shared SSID exclusion and bounded fallback: -> %s\n", ok ? "PASS" : "FAIL");
        if (ok) passed++;
    }

    if (passed == total_checks) {
        printf("[EDGE-VERIFY] ALL %d / %d EDGE-CASE, NOISE & MOBILITY CHECKS PASSED.\n", passed, total_checks);
        return 0;
    }
    printf("[EDGE-VERIFY] FAILED: %d / %d passed.\n", passed, total_checks);
    return 1;
}
