#include "ewids_engine.h"
#include "ewids_fp32.h"
#ifdef EWIDS_REFERENCE_KERNELS
#include "ewids_model_weights.h"
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(ewids_bssid_entry_t) == 64U, "ewids_bssid_entry_t must be 64 bytes");
_Static_assert(sizeof(ewids_nvs_cal_blob_t) == 2400U, "ewids_nvs_cal_blob_t must be 2400 bytes");
_Static_assert((EWIDS_RING_CAPACITY & (EWIDS_RING_CAPACITY - 1U)) == 0U, "EWIDS_RING_CAPACITY must be power of two");
_Static_assert((EWIDS_MAC_TABLE_SLOTS & (EWIDS_MAC_TABLE_SLOTS - 1U)) == 0U, "EWIDS_MAC_TABLE_SLOTS must be power of two");

#if defined(__XTENSA__) && defined(CONFIG_IDF_TARGET_ESP32S3)
#include "esp_cpu.h"
static inline uint32_t read_cycles(void) { return (uint32_t)esp_cpu_get_cycle_count(); }
#elif defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
static inline uint32_t read_cycles(void) { return (uint32_t)__rdtsc(); }
#else
static inline uint32_t read_cycles(void) { return 0U; }
#endif

/* 1 = ambient multi-AP traffic density channel adapted during clean local calibration;
 * 0 = protocol/RF anomaly channel kept at the trained normal baseline. */
static const uint8_t EWIDS_IS_AMBIENT[EWIDS_DIM] = {
    0, /* EWIDS_FEAT_DEAUTH_DISAS_RATE     */
    1, /* EWIDS_FEAT_MGMT_SUBTYPE_ENTROPY  */
    1, /* EWIDS_FEAT_SUBTYPE_JS_DIVERGENCE */
    0, /* EWIDS_FEAT_UNPROT_BCAST_SCORE    */
    0, /* EWIDS_FEAT_SEQ_GAP_RATIO         */
    0, /* EWIDS_FEAT_IE_RSN_MISMATCH       */
    0, /* EWIDS_FEAT_TSF_CLOCK_SKEW        */
    1, /* EWIDS_FEAT_MAC_SSID_CARDINALITY  */
    0, /* EWIDS_FEAT_RSSI_DUAL_IIR_RES     */
    1, /* EWIDS_FEAT_BEACON_FFT_COMB_RATIO */
    1, /* EWIDS_FEAT_HAAR_DWT_BURST_RATIO  */
    1, /* EWIDS_FEAT_PSD_SPECTRAL_FLATNESS */
    1, /* EWIDS_FEAT_NAV_AIRTIME_RATIO     */
    1, /* EWIDS_FEAT_RF_AIRTIME_UTIL       */
    1, /* EWIDS_FEAT_RETRY_PWRMGT_SCORE    */
    0  /* EWIDS_FEAT_EAPOL_HANDSHAKE_ASYM  */
};

static inline float sym_log1p_f32(float x) {
    return (x >= 0.0f) ? log1pf(x) : -log1pf(-x);
}

/* sum_j ln(1 + v_j^2 / nu) with a single logf() call instead of n log1pf() calls.
 * The running product of the factors (each >= 1) is renormalised to [1, 2) after every
 * multiplication by moving its binary exponent into an integer counter. That step is exact,
 * so the product cannot overflow and the only extra rounding is one float multiply per term.
 * ln(2) is split (Cody-Waite) so that exp2 * ln2_hi is exact for |exp2| < 512. */
static EWIDS_HOT_FN float sum_log1p_sq(const float* v, int n, float inv_nu) {
    float mant = 1.0f;
    int32_t exp2 = 0;
    for (int j = 0; j < n; ++j) {
        mant *= 1.0f + (v[j] * v[j]) * inv_nu;
        uint32_t bits;
        memcpy(&bits, &mant, sizeof bits);
        uint32_t biased = (bits >> 23) & 0xFFu;
        if (biased == 0xFFu) return INFINITY;
        exp2 += (int32_t)biased - 127;
        bits = (bits & 0x007FFFFFu) | 0x3F800000u;
        memcpy(&mant, &bits, sizeof bits);
    }
    const float ln2_hi = 0.693145751953125f;
    const float ln2_lo = 1.42860677e-06f;
    return (float)exp2 * ln2_hi + (logf(mant) + (float)exp2 * ln2_lo);
}

static inline float clamp_f32(float v, float lo, float hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static uint32_t hash_bytes(const uint8_t* bytes, size_t len) {
    uint32_t h = 2166136261U;
    for (size_t i = 0; i < len; ++i) {
        h ^= bytes[i];
        h *= 16777619U;
    }
    return h;
}

static uint8_t hash_mac_slot(const uint8_t* bytes, size_t len) {
    return (uint8_t)(hash_bytes(bytes, len) & (EWIDS_MAC_TABLE_SLOTS - 1U));
}

static uint32_t crc32_compute(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= p[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320U & (uint32_t)(-(int32_t)(crc & 1U)));
        }
    }
    return ~crc;
}

static inline bool mac_is_zero_or_bcast(const uint8_t m[6]) {
    bool all0 = true;
    bool allf = true;
    for (int i = 0; i < 6; ++i) {
        if (m[i] != 0x00U) all0 = false;
        if (m[i] != 0xFFU) allf = false;
    }
    return all0 || allf;
}

const char* ewids_cal_state_name(ewids_cal_state_t state) {
    switch (state) {
        case EWIDS_CAL_BOOT_INIT:             return "BOOT_INIT";
        case EWIDS_CAL_RUNNING:               return "CALIBRATING";
        case EWIDS_CAL_LOCKED_CLEAN:          return "LOCKED_CLEAN";
        case EWIDS_CAL_REJECTED_CONTAMINATED: return "REJECTED_CONTAM";
        default:                              return "UNKNOWN";
    }
}

void ewids_ring_init(ewids_ringbuf_t* rb) {
    if (!rb) return;
    memset(rb, 0, sizeof(*rb));
    atomic_init(&rb->head, 0U);
    atomic_init(&rb->tail, 0U);
    atomic_init(&rb->dropped_pkts, 0U);
    atomic_init(&rb->flood_shed_pkts, 0U);
}

/*
 * Core 0: O(1) passive IEEE 802.11 Layer-2 header parser -> lock-free SPSC ring.
 * Never parses user application payload bytes; rejects malformed lengths safely.
 */
bool ewids_core0_parse_and_push_on_channel(
    ewids_ringbuf_t* rb,
    uint64_t timestamp_us,
    int8_t rssi_dbm,
    int8_t noise_floor_dbm,
    uint8_t rate_half_mbps,
    uint8_t sig_mode,
    uint8_t rx_state,
    uint16_t sig_len,
    const uint8_t* payload,
    uint16_t cap_len,
    uint8_t rx_channel
) {
    if (!rb) return false;

    uint64_t bucket_id = timestamp_us / EWIDS_WINDOW_US;
    if (bucket_id != rb->cur_bucket_id) {
        rb->cur_bucket_id  = bucket_id;
        rb->bucket_pkt_cnt = 0U;
    }
    if (rb->bucket_pkt_cnt >= EWIDS_FLOOD_MAX_PER_WIN) {
        atomic_fetch_add_explicit(&rb->flood_shed_pkts, 1U, memory_order_relaxed);
        return true;
    }
    rb->bucket_pkt_cnt++;

    uint32_t head = atomic_load_explicit(&rb->head, memory_order_relaxed);
    uint32_t next_head = (head + 1U) & (EWIDS_RING_CAPACITY - 1U);
    if (next_head == atomic_load_explicit(&rb->tail, memory_order_acquire)) {
        atomic_fetch_add_explicit(&rb->dropped_pkts, 1U, memory_order_relaxed);
        return false;
    }

    ewids_pkt_event_t ev;
    memset(&ev, 0, sizeof(ev));
    ev.timestamp_us    = timestamp_us;
    ev.rssi_dbm        = rssi_dbm;
    ev.noise_floor_dbm = noise_floor_dbm;
    ev.rate_half_mbps  = (rate_half_mbps > 0U) ? rate_half_mbps : 12U;
    ev.sig_mode        = sig_mode;
    ev.rx_state        = rx_state;
    ev.sig_len         = sig_len;
    ev.rx_channel      = rx_channel;

    /* Preserve CRC/PHY-corrupted frames as PHY interference telemetry only; never parse corrupted bytes */
    if (rx_state != 0U || !payload || cap_len < 10U) {
        ev.fc_type = 3U;
        rb->slots[head] = ev;
        atomic_store_explicit(&rb->head, next_head, memory_order_release);
        return true;
    }

    uint8_t b0 = payload[0];
    uint8_t b1 = payload[1];
    ev.fc_type    = (b0 >> 2) & 0x03U;
    ev.fc_subtype = (b0 >> 4) & 0x0FU;
    ev.fc_flags   = b1;

    /* A short control frame (e.g. ACK) is legal. Never treat a partial
     * management/data header as a usable observation for calibration. */
    uint32_t hdr_len = 24U;
    if (ev.fc_type == 2U) {
        if ((ev.fc_flags & 0x03U) == 0x03U) hdr_len += 6U;
        if (ev.fc_subtype & 0x08U) {
            hdr_len += 2U;
            if (ev.fc_flags & 0x80U) hdr_len += 4U;
        }
    }
    if ((ev.fc_type == 0U || ev.fc_type == 2U) && cap_len < hdr_len) {
        ev.fc_type = 3U;
        rb->slots[head] = ev;
        atomic_store_explicit(&rb->head, next_head, memory_order_release);
        return true;
    }

    uint16_t dur_raw = (uint16_t)payload[2] | ((uint16_t)payload[3] << 8);
    if ((dur_raw & 0x8000U) == 0U) {
        ev.nav_duration_us = dur_raw & 0x7FFFU;
    }

    memcpy(ev.ra_mac, &payload[4], 6U);
    ev.is_broadcast_ra = (payload[4] == 0xFFU && payload[5] == 0xFFU && payload[6] == 0xFFU &&
                          payload[7] == 0xFFU && payload[8] == 0xFFU && payload[9] == 0xFFU) ? 1U : 0U;

    if (cap_len >= 16U) {
        memcpy(ev.ta_mac, &payload[10], 6U);
        ev.ta_hash = hash_mac_slot(ev.ta_mac, 6U);
    }

    if (ev.fc_type == 0U || ev.fc_type == 2U) {
        const uint8_t* bssid_ptr = &payload[16];
        if (ev.fc_type == 2U) {
            uint8_t ds = ev.fc_flags & 0x03U;
            if (ds == 0x01U)      bssid_ptr = &payload[4];  /* ToDS=1, FromDS=0: Addr1 = BSSID */
            else if (ds == 0x02U) bssid_ptr = &payload[10]; /* ToDS=0, FromDS=1: Addr2 = BSSID */
            else if (ds == 0x03U) bssid_ptr = &payload[10]; /* WDS 4-addr: Addr2 = transmitter AP */
        }
        memcpy(ev.bssid_mac, bssid_ptr, 6U);
        ev.bssid_hash = hash_mac_slot(bssid_ptr, 6U);
        ev.bssid_tag  = ((uint16_t)bssid_ptr[4] << 8) | (uint16_t)bssid_ptr[5];
        uint16_t sc   = (uint16_t)payload[22] | ((uint16_t)payload[23] << 8);
        ev.seq_num    = (sc >> 4) & 0x0FFFU;
    }

    if (ev.fc_type == 0U) {
        if ((ev.fc_subtype == 12U || ev.fc_subtype == 10U) && cap_len >= 26U) {
            ev.reason_code = (uint16_t)payload[24] | ((uint16_t)payload[25] << 8);
        } else if ((ev.fc_subtype == 8U || ev.fc_subtype == 5U) && cap_len >= 36U) {
            uint64_t tsf = 0ULL;
            for (int i = 0; i < 8; ++i) {
                tsf |= ((uint64_t)payload[24 + i]) << (8 * i);
            }
            ev.tsf_us             = tsf;
            ev.beacon_interval_tu = (uint16_t)payload[32] | ((uint16_t)payload[33] << 8);

            uint32_t expected_ie_end = (sig_len >= 40U) ? (uint32_t)(sig_len - 4U) : (uint32_t)cap_len;
            uint32_t end_pos = (cap_len >= sig_len && cap_len >= 40U) ? (uint32_t)(cap_len - 4U) : (uint32_t)cap_len;
            ev.ie_truncated  = (end_pos < expected_ie_end) ? 1U : 0U;

            uint32_t pos = 36U;
            uint32_t total_ie_len = 0U;
            while (pos + 2U <= end_pos) {
                uint8_t tag_id  = payload[pos];
                uint8_t tag_len = payload[pos + 1U];
                if (pos + 2U + (uint32_t)tag_len > end_pos) {
                    ev.ie_truncated = 1U;
                    break;
                }
                total_ie_len += tag_len;
                const uint8_t* val = &payload[pos + 2U];

                if (tag_id == 0U && tag_len > 0U && tag_len <= EWIDS_SSID_MAX_LEN && ev.ssid_len == 0U) {
                    ev.ssid_hash = hash_mac_slot(val, tag_len);
                    ev.ssid_len = tag_len;
                    memcpy(ev.ssid, val, tag_len);
                } else if (tag_id == 3U && tag_len == 1U) {
                    ev.ds_chan = val[0];
                } else if (tag_id == 48U && tag_len >= 8U) {
                    /* Overflow-safe IEEE 802.11i RSN IE (Tag 48) capability parser */
                    ev.has_rsn = 1U;
                    uint32_t rpos = 6U;
                    if (rpos + 2U <= (uint32_t)tag_len) {
                        uint32_t pw_cnt = (uint32_t)val[rpos] | ((uint32_t)val[rpos + 1U] << 8);
                        if (pw_cnt <= 64U && rpos + 2U + 4U * pw_cnt + 2U <= (uint32_t)tag_len) {
                            rpos += 2U + 4U * pw_cnt;
                            uint32_t akm_cnt = (uint32_t)val[rpos] | ((uint32_t)val[rpos + 1U] << 8);
                            if (akm_cnt <= 64U && rpos + 2U + 4U * akm_cnt + 2U <= (uint32_t)tag_len) {
                                rpos += 2U + 4U * akm_cnt;
                                uint16_t rsn_cap = (uint16_t)val[rpos] | ((uint16_t)val[rpos + 1U] << 8);
                                if (rsn_cap & 0x0080U) ev.has_mfpc = 1U;
                                if (rsn_cap & 0x0040U) ev.has_mfpr = 1U;
                            }
                        }
                    }
                }
                pos += 2U + (uint32_t)tag_len;
            }
            ev.ie_total_len = (total_ie_len <= 0xFFFFU) ? (uint16_t)total_ie_len : 0xFFFFU;
        }
    } else if (ev.fc_type == 2U && (ev.fc_flags & 0x40U) == 0U) {
        if ((uint32_t)cap_len >= hdr_len + 15U) {
            const uint8_t* llc = &payload[hdr_len];
            if (llc[0] == 0xAAU && llc[1] == 0xAAU && llc[2] == 0x03U &&
                llc[6] == 0x88U && llc[7] == 0x8EU) {
                ev.is_eapol = 1U;
                const uint8_t* eap = llc + 8;
                if (eap[1] == 3U) {
                    uint16_t key_info = ((uint16_t)eap[5] << 8) | eap[6];
                    bool has_ack = (key_info & 0x0080U) != 0U;
                    bool has_mic = (key_info & 0x0100U) != 0U;
                    bool has_ins = (key_info & 0x0040U) != 0U;
                    if (has_ack && !has_mic)                ev.eapol_msg_nr = 1U;
                    else if (!has_ack && has_mic)           ev.eapol_msg_nr = 2U;
                    else if (has_ack && has_mic && has_ins) ev.eapol_msg_nr = 3U;
                    else                                    ev.eapol_msg_nr = 4U;
                }
            }
        }
    }

    rb->slots[head] = ev;
    atomic_store_explicit(&rb->head, next_head, memory_order_release);
    return true;
}

void ewids_collect_window(ewids_ringbuf_t* rb, ewids_rx_window_t* window,
                          ewids_pkt_event_t* events, uint32_t capacity) {
    const uint32_t mask = EWIDS_RING_CAPACITY - 1U;
    uint32_t tail = atomic_load_explicit(&rb->tail, memory_order_relaxed);
    const uint32_t head = atomic_load_explicit(&rb->head, memory_order_acquire);
    while (tail != head) {
        const ewids_pkt_event_t* event = &rb->slots[tail];
        if (event->timestamp_us >= window->start_us + EWIDS_WINDOW_US) break;
        if (event->timestamp_us < window->start_us || event->rx_channel != window->channel) {
            window->discarded++;
        } else if (window->count < capacity) {
            events[window->count++] = *event;
        } else {
            window->overflow++;
        }
        tail = (tail + 1U) & mask;
        atomic_store_explicit(&rb->tail, tail, memory_order_release);
    }
}

void ewids_ssid_remember(ewids_ssid_cache_t* cache, const ewids_pkt_event_t* event) {
    if (event->rx_state != 0U || event->ssid_len == 0U || event->ssid_len > EWIDS_SSID_MAX_LEN ||
        mac_is_zero_or_bcast(event->bssid_mac)) return;
    bool visible = false;
    for (uint8_t i = 0; i < event->ssid_len; ++i) visible |= event->ssid[i] != 0U;
    if (!visible) return;

    ewids_ssid_entry_t* slot = &cache->entries[0];
    for (uint32_t i = 0; i < EWIDS_BSSID_MAX; ++i) {
        ewids_ssid_entry_t* entry = &cache->entries[i];
        if (entry->len && memcmp(entry->bssid, event->bssid_mac, sizeof(entry->bssid)) == 0) {
            if (event->timestamp_us < entry->seen_us) return;
            slot = entry;
            break;
        }
        if (!entry->len || (slot->len && entry->seen_us < slot->seen_us)) slot = entry;
    }
    slot->seen_us = event->timestamp_us;
    slot->len = event->ssid_len;
    memcpy(slot->bssid, event->bssid_mac, sizeof(slot->bssid));
    memcpy(slot->name, event->ssid, slot->len);
}

bool ewids_ssid_display(const ewids_ssid_cache_t* cache, const uint8_t bssid[6],
                       uint64_t now_us, char out[EWIDS_SSID_MAX_LEN + 1U]) {
    out[0] = '\0';
    for (uint32_t i = 0; i < EWIDS_BSSID_MAX; ++i) {
        const ewids_ssid_entry_t* entry = &cache->entries[i];
        if (entry->len && now_us >= entry->seen_us && now_us - entry->seen_us <= 60000000ULL &&
            memcmp(entry->bssid, bssid, sizeof(entry->bssid)) == 0) {
            for (uint8_t j = 0; j < entry->len; ++j) {
                uint8_t c = entry->name[j];
                out[j] = (c >= 32U && c <= 126U) ? (char)c : '?';
            }
            out[entry->len] = '\0';
            return true;
        }
    }
    return false;
}

void ewids_scale_raw16(
    const float x_raw[EWIDS_DIM],
    const float med[EWIDS_DIM],
    const float scale[EWIDS_DIM],
    float z_out[EWIDS_DIM]
) {
    for (int i = 0; i < EWIDS_DIM; ++i) {
        float xv = isfinite(x_raw[i]) ? x_raw[i] : 0.0f;
        float md = isfinite(med[i]) ? med[i] : 0.0f;
        float sc = (isfinite(scale[i]) && scale[i] > 1e-6f) ? scale[i] : 1.0f;
        float xl = sym_log1p_f32(xv);
        float z  = (xl - md) / sc;
        if (!isfinite(z)) z = 0.0f;
        z_out[i] = clamp_f32(z, -32.0f, 32.0f);
    }
}

float ewids_causal_spike_step(float a_curr, float* prev_a, bool* has_prev) {
    if (!(*has_prev)) {
        *prev_a   = a_curr;
        *has_prev = true;
        return a_curr;
    }
    float mn = (a_curr < *prev_a) ? a_curr : *prev_a;
    float s  = 0.75f * a_curr + 0.25f * mn;
    *prev_a  = a_curr;
    return s;
}

bool ewids_debounce_step(bool raw_alert, uint8_t* consec_hits, uint8_t req_hits) {
    if (!consec_hits) return raw_alert;
    uint8_t k = (req_hits >= 1U) ? req_hits : 1U;
    if (raw_alert) {
        if (*consec_hits < 255U) {
            (*consec_hits)++;
        }
    } else {
        *consec_hits = 0U;
    }
    return (*consec_hits >= k);
}

static const char* classify_telemetry_tag(const float x_raw[EWIDS_DIM]) {
    if (x_raw[EWIDS_FEAT_DEAUTH_DISAS_RATE] >= 4.0f) {
        return "DEAUTH/DISAS";
    }
    if (x_raw[EWIDS_FEAT_EAPOL_HANDSHAKE_ASYM] >= 3.0f) {
        return "REASSOC";
    }
    if (x_raw[EWIDS_FEAT_IE_RSN_MISMATCH] >= 1.0f ||
        x_raw[EWIDS_FEAT_TSF_CLOCK_SKEW]  >= 2.0f ||
        x_raw[EWIDS_FEAT_RSSI_DUAL_IIR_RES] >= 8.0f) {
        return "EVIL_TWIN/ROGUE";
    }
    return "L2_ANOMALY";
}

/* Interleave two independent accumulators without changing dot-product order.
 * All layers have an even output width. Only this detector can issue alerts. */
static inline __attribute__((always_inline))
void tile_dense(const float *x, const float *w, const float *bias,
                float *out, int rows, int cols, bool relu) {
    for (int j = 0; j < rows; j += 2) {
        float sums[2];
        for (int lane = 0; lane < 2; lane++)
            sums[lane] = bias ? bias[j + lane] : 0.0f;
        for (int k = 0; k < cols; k++) {
            const float a = x[k];
            for (int lane = 0; lane < 2; lane++)
                sums[lane] += w[(j + lane) * cols + k] * a;
        }
        for (int lane = 0; lane < 2; lane++)
            out[j + lane] = relu && !(sums[lane] > 0.0f) ? 0.0f : sums[lane];
    }
}

EWIDS_HOT_FN float ewids_score_fp32(const float z[EWIDS_DIM]) {
    float centered[16], y[16], h1[16], h2[8], h3[16], pred[16];
    const float inv = 1.0f / FP32_NU;
    for (int i = 0; i < 16; i++) centered[i] = z[i] - FP32_MU[i];
    tile_dense(centered, FP32_P, NULL, y, 16, 16, false);
    const float e = sum_log1p_sq(y, 16, inv);
    tile_dense(z, FP32_W1, FP32_B1, h1, 16, 16, true);
    tile_dense(h1, FP32_W2, FP32_B2, h2, 8, 16, true);
    tile_dense(h2, FP32_W3, FP32_B3, h3, 16, 8, true);
    tile_dense(h3, FP32_W4, FP32_B4, pred, 16, 16, false);
    for (int i = 0; i < 16; i++) pred[i] = z[i] - pred[i];
    const float r = sum_log1p_sq(pred, 16, inv);
    return 0.5f * (e - FP32_ME) / FP32_SE
         + 0.5f * (r - FP32_MR) / FP32_SR;
}

#ifdef EWIDS_REFERENCE_KERNELS
_Static_assert((-1 >> 1) == -1, "Q20->Q9 rounding requires arithmetic right shift");

static inline int32_t round_nearest_even_s32(float x) {
#if defined(__XTENSA__) && defined(__XTENSA_HARD_FLOAT__)
    int32_t r;
    __asm__ ("round.s %0, %1, 0" : "=r" (r) : "f" (x));
    return r;
#else
    return (int32_t)rintf(x);
#endif
}

static inline int16_t clamp_s16_s32(int32_t v) {
    if (v > 32767) return 32767;
    if (v < -32767) return -32767;
    return (int16_t)v;
}

static inline int16_t clamp_s16_s64(int64_t v) {
    if (v > 32767LL) return 32767;
    if (v < -32767LL) return -32767;
    return (int16_t)v;
}

static inline int8_t clamp_s8_s32(int32_t v) {
    if (v > 127) return 127;
    if (v < -127) return -127;
    return (int8_t)v;
}

float ewids_infer_fp32(const float z[EWIDS_DIM]) {
    float zc[EWIDS_DIM];
    for (int i = 0; i < EWIDS_DIM; ++i) {
        zc[i] = z[i] - EWIDS_MU_Z[i];
    }

    const float inv_nu = 1.0f / EWIDS_NU_F;
    float yw[EWIDS_DIM];
    for (int j = 0; j < EWIDS_DIM; ++j) {
        const float* prow = &EWIDS_P_FP32[j * EWIDS_DIM];
        float acc = 0.0f;
        for (int k = 0; k < EWIDS_DIM; ++k) acc += prow[k] * zc[k];
        yw[j] = acc;
    }
    float e_score = sum_log1p_sq(yw, EWIDS_DIM, inv_nu);

    float h1[EWIDS_D_H1];
    for (int j = 0; j < EWIDS_D_H1; ++j) {
        const float* wrow = &EWIDS_W1_FP32[j * EWIDS_DIM];
        float s = EWIDS_B1_FP32[j];
        for (int k = 0; k < EWIDS_DIM; ++k) s += wrow[k] * z[k];
        h1[j] = (s > 0.0f) ? s : 0.0f;
    }

    float h2[EWIDS_D_BN];
    for (int j = 0; j < EWIDS_D_BN; ++j) {
        const float* wrow = &EWIDS_W2_FP32[j * EWIDS_D_H1];
        float s = EWIDS_B2_FP32[j];
        for (int k = 0; k < EWIDS_D_H1; ++k) s += wrow[k] * h1[k];
        h2[j] = (s > 0.0f) ? s : 0.0f;
    }

    float h3[EWIDS_D_H1];
    for (int j = 0; j < EWIDS_D_H1; ++j) {
        const float* wrow = &EWIDS_W3_FP32[j * EWIDS_D_BN];
        float s = EWIDS_B3_FP32[j];
        for (int k = 0; k < EWIDS_D_BN; ++k) s += wrow[k] * h2[k];
        h3[j] = (s > 0.0f) ? s : 0.0f;
    }

    float diff[EWIDS_DIM];
    for (int j = 0; j < EWIDS_DIM; ++j) {
        const float* wrow = &EWIDS_W4_FP32[j * EWIDS_D_H1];
        float zhat = EWIDS_B4_FP32[j];
        for (int k = 0; k < EWIDS_D_H1; ++k) zhat += wrow[k] * h3[k];
        diff[j] = z[j] - zhat;
    }
    float r_score = sum_log1p_sq(diff, EWIDS_DIM, inv_nu);

    return 0.5f * (e_score - EWIDS_ME_F) / EWIDS_SE_F
         + 0.5f * (r_score - EWIDS_MR_F) / EWIDS_SR_F;
}

static EWIDS_HOT_FN float ewids_infer_s16_impl(const float z[EWIDS_DIM], int use_simd) {
    int16_t z_q9[EWIDS_DIM]   __attribute__((aligned(16)));
    int16_t zc_q9[EWIDS_DIM]  __attribute__((aligned(16)));
    int16_t h1_q9[EWIDS_D_H1] __attribute__((aligned(16)));
    int16_t h2_q9[EWIDS_D_BN] __attribute__((aligned(16)));
    int16_t h3_q9[EWIDS_D_H1] __attribute__((aligned(16)));
    int64_t row_acc[16];

    for (int i = 0; i < EWIDS_DIM; ++i) {
        z_q9[i]  = clamp_s16_s32(round_nearest_even_s32(z[i] * 512.0f));
        zc_q9[i] = clamp_s16_s32(round_nearest_even_s32((z[i] - EWIDS_MU_Z[i]) * 512.0f));
    }

    const float inv_q20 = 1.0f / (512.0f * 2048.0f);
    const float inv_nu  = 1.0f / EWIDS_NU_F;
    float branch_buf[EWIDS_DIM] = {0};

    ewids_matvec_s16_w16(zc_q9, EWIDS_P_S16, EWIDS_DIM, row_acc, use_simd);
    for (int j = 0; j < EWIDS_DIM; ++j) {
        branch_buf[j] = (float)row_acc[j] * inv_q20;
    }
    float e_score = sum_log1p_sq(branch_buf, EWIDS_DIM, inv_nu);

    ewids_matvec_s16_w16(z_q9, EWIDS_W1_S16, EWIDS_D_H1, row_acc, use_simd);
    for (int j = 0; j < EWIDS_D_H1; ++j) {
        int64_t out_q9 = (row_acc[j] + (int64_t)EWIDS_B1_Q20[j] + 1024LL) >> 11;
        h1_q9[j] = (out_q9 > 0) ? clamp_s16_s64(out_q9) : 0;
    }

    ewids_matvec_s16_w16(h1_q9, EWIDS_W2_S16, EWIDS_D_BN, row_acc, use_simd);
    for (int j = 0; j < EWIDS_D_BN; ++j) {
        int64_t out_q9 = (row_acc[j] + (int64_t)EWIDS_B2_Q20[j] + 1024LL) >> 11;
        h2_q9[j] = (out_q9 > 0) ? clamp_s16_s64(out_q9) : 0;
    }

    ewids_matvec_s16_w8(h2_q9, EWIDS_W3_S16, EWIDS_D_H1, row_acc, use_simd);
    for (int j = 0; j < EWIDS_D_H1; ++j) {
        int64_t out_q9 = (row_acc[j] + (int64_t)EWIDS_B3_Q20[j] + 1024LL) >> 11;
        h3_q9[j] = (out_q9 > 0) ? clamp_s16_s64(out_q9) : 0;
    }

    const float inv_q9 = 1.0f / 512.0f;
    ewids_matvec_s16_w16(h3_q9, EWIDS_W4_S16, EWIDS_DIM, row_acc, use_simd);
    for (int j = 0; j < EWIDS_DIM; ++j) {
        int16_t zhat_q9 = clamp_s16_s64((row_acc[j] + (int64_t)EWIDS_B4_Q20[j] + 1024LL) >> 11);
        branch_buf[j] = (float)((int32_t)z_q9[j] - (int32_t)zhat_q9) * inv_q9;
    }
    float r_score = sum_log1p_sq(branch_buf, EWIDS_DIM, inv_nu);

    return 0.5f * (e_score - EWIDS_ME_F) / EWIDS_SE_F
         + 0.5f * (r_score - EWIDS_MR_F) / EWIDS_SR_F;
}

float ewids_infer_s16_scalar(const float z[EWIDS_DIM])   { return ewids_infer_s16_impl(z, 0); }
EWIDS_HOT_FN float ewids_infer_s16_pie_simd(const float z[EWIDS_DIM]) { return ewids_infer_s16_impl(z, 1); }

static float ewids_infer_s8_impl(const float z[EWIDS_DIM], int use_simd) {
    int8_t  z_q[16]    __attribute__((aligned(16)));
    int8_t  zc_q[16]   __attribute__((aligned(16)));
    int8_t  h1_q[16]   __attribute__((aligned(16)));
    int8_t  h2_pad[16] __attribute__((aligned(16))) = {0};
    int8_t  h3_q[16]   __attribute__((aligned(16)));
    int32_t row_acc[16];

    const float in_sc  = 4.0f;
    const float inv_nu = 1.0f / EWIDS_NU_F;
    for (int i = 0; i < EWIDS_DIM; ++i) {
        z_q[i]  = clamp_s8_s32(round_nearest_even_s32(z[i] * in_sc));
        zc_q[i] = clamp_s8_s32(round_nearest_even_s32((z[i] - EWIDS_MU_Z[i]) * in_sc));
    }

    const float inv_p = 1.0f / (in_sc * EWIDS_P_S8_SCALE_F);
    float branch_buf[EWIDS_DIM] = {0};
    ewids_matvec_s8_w16(zc_q, EWIDS_P_S8, EWIDS_DIM, row_acc, use_simd);
    for (int j = 0; j < EWIDS_DIM; ++j) {
        branch_buf[j] = (float)row_acc[j] * inv_p;
    }
    float e_score = sum_log1p_sq(branch_buf, EWIDS_DIM, inv_nu);

    const float inv_w1 = 1.0f / (in_sc * EWIDS_W1_S8_SCALE_F);
    ewids_matvec_s8_w16(z_q, EWIDS_W1_S8, EWIDS_D_H1, row_acc, use_simd);
    for (int j = 0; j < EWIDS_D_H1; ++j) {
        float v = (float)row_acc[j] * inv_w1 + EWIDS_B1_FP32[j];
        h1_q[j] = (v > 0.0f) ? clamp_s8_s32(round_nearest_even_s32(v * 8.0f)) : 0;
    }

    const float inv_w2 = 1.0f / (8.0f * EWIDS_W2_S8_SCALE_F);
    ewids_matvec_s8_w16(h1_q, EWIDS_W2_S8, EWIDS_D_BN, row_acc, use_simd);
    for (int j = 0; j < EWIDS_D_BN; ++j) {
        float v = (float)row_acc[j] * inv_w2 + EWIDS_B2_FP32[j];
        h2_pad[j] = (v > 0.0f) ? clamp_s8_s32(round_nearest_even_s32(v * 8.0f)) : 0;
    }

    const float inv_w3 = 1.0f / (8.0f * EWIDS_W3_S8_SCALE_F);
    ewids_matvec_s8_w16(h2_pad, EWIDS_W3_S8_PAD16, EWIDS_D_H1, row_acc, use_simd);
    for (int j = 0; j < EWIDS_D_H1; ++j) {
        float v = (float)row_acc[j] * inv_w3 + EWIDS_B3_FP32[j];
        h3_q[j] = (v > 0.0f) ? clamp_s8_s32(round_nearest_even_s32(v * 8.0f)) : 0;
    }

    const float inv_w4 = 1.0f / (8.0f * EWIDS_W4_S8_SCALE_F);
    const float inv_in = 1.0f / in_sc;
    ewids_matvec_s8_w16(h3_q, EWIDS_W4_S8, EWIDS_DIM, row_acc, use_simd);
    for (int j = 0; j < EWIDS_DIM; ++j) {
        float zhat = (float)row_acc[j] * inv_w4 + EWIDS_B4_FP32[j];
        branch_buf[j] = ((float)z_q[j] * inv_in) - zhat;
    }
    float r_score = sum_log1p_sq(branch_buf, EWIDS_DIM, inv_nu);

    return 0.5f * (e_score - EWIDS_ME_F) / EWIDS_SE_F
         + 0.5f * (r_score - EWIDS_MR_F) / EWIDS_SR_F;
}

float ewids_infer_s8_scalar(const float z[EWIDS_DIM])   { return ewids_infer_s8_impl(z, 0); }
float ewids_infer_s8_pie_simd(const float z[EWIDS_DIM]) { return ewids_infer_s8_impl(z, 1); }

#endif

void ewids_eval_feature_vector(
    const float x_raw[EWIDS_DIM],
    float* prev_raw_score,
    bool* has_prev_score,
    uint32_t win_index,
    bool benchmark_all_backends,
    ewids_window_result_t* out_res
) {
    if (!x_raw || !out_res) return;
    memset(out_res, 0, sizeof(*out_res));
    out_res->win_index = win_index;

    float z[EWIDS_DIM] __attribute__((aligned(16)));
    uint32_t c_dsp0 = read_cycles();
    ewids_scale_raw16(x_raw, FP32_MED, FP32_SCALE, z);
    out_res->cycles_dsp = read_cycles() - c_dsp0;

    (void)benchmark_all_backends;
    uint32_t c0 = read_cycles();
    out_res->raw_score = ewids_score_fp32(z);
    out_res->cycles_fp32 = read_cycles() - c0;
    out_res->score_fp32 = out_res->raw_score;
    if (prev_raw_score && has_prev_score) {
        out_res->smooth_score = ewids_causal_spike_step(out_res->raw_score, prev_raw_score, has_prev_score);
    } else {
        out_res->smooth_score = out_res->raw_score;
    }

    const float thr        = FP32_TAU;
    out_res->is_suspicious = (out_res->raw_score >= 0.70f * thr);
    out_res->is_alert      = (out_res->smooth_score >= thr);

    if (!out_res->is_alert) {
        out_res->attack_name = out_res->is_suspicious ? "SUSPICIOUS" : "SAFE";
    } else {
        out_res->attack_name = classify_telemetry_tag(x_raw);
    }
}

void ewids_eval_replay_cal_step(
    ewids_dsp_ctx_t* cal_ctx,
    const float x_raw[EWIDS_DIM],
    uint32_t win_index,
    ewids_window_result_t* out_res
) {
    if (!cal_ctx || !x_raw || !out_res) return;
    memset(out_res, 0, sizeof(*out_res));
    out_res->win_index = win_index;

    for (int i = 0; i < EWIDS_DIM; ++i) {
        cal_ctx->x16_raw[i] = isfinite(x_raw[i]) ? x_raw[i] : 0.0f;
    }

    bool risk_clean = true;
    if (cal_ctx->backup_valid) {
        ewids_scale_raw16(cal_ctx->x16_raw, cal_ctx->feat_med, cal_ctx->feat_scale, cal_ctx->z16_norm);
        uint32_t start = read_cycles();
        risk_clean = ewids_score_fp32(cal_ctx->z16_norm) <= FP32_GATE;
        out_res->cycles_risk_gate = read_cycles() - start;
    }
    bool window_is_clean = (cal_ctx->x16_raw[EWIDS_FEAT_DEAUTH_DISAS_RATE] <= 0.0f) &&
                           (cal_ctx->x16_raw[EWIDS_FEAT_IE_RSN_MISMATCH] < 1.0f) &&
                           (cal_ctx->x16_raw[EWIDS_FEAT_EAPOL_HANDSHAKE_ASYM] < 3.0f) &&
                           risk_clean;
    uint32_t unclean_flags = 0U;
    if (cal_ctx->x16_raw[EWIDS_FEAT_DEAUTH_DISAS_RATE] > 0.0f)      unclean_flags |= EWIDS_UNCLEAN_DEAUTH_DISAS;
    if (cal_ctx->x16_raw[EWIDS_FEAT_IE_RSN_MISMATCH] >= 1.0f)       unclean_flags |= EWIDS_UNCLEAN_RSN_MISMATCH;
    if (cal_ctx->x16_raw[EWIDS_FEAT_EAPOL_HANDSHAKE_ASYM] >= 3.0f)  unclean_flags |= EWIDS_UNCLEAN_EAPOL_ASYM;
    if (!risk_clean)                                                unclean_flags |= EWIDS_UNCLEAN_RISK_GATE;
    out_res->unclean_flags = unclean_flags;

    if (cal_ctx->cal_state == EWIDS_CAL_RUNNING) {
        if (window_is_clean) {
            cal_ctx->cal_clean_wins++;
            for (int k = 0; k < EWIDS_DIM; ++k) {
                cal_ctx->cal_sum_xl[k] += sym_log1p_f32(cal_ctx->x16_raw[k]);
            }
            if (cal_ctx->cal_clean_wins >= cal_ctx->cal_target_wins) {
                for (int k = 0; k < EWIDS_DIM; ++k) {
                    if (EWIDS_IS_AMBIENT[k]) {
                        float mean_xl = cal_ctx->cal_sum_xl[k] / (float)cal_ctx->cal_clean_wins;
                        cal_ctx->feat_med[k] = mean_xl - FP32_MU[k] * cal_ctx->feat_scale[k];
                    } else {
                        cal_ctx->feat_med[k] = FP32_MED[k];
                    }
                }
                cal_ctx->cal_state      = EWIDS_CAL_LOCKED_CLEAN;
                cal_ctx->calibrated     = true;
                cal_ctx->has_prev_score = false;
            }
        } else {
            cal_ctx->cal_contaminated_wins++;
            uint32_t max_contam = (cal_ctx->cal_target_wins / 10U >= 3U) ? (cal_ctx->cal_target_wins / 10U) : 3U;
            if (cal_ctx->cal_contaminated_wins >= max_contam) {
                cal_ctx->cal_state  = EWIDS_CAL_REJECTED_CONTAMINATED;
                cal_ctx->calibrated = true;
                if (cal_ctx->backup_valid) {
                    memcpy(cal_ctx->feat_med,   cal_ctx->backup_feat_med,   sizeof(cal_ctx->feat_med));
                    memcpy(cal_ctx->feat_scale, cal_ctx->backup_feat_scale, sizeof(cal_ctx->feat_scale));
                } else {
                    memcpy(cal_ctx->feat_med,   FP32_MED,   sizeof(cal_ctx->feat_med));
                    memcpy(cal_ctx->feat_scale, FP32_SCALE, sizeof(cal_ctx->feat_scale));
                }
            }
        }
    }

    ewids_scale_raw16(cal_ctx->x16_raw, cal_ctx->feat_med, cal_ctx->feat_scale, cal_ctx->z16_norm);

    uint32_t c0 = read_cycles();
    out_res->raw_score = ewids_score_fp32(cal_ctx->z16_norm);
    out_res->cycles_fp32 = read_cycles() - c0;
    out_res->score_fp32 = out_res->raw_score;
    out_res->smooth_score = ewids_causal_spike_step(
        out_res->raw_score, &cal_ctx->prev_raw_score, &cal_ctx->has_prev_score
    );
    out_res->is_suspicious = (out_res->raw_score >= 0.70f * FP32_TAU);
    out_res->is_alert      = cal_ctx->calibrated && (out_res->smooth_score >= FP32_TAU);
    cal_ctx->alarm_active  = out_res->is_alert;

    if (!out_res->is_alert) {
        if (cal_ctx->cal_state == EWIDS_CAL_RUNNING) {
            out_res->attack_name = "CALIBRATING";
        } else if (cal_ctx->cal_state == EWIDS_CAL_REJECTED_CONTAMINATED) {
            out_res->attack_name = "CAL_REJECTED";
        } else {
            out_res->attack_name = out_res->is_suspicious ? "SUSPICIOUS" : "SAFE";
        }
    } else {
        out_res->attack_name = classify_telemetry_tag(cal_ctx->x16_raw);
    }
}

static ewids_bssid_entry_t* find_bssid_entry(ewids_dsp_ctx_t* ctx, const uint8_t bssid[6]) {
    if (mac_is_zero_or_bcast(bssid)) return NULL;
    for (uint32_t i = 0; i < EWIDS_BSSID_MAX; ++i) {
        if (ctx->bssid_table[i].active && memcmp(ctx->bssid_table[i].bssid, bssid, 6U) == 0) {
            return &ctx->bssid_table[i];
        }
    }
    return NULL;
}

static bool has_visible_ssid(const ewids_pkt_event_t* pkt) {
    if (pkt->ssid_len > EWIDS_SSID_MAX_LEN) return false;
    for (unsigned i = 0; i < pkt->ssid_len; ++i) {
        if (pkt->ssid[i] != 0U) return true;
    }
    return false;
}

static void remember_ssid_fingerprint(ewids_bssid_entry_t* ap, const ewids_pkt_event_t* pkt) {
    if (ap->ssid_length || !has_visible_ssid(pkt)) return;
    ap->ssid_length = pkt->ssid_len;
    ap->ssid_fingerprint = hash_bytes(pkt->ssid, pkt->ssid_len);
}

static const ewids_bssid_entry_t* find_trusted_ssid_peer(
    const ewids_dsp_ctx_t* ctx, const ewids_pkt_event_t* pkt
) {
    if (!has_visible_ssid(pkt)) return NULL;
    const uint32_t fingerprint = hash_bytes(pkt->ssid, pkt->ssid_len);
    for (uint32_t i = 0; i < EWIDS_BSSID_MAX; ++i) {
        const ewids_bssid_entry_t* ap = &ctx->bssid_table[i];
        if (!ap->active || !ap->trusted || !memcmp(ap->bssid, pkt->bssid_mac, 6U)) continue;
        /* A bitmap slot is only for feature counts. A legacy profile must
         * observe its own AP again before claiming a matching network. */
        if (ap->ssid_length == pkt->ssid_len && ap->ssid_fingerprint == fingerprint) return ap;
    }
    return NULL;
}

static ewids_bssid_entry_t* alloc_bssid_entry(
    ewids_dsp_ctx_t* ctx,
    const uint8_t bssid[6],
    uint64_t now_us
) {
    if (mac_is_zero_or_bcast(bssid)) return NULL;
    int free_idx = -1;
    int lru_idx  = -1;
    uint64_t oldest_us = UINT64_MAX;

    for (int i = 0; i < (int)EWIDS_BSSID_MAX; ++i) {
        if (!ctx->bssid_table[i].active) {
            free_idx = i;
            break;
        }
        if (!ctx->bssid_table[i].trusted && ctx->bssid_table[i].last_rx_us < oldest_us) {
            oldest_us = ctx->bssid_table[i].last_rx_us;
            lru_idx   = i;
        }
    }
    int slot = (free_idx >= 0) ? free_idx : lru_idx;
    if (slot < 0) return NULL;

    ewids_bssid_entry_t* ap = &ctx->bssid_table[slot];
    if (!ap->active && ctx->bssid_count < EWIDS_BSSID_MAX) {
        ctx->bssid_count++;
    }
    memset(ap, 0, sizeof(*ap));
    memcpy(ap->bssid, bssid, 6U);
    ap->active     = 1U;
    ap->last_rx_us = now_us;
    return ap;
}

static void reset_rf_reference(ewids_dsp_ctx_t* ctx) {
    memset(ctx->bssid_table, 0, sizeof(ctx->bssid_table));
    ctx->bssid_count = 0U;
    for (uint32_t i = 0; i < EWIDS_SUBTYPE_BINS; ++i) {
        ctx->calib_subtype_hist[i] = 0.1f;
    }
    ctx->base_ie_len = 95.0f;
    ctx->base_pmf_enabled = 1.0f;
}

static void restore_rf_reference(ewids_dsp_ctx_t* ctx) {
    if (!ctx->backup_valid) {
        reset_rf_reference(ctx);
        return;
    }
    memcpy(ctx->calib_subtype_hist, ctx->backup_subtype_hist, sizeof(ctx->calib_subtype_hist));
    memcpy(ctx->bssid_table, ctx->backup_bssid_table, sizeof(ctx->bssid_table));
    ctx->bssid_count = ctx->backup_bssid_count;
    ctx->base_ie_len = ctx->backup_base_ie_len;
    ctx->base_pmf_enabled = ctx->backup_base_pmf_enabled;
}

void ewids_dsp_init(ewids_dsp_ctx_t* ctx) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    for (int i = 0; i < EWIDS_FFT_N; ++i) {
        ctx->hann64[i] = 0.5f * (1.0f - cosf(6.28318530718f * (float)i / 63.0f));
    }
    for (uint32_t i = 0; i < EWIDS_MAC_TABLE_SLOTS; ++i) {
        ctx->last_seq_by_ta[i] = -1;
    }
    reset_rf_reference(ctx);
    memcpy(ctx->feat_med,   FP32_MED,   sizeof(ctx->feat_med));
    memcpy(ctx->feat_scale, FP32_SCALE, sizeof(ctx->feat_scale));

    ctx->current_channel        = 1U;
    ctx->post_hop_warmup        = 0U;
    ctx->cal_state              = EWIDS_CAL_RUNNING;
    ctx->cal_target_wins        = 24U;
    ctx->alert_threshold        = FP32_TAU;
    ctx->benchmark_all_backends = false;
}

void ewids_request_calibration(ewids_dsp_ctx_t* ctx, uint32_t target_windows) {
    if (!ctx) return;
    if (ctx->cal_state == EWIDS_CAL_RUNNING) {
        restore_rf_reference(ctx);
    } else if (ctx->calibrated) {
        memcpy(ctx->backup_feat_med,   ctx->feat_med,   sizeof(ctx->feat_med));
        memcpy(ctx->backup_feat_scale, ctx->feat_scale, sizeof(ctx->feat_scale));
        memcpy(ctx->backup_subtype_hist, ctx->calib_subtype_hist, sizeof(ctx->calib_subtype_hist));
        memcpy(ctx->backup_bssid_table, ctx->bssid_table, sizeof(ctx->bssid_table));
        ctx->backup_bssid_count = ctx->bssid_count;
        ctx->backup_base_ie_len = ctx->base_ie_len;
        ctx->backup_base_pmf_enabled = ctx->base_pmf_enabled;
        ctx->backup_valid = true;
    }
    memset(ctx->cal_sum_xl, 0, sizeof(ctx->cal_sum_xl));
    ctx->cal_state             = EWIDS_CAL_RUNNING;
    ctx->cal_target_wins       = (target_windows >= 8U) ? target_windows : 24U;
    ctx->cal_clean_wins        = 0U;
    ctx->cal_contaminated_wins = 0U;
    ctx->cal_reject_flags      = 0U;
    ctx->cal_settle_wins       = 0U;
    ctx->cal_shared_wins       = 0U;
    ctx->calibrated            = false;
    ctx->alarm_active          = false;
    ctx->has_prev_score        = false;
}

void ewids_reset_rx_history(ewids_dsp_ctx_t* ctx) {
    ctx->post_hop_warmup = 1U;
    memset(ctx->bcn_ring64,     0, sizeof(ctx->bcn_ring64));
    memset(ctx->pkt_ring64,     0, sizeof(ctx->pkt_ring64));
    memset(ctx->last_pwr_by_ta, 0, sizeof(ctx->last_pwr_by_ta));
    for (uint32_t i = 0; i < EWIDS_MAC_TABLE_SLOTS; ++i) {
        ctx->last_seq_by_ta[i] = -1;
        ctx->last_tag_by_ta[i] = 0U;
    }
    for (uint32_t i = 0; i < EWIDS_BSSID_MAX; ++i) {
        ctx->bssid_table[i].last_tsf = 0ULL;
    }
    ctx->has_prev_score = false;
}

void ewids_on_channel_hop(ewids_dsp_ctx_t* ctx, uint8_t new_channel) {
    if (!ctx || ctx->current_channel == new_channel) return;
    ctx->current_channel = new_channel;
    ewids_reset_rx_history(ctx);
}

void ewids_export_nvs_blob(const ewids_dsp_ctx_t* ctx, ewids_nvs_cal_blob_t* out_blob) {
    if (!ctx || !out_blob) return;
    memset(out_blob, 0, sizeof(*out_blob));
    out_blob->magic    = EWIDS_NVS_MAGIC;
    out_blob->version  = EWIDS_NVS_VERSION;
    memcpy(out_blob->feat_med,   ctx->feat_med,   sizeof(ctx->feat_med));
    memcpy(out_blob->feat_scale, ctx->feat_scale, sizeof(ctx->feat_scale));
    out_blob->ap_count = ctx->bssid_count;
    memcpy(out_blob->aps, ctx->bssid_table, sizeof(ctx->bssid_table));
    memcpy(out_blob->subtype_hist, ctx->calib_subtype_hist, sizeof(ctx->calib_subtype_hist));
    out_blob->base_ie_len = ctx->base_ie_len;
    out_blob->base_pmf_enabled = ctx->base_pmf_enabled;
    out_blob->crc32 = crc32_compute(out_blob, offsetof(ewids_nvs_cal_blob_t, crc32));
}

bool ewids_import_nvs_blob(ewids_dsp_ctx_t* ctx, const ewids_nvs_cal_blob_t* in_blob) {
    if (!ctx || !in_blob || in_blob->magic != EWIDS_NVS_MAGIC || in_blob->version != EWIDS_NVS_VERSION) {
        return false;
    }
    uint32_t expected_crc = crc32_compute(in_blob, offsetof(ewids_nvs_cal_blob_t, crc32));
    if (expected_crc != in_blob->crc32) {
        return false;
    }
    for (int k = 0; k < EWIDS_DIM; ++k) {
        if (!isfinite(in_blob->feat_med[k]) || !isfinite(in_blob->feat_scale[k]) ||
            in_blob->feat_scale[k] <= 1e-6f) {
            return false;
        }
    }
    double hist_total = 0.0;
    for (uint32_t k = 0; k < EWIDS_SUBTYPE_BINS; ++k) {
        if (!isfinite(in_blob->subtype_hist[k]) || in_blob->subtype_hist[k] < 0.0f) return false;
        hist_total += in_blob->subtype_hist[k];
    }
    if (hist_total <= 0.0 || hist_total > UINT32_MAX ||
        !isfinite(in_blob->base_ie_len) || in_blob->base_ie_len <= 0.0f ||
        !isfinite(in_blob->base_pmf_enabled) || in_blob->base_pmf_enabled < 0.0f ||
        in_blob->base_pmf_enabled > 1.0f || in_blob->ap_count > EWIDS_BSSID_MAX) {
        return false;
    }
    for (unsigned i = 0; i < EWIDS_BSSID_MAX; ++i) {
        if (in_blob->aps[i].ssid_length > EWIDS_SSID_MAX_LEN) return false;
    }
    memcpy(ctx->feat_med,    in_blob->feat_med,   sizeof(ctx->feat_med));
    memcpy(ctx->feat_scale,  in_blob->feat_scale, sizeof(ctx->feat_scale));
    memcpy(ctx->bssid_table, in_blob->aps,        sizeof(ctx->bssid_table));
    memcpy(ctx->calib_subtype_hist, in_blob->subtype_hist, sizeof(ctx->calib_subtype_hist));
    ctx->base_ie_len = in_blob->base_ie_len;
    ctx->base_pmf_enabled = in_blob->base_pmf_enabled;
    ctx->bssid_count = in_blob->ap_count;
    for (uint32_t i = 0; i < EWIDS_BSSID_MAX; ++i) {
        ctx->bssid_table[i].win_bcn_cnt       = 0U;
        ctx->bssid_table[i].last_rx_us        = 0ULL;
        ctx->bssid_table[i].last_tsf          = 0ULL;
        ctx->bssid_table[i].rssi_drift_streak = 0U;
        if (ctx->bssid_table[i].rssi_init &&
            (!isfinite(ctx->bssid_table[i].iir_fast) || !isfinite(ctx->bssid_table[i].iir_slow) ||
             !isfinite(ctx->bssid_table[i].rssi_hist3[0]) ||
             !isfinite(ctx->bssid_table[i].rssi_hist3[1]) ||
             !isfinite(ctx->bssid_table[i].rssi_hist3[2]))) {
            ctx->bssid_table[i].rssi_init = 0U;
        }
    }
    ctx->cal_state     = EWIDS_CAL_LOCKED_CLEAN;
    ctx->calibrated    = true;
    ctx->backup_valid  = false;
    ctx->has_prev_score = false;
    memcpy(ctx->backup_feat_med,   ctx->feat_med,   sizeof(ctx->feat_med));
    memcpy(ctx->backup_feat_scale, ctx->feat_scale, sizeof(ctx->feat_scale));
    return true;
}

void ewids_core1_process_window(
    ewids_dsp_ctx_t* ctx,
    const ewids_pkt_event_t* pkts,
    uint32_t n_pkts,
    uint64_t win_start_us,
    uint32_t win_index,
    ewids_window_result_t* out_res
) {
    if (!ctx || !out_res) return;
    if (n_pkts > 0U && !pkts) n_pkts = 0U;
    memset(out_res, 0, sizeof(*out_res));
    out_res->win_index     = win_index;
    out_res->pkt_count     = n_pkts;
    out_res->in_hop_warmup = (ctx->post_hop_warmup != 0U);
    memset(ctx->last_target_mac, 0, sizeof(ctx->last_target_mac));
    memset(ctx->last_victim_bssid, 0, sizeof(ctx->last_victim_bssid));
    uint32_t c_dsp0        = read_cycles();

    /* RF reference updates from a contaminated calibration window are provisional. */
    const bool calibrating = ctx->cal_state == EWIDS_CAL_RUNNING;
    ewids_bssid_entry_t window_bssids[EWIDS_BSSID_MAX];
    const uint8_t window_bssid_count = ctx->bssid_count;
    const float window_base_ie_len = ctx->base_ie_len;
    const float window_base_pmf_enabled = ctx->base_pmf_enabled;
    if (calibrating) memcpy(window_bssids, ctx->bssid_table, sizeof(window_bssids));

    uint32_t known_aps_before_win = 0U;
    for (uint32_t i = 0; i < EWIDS_BSSID_MAX; ++i) {
        ctx->bssid_table[i].win_bcn_cnt = 0U;
        if (ctx->bssid_table[i].active &&
            (ctx->bssid_table[i].ds_channel == 0U || ctx->bssid_table[i].ds_channel == ctx->current_channel)) {
            known_aps_before_win++;
        }
    }
    uint32_t alloc_spawn_cap = (known_aps_before_win == 0U) ? 20U : 6U;

    memmove(&ctx->bcn_ring64[0], &ctx->bcn_ring64[25], 39U * sizeof(float));
    memset(&ctx->bcn_ring64[39], 0, 25U * sizeof(float));
    memmove(&ctx->pkt_ring64[0], &ctx->pkt_ring64[25], 39U * sizeof(float));
    memset(&ctx->pkt_ring64[39], 0, 25U * sizeof(float));

    uint32_t valid_pkts = 0U;
    uint32_t n_mgmt = 0U, n_deauth = 0U, n_disas = 0U, n_bcast_dd = 0U;
    uint32_t n_eap = 0U, n_m1 = 0U, n_m2 = 0U, n_assoc_req = 0U;
    uint32_t n_ned = 0U, n_unprot_ned = 0U;
    uint32_t n_bad_fcs = 0U, n_retry = 0U, n_pwr_flips = 0U;
    uint32_t seq_jumps = 0U, seq_checked = 0U, new_bssid_spawns = 0U;
    bool     spoofed_trusted_ap = false;
    uint32_t unclean_flags      = 0U;

    float    tot_air_us = 0.0f, tot_nav_us = 0.0f;
    float    max_rssi_res = 0.0f;
    float    tsf_clock_skew = 0.0f;
    float    ie_rsn_mismatch = 0.0f;

    uint32_t mgmt_hist[16] = {0};
    float    cur_hist48[48] = {0};
    uint64_t ta_bitmap = 0ULL, bssid_bitmap = 0ULL, ssid_bitmap = 0ULL;

    for (uint32_t i = 0; i < n_pkts; ++i) {
        const ewids_pkt_event_t* p = &pkts[i];

        float rate_mbps = (float)p->rate_half_mbps * 0.5f;
        if (rate_mbps < 1.0f) rate_mbps = 1.0f;
        tot_air_us += 20.0f + (8.0f * (float)p->sig_len) / rate_mbps;

        /* CRC/PHY-corrupted frames (collisions, other 2.4 GHz sources) are not parsed:
         * they only update fcs_fail_pct and RF airtime. */
        if (p->rx_state != 0U) {
            n_bad_fcs++;
            continue;
        }
        if (p->fc_type > 2U) {
            continue;
        }

        valid_pkts++;
        tot_nav_us += (float)p->nav_duration_us;

        int32_t sb = (int32_t)((p->timestamp_us > win_start_us)
                                   ? ((p->timestamp_us - win_start_us) / 10000ULL)
                                   : 0ULL);
        if (sb < 0)  sb = 0;
        if (sb > 24) sb = 24;
        ctx->pkt_ring64[39 + sb] += 1.0f;

        if (p->fc_flags & 0x08U) n_retry++;
        uint8_t pwr = (p->fc_flags & 0x10U) ? 1U : 0U;
        if (ctx->last_pwr_by_ta[p->ta_hash] != pwr) {
            n_pwr_flips++;
            ctx->last_pwr_by_ta[p->ta_hash] = pwr;
        }

        ta_bitmap    |= (1ULL << (p->ta_hash & 63U));
        bssid_bitmap |= (1ULL << (p->bssid_hash & 63U));
        cur_hist48[(p->fc_type & 3U) * 16U + (p->fc_subtype & 15U)] += 1.0f;

        if (p->fc_type == 0U) {
            n_mgmt++;
            mgmt_hist[p->fc_subtype & 15U]++;
            if (p->fc_subtype == 8U || p->fc_subtype == 5U) {
                ctx->bcn_ring64[39 + sb] += 1.0f;
            }

            if (p->fc_subtype == 12U || p->fc_subtype == 10U) {
                if (p->fc_subtype == 12U) n_deauth++;
                else                      n_disas++;
                if (p->is_broadcast_ra) n_bcast_dd++;
                memcpy(ctx->last_victim_bssid, p->bssid_mac, 6U);
                if (!p->is_broadcast_ra) memcpy(ctx->last_target_mac, p->ra_mac, 6U);
            }

            if (p->fc_subtype == 0U || p->fc_subtype == 2U) {
                n_assoc_req++;
                memcpy(ctx->last_victim_bssid, p->bssid_mac, 6U);
                memcpy(ctx->last_target_mac, p->ta_mac, 6U);
            }

            /* IEEE 802.11 §10.3.2.14: per-TA sequence continuity excluding mobile Probe Requests (sub=4),
             * because passing phones scanning channels 1..13 naturally advance SN across channels. */
            if (p->fc_subtype != 4U) {
                uint8_t th      = p->ta_hash;
                uint16_t ta_tag = ((uint16_t)p->ta_mac[4] << 8) | (uint16_t)p->ta_mac[5];
                bool same_ta    = (ctx->last_tag_by_ta[th] == ta_tag);
                int16_t prev_sn = ctx->last_seq_by_ta[th];
                if (prev_sn >= 0 && same_ta) {
                    uint16_t dsn = (p->seq_num - (uint16_t)prev_sn) & 0x0FFFU;
                    seq_checked++;
                    if (((dsn == 0U) && ((p->fc_flags & 0x08U) == 0U)) || (dsn > 8U && dsn < 4090U)) {
                        seq_jumps++;
                    }
                }
                ctx->last_seq_by_ta[th] = (int16_t)p->seq_num;
                ctx->last_tag_by_ta[th] = ta_tag;
            }

            float rv = (float)p->rssi_dbm;
            ewids_bssid_entry_t* ap = find_bssid_entry(ctx, p->bssid_mac);
            bool tx_is_ap = (memcmp(p->ta_mac, p->bssid_mac, 6U) == 0);
            float bssid_rssi_jump = 0.0f;
            bool  beacon_proto_anom = false;

            /* Pre-check protocol anomalies on this Beacon/ProbeResp before mobility-safe IIR update */
            if (ap && (p->fc_subtype == 8U || p->fc_subtype == 5U)) {
                if (p->fc_subtype == 8U && ap->last_rx_us > 0ULL && p->tsf_us > 0ULL && ap->last_tsf > 0ULL) {
                    int64_t dt_tsf = (int64_t)p->tsf_us - (int64_t)ap->last_tsf;
                    int64_t dt_rx  = (int64_t)p->timestamp_us - (int64_t)ap->last_rx_us;
                    if (dt_tsf < -500LL || (dt_rx > 1000LL && dt_rx <= 1500000LL && llabs(dt_tsf - dt_rx) > 50000LL)) {
                        beacon_proto_anom = true;
                    }
                }
                if (!p->ie_truncated && ap->base_mfpc == 1U && p->has_mfpc == 0U) {
                    beacon_proto_anom = true;
                }
            }

            if (ap && tx_is_ap) {
                /* Per-BSSID 3-point Median + Mobility-Safe Innovation-Gated Dual-IIR:
                 * - Rejects isolated multipath glitches via 3-pt median.
                 * - Freezes slow baseline on Evil-Twin bimodal jumps or protocol anomalies.
                 * - Gently re-locks via Huber-clamped drift after >= 12 clean unimodal beacons
                 *   so a moving person or sensor does not cause a lasting alarm. */
                if (!ap->rssi_init) {
                    ap->rssi_hist3[0]     = ap->rssi_hist3[1] = ap->rssi_hist3[2] = rv;
                    ap->iir_fast          = rv;
                    ap->iir_slow          = rv;
                    ap->rssi_init         = 1U;
                    ap->rssi_drift_streak = 0U;
                } else {
                    ap->rssi_hist3[0] = ap->rssi_hist3[1];
                    ap->rssi_hist3[1] = ap->rssi_hist3[2];
                    ap->rssi_hist3[2] = rv;
                    float h0 = ap->rssi_hist3[0], h1 = ap->rssi_hist3[1], h2 = ap->rssi_hist3[2];
                    float med_r   = ewids_median3f(h0, h1, h2);
                    float min3    = fminf(h0, fminf(h1, h2));
                    float max3    = fmaxf(h0, fmaxf(h1, h2));
                    float spread3 = max3 - min3;

                    ap->iir_fast = 0.20f * med_r + 0.80f * ap->iir_fast;
                    float diff_slow = med_r - ap->iir_slow;
                    if (fabsf(diff_slow) < 8.0f) {
                        ap->iir_slow = 0.02f * med_r + 0.98f * ap->iir_slow;
                        ap->rssi_drift_streak = 0U;
                    } else if (!beacon_proto_anom && n_deauth == 0U && n_disas == 0U &&
                               spread3 <= EWIDS_MOBILITY_SPREAD_MAX) {
                        if (ap->rssi_drift_streak < 255U) {
                            ap->rssi_drift_streak++;
                        }
                        if (ap->rssi_drift_streak >= EWIDS_MOBILITY_STREAK_MIN) {
                            float step = clamp_f32(diff_slow, -EWIDS_MOBILITY_HUBER_CLIP, EWIDS_MOBILITY_HUBER_CLIP);
                            ap->iir_slow += EWIDS_MOBILITY_HUBER_ALPHA * step;
                        }
                    } else {
                        ap->rssi_drift_streak = 0U;
                    }

                    bssid_rssi_jump = fmaxf(fabsf(med_r - ap->iir_slow), fabsf(ap->iir_fast - ap->iir_slow));
                }
                if (bssid_rssi_jump > max_rssi_res) {
                    max_rssi_res = bssid_rssi_jump;
                }
            }

            if (p->fc_subtype == 5U || p->fc_subtype == 8U) {
                if (p->fc_subtype == 8U) {
                    ssid_bitmap |= (1ULL << (p->ssid_hash & 63U));
                }

                if (!ap) {
                    new_bssid_spawns++;
                    const ewids_bssid_entry_t* peer = find_trusted_ssid_peer(ctx, p);
                    float ref_ie   = peer ? (float)peer->base_ie_len : ctx->base_ie_len;
                    float ref_mfpc = peer ? (float)peer->base_mfpc   : ctx->base_pmf_enabled;

                    /* Flag IE/RSN mismatch only when cloning a trusted SSID or when a non-truncated
                     * beacon clearly advertises an unencrypted Open AP (has_rsn == 0). */
                    if (peer || (!p->ie_truncated && p->has_rsn == 0U)) {
                        if (p->fc_subtype == 8U && !p->ie_truncated && p->ie_total_len > 0U && ref_ie > 0.0f) {
                            float ie_dev = fabsf((float)p->ie_total_len - ref_ie) / fmaxf(ref_ie, 20.0f);
                            ie_rsn_mismatch = fmaxf(ie_rsn_mismatch, ie_dev);
                        }
                        if (!p->ie_truncated && ref_mfpc > 0.5f && p->has_mfpc == 0U) {
                            ie_rsn_mismatch += 1.0f;
                        }
                    }
                    if (peer) {
                        spoofed_trusted_ap = true;
                        unclean_flags |= EWIDS_UNCLEAN_SSID_CLONE;
                        if (peer->rssi_init) {
                            float peer_jump = fabsf(rv - peer->iir_slow);
                            if (peer_jump > max_rssi_res) max_rssi_res = peer_jump;
                        }
                        memcpy(ctx->last_victim_bssid, peer->bssid, 6U);
                        memcpy(ctx->last_target_mac, p->bssid_mac, 6U);
                    } else if (ctx->calibrated) {
                        memcpy(ctx->last_target_mac, p->bssid_mac, 6U);
                    }

                    bool std_tu = (p->beacon_interval_tu == 0U ||
                                   fabsf((float)p->beacon_interval_tu - 100.0f) <= 8.0f ||
                                   fabsf((float)p->beacon_interval_tu - 200.0f) <= 8.0f);
                    if (!ctx->calibrated && std_tu && new_bssid_spawns <= alloc_spawn_cap) {
                        ap = alloc_bssid_entry(ctx, p->bssid_mac, p->timestamp_us);
                        if (ap) {
                            ap->ssid_hash     = p->ssid_hash;
                            remember_ssid_fingerprint(ap, p);
                            ap->ds_channel    = p->ds_chan ? p->ds_chan : ctx->current_channel;
                            ap->base_tu       = p->beacon_interval_tu ? p->beacon_interval_tu : 100U;
                            ap->base_ie_len   = (p->fc_subtype == 8U) ? p->ie_total_len : 0U;
                            ap->base_mfpc     = p->has_mfpc;
                            ap->base_mfpr     = p->has_mfpr;
                            ap->rssi_hist3[0] = ap->rssi_hist3[1] = ap->rssi_hist3[2] = rv;
                            ap->iir_fast      = rv;
                            ap->iir_slow      = rv;
                            ap->rssi_init     = 1U;
                            ap->last_tsf      = p->tsf_us;
                            ap->last_rx_us    = p->timestamp_us;
                            ap->win_bcn_cnt   = 1U;
                        }
                    }
                } else {
                    if (p->fc_subtype == 8U) {
                        ap->win_bcn_cnt++;
                        if (tx_is_ap && !p->ie_truncated && ap->ssid_hash == p->ssid_hash) {
                            remember_ssid_fingerprint(ap, p);
                        }
                    }

                    if (p->fc_subtype == 8U && ap->last_rx_us > 0ULL && p->tsf_us > 0ULL && ap->last_tsf > 0ULL) {
                        int64_t dt_tsf = (int64_t)p->tsf_us - (int64_t)ap->last_tsf;
                        int64_t dt_rx  = (int64_t)p->timestamp_us - (int64_t)ap->last_rx_us;
                        if (dt_tsf < -500LL) {
                            float skew = log10f(1.0f + fabsf((float)dt_tsf));
                            if (skew > tsf_clock_skew) tsf_clock_skew = skew;
                            if (ap->trusted) {
                                spoofed_trusted_ap = true;
                                unclean_flags |= EWIDS_UNCLEAN_TSF_REWIND;
                                memcpy(ctx->last_victim_bssid, ap->bssid, 6U);
                            }
                        } else if (dt_rx > 1000LL && dt_rx <= 1500000LL) {
                            float skew = log10f(1.0f + fabsf((float)(dt_tsf - dt_rx)) * 0.01f);
                            if (skew > tsf_clock_skew) tsf_clock_skew = skew;
                        }
                    }
                    if (p->tsf_us > 0ULL) ap->last_tsf = p->tsf_us;
                    ap->last_rx_us = p->timestamp_us;

                    /* IE length is compared beacon to beacon only: probe responses carry a different
                     * IE set (no TIM, optional vendor IEs), which matches the training pipeline. */
                    if (p->fc_subtype == 8U && ap->base_ie_len == 0U && !p->ie_truncated) {
                        ap->base_ie_len = p->ie_total_len;
                    }
                    if (ap->trusted || ap->total_obs_wins >= 2U) {
                        if (p->fc_subtype == 8U && !p->ie_truncated && p->ie_total_len > 0U && ap->base_ie_len > 0U) {
                            float ie_dev = fabsf((float)p->ie_total_len - (float)ap->base_ie_len)
                                         / fmaxf((float)ap->base_ie_len, 20.0f);
                            if (ie_dev > ie_rsn_mismatch) ie_rsn_mismatch = ie_dev;
                            if (ie_dev >= 0.30f && ap->trusted) {
                                spoofed_trusted_ap = true;
                                unclean_flags |= EWIDS_UNCLEAN_IE_LENGTH;
                                memcpy(ctx->last_victim_bssid, ap->bssid, 6U);
                            }
                        }
                        if (!p->ie_truncated && ap->base_mfpc == 1U && p->has_mfpc == 0U) {
                            ie_rsn_mismatch += 1.0f;
                            if (ap->trusted) {
                                spoofed_trusted_ap = true;
                                unclean_flags |= EWIDS_UNCLEAN_PMF_DOWNGRADE;
                                memcpy(ctx->last_victim_bssid, ap->bssid, 6U);
                            }
                        }
                        if (bssid_rssi_jump >= 12.0f && ap->trusted && ap->rssi_drift_streak < EWIDS_MOBILITY_STREAK_MIN) {
                            spoofed_trusted_ap = true;
                            unclean_flags |= EWIDS_UNCLEAN_RSSI_JUMP;
                            memcpy(ctx->last_victim_bssid, ap->bssid, 6U);
                        }
                    }
                }

                if (!ctx->calibrated && p->fc_subtype == 8U && !p->ie_truncated && p->ie_total_len > 0U) {
                    ctx->base_ie_len      = 0.85f * ctx->base_ie_len + 0.15f * (float)p->ie_total_len;
                    ctx->base_pmf_enabled = 0.90f * ctx->base_pmf_enabled + 0.10f * (float)p->has_mfpc;
                }
            }
        } else if (p->fc_type == 2U) {
            if (p->is_eapol) {
                n_eap++;
                if (p->eapol_msg_nr == 1U)      n_m1++;
                else if (p->eapol_msg_nr == 2U) n_m2++;
            } else {
                n_ned++;
                if ((p->fc_flags & 0x40U) == 0U) n_unprot_ned++;
            }
        }
    }

    /* Post-hop continuous DC-matched padding eliminates artificial step edge at bin 39 after channel switch */
    if (ctx->post_hop_warmup) {
        if (valid_pkts > 0U) {
            float b_avg = 0.0f, p_avg = 0.0f;
            for (int i = 39; i < EWIDS_FFT_N; ++i) {
                b_avg += ctx->bcn_ring64[i];
                p_avg += ctx->pkt_ring64[i];
            }
            b_avg *= (1.0f / 25.0f);
            p_avg *= (1.0f / 25.0f);
            for (int i = 0; i < 39; ++i) {
                ctx->bcn_ring64[i] = b_avg;
                ctx->pkt_ring64[i] = p_avg;
            }
        }
        ctx->post_hop_warmup = 0U;
    }

    uint32_t n_dd = n_deauth + n_disas;
    uint32_t active_aps = 0U;
    for (uint32_t i = 0; i < EWIDS_BSSID_MAX; ++i) {
        if (ctx->bssid_table[i].active) {
            active_aps++;
            if (ctx->bssid_table[i].win_bcn_cnt > 0U && ctx->bssid_table[i].win_bcn_cnt <= 5U && n_dd == 0U) {
                if (ctx->bssid_table[i].total_obs_wins < 60000U) {
                    ctx->bssid_table[i].total_obs_wins++;
                }
                if (ctx->cal_state == EWIDS_CAL_RUNNING && ctx->bssid_table[i].total_obs_wins >= 3U) {
                    ctx->bssid_table[i].trusted = 1U;
                }
            }
        }
    }

    /* 64-pt LUT-accelerated Radix-2 Hann-FFT on beacon arrival ring and packet arrival ring */
    float re[EWIDS_FFT_N], im[EWIDS_FFT_N];
    float bcn_mean = 0.0f, pkt_mean = 0.0f;
    for (int i = 0; i < EWIDS_FFT_N; ++i) {
        bcn_mean += ctx->bcn_ring64[i];
        pkt_mean += ctx->pkt_ring64[i];
    }
    bcn_mean *= (1.0f / 64.0f);
    pkt_mean *= (1.0f / 64.0f);

    for (int i = 0; i < EWIDS_FFT_N; ++i) {
        re[i] = (ctx->bcn_ring64[i] - bcn_mean) * ctx->hann64[i];
        im[i] = 0.0f;
    }
    ewids_fft64_radix2(re, im);
    float psd_sum = 0.0f, comb_energy = 0.0f;
    for (int k = 1; k <= 32; ++k) {
        float pv = re[k] * re[k] + im[k] * im[k];
        psd_sum += pv;
        if (k == 6 || k == 7 || k == 12 || k == 13 || k == 19 || k == 20) {
            comb_energy += pv;
        }
    }
    float beacon_fft_comb_ratio = (psd_sum > 1e-9f) ? (comb_energy / psd_sum) : 0.0f;

    for (int i = 0; i < EWIDS_FFT_N; ++i) {
        re[i] = (ctx->pkt_ring64[i] - pkt_mean) * ctx->hann64[i];
        im[i] = 0.0f;
    }
    ewids_fft64_radix2(re, im);
    float p_pkt_raw_sum = 0.0f, p_pkt_sum = 0.0f, log_p_sum = 0.0f;
    for (int k = 1; k <= 32; ++k) {
        float p_raw = re[k] * re[k] + im[k] * im[k];
        float pv    = p_raw + 1e-12f;
        p_pkt_raw_sum += p_raw;
        p_pkt_sum     += pv;
        log_p_sum     += logf(pv);
    }
    float psd_spectral_flatness = 0.0f;
    if (p_pkt_raw_sum > 1e-9f) {
        psd_spectral_flatness = expf(log_p_sum * (1.0f / 32.0f)) / (p_pkt_sum * (1.0f / 32.0f));
        if (!isfinite(psd_spectral_flatness)) psd_spectral_flatness = 0.0f;
        psd_spectral_flatness = clamp_f32(psd_spectral_flatness, 0.0f, 1.0f);
    }

    float haar_dwt_burst_ratio = ewids_haar_dwt_burst_ratio(ctx->pkt_ring64, pkt_mean);

    float mgmt_subtype_entropy = 0.0f;
    if (n_mgmt > 0U) {
        for (int k = 0; k < 16; ++k) {
            if (mgmt_hist[k] > 0U) {
                float pk = (float)mgmt_hist[k] / (float)n_mgmt;
                mgmt_subtype_entropy -= pk * (logf(pk) * (1.0f / 0.69314718f));
            }
        }
        mgmt_subtype_entropy *= 0.25f;
    }

    float cur_s = 0.0f, cal_s = 0.0f, subtype_js_divergence = 0.0f;
    for (int k = 0; k < 48; ++k) {
        cur_s += cur_hist48[k];
        cal_s += ctx->calib_subtype_hist[k];
    }
    if (cur_s > 0.0f && cal_s > 0.0f) {
        for (int k = 0; k < 48; ++k) {
            float p = cur_hist48[k] / cur_s;
            float q = ctx->calib_subtype_hist[k] / cal_s;
            float m = 0.5f * (p + q);
            if (p > 1e-9f) subtype_js_divergence += 0.5f * p * (logf(p / m) * (1.0f / 0.69314718f));
            if (q > 1e-9f) subtype_js_divergence += 0.5f * q * (logf(q / m) * (1.0f / 0.69314718f));
        }
        if (subtype_js_divergence > 1.0f) subtype_js_divergence = 1.0f;
    }

    float np_f              = (valid_pkts > 0U) ? (float)valid_pkts : 1.0f;
    float unprot_data_ratio = (n_ned > 0U) ? ((float)n_unprot_ned / (float)n_ned) : 0.0f;
    float bcast_dd_ratio    = (n_dd > 0U)  ? ((float)n_bcast_dd / (float)n_dd)   : 0.0f;

    int uniq_ta = __builtin_popcountll(ta_bitmap);
    int uniq_bs = __builtin_popcountll(bssid_bitmap);
    int uniq_ss = __builtin_popcountll(ssid_bitmap);

    out_res->valid_pkt_count  = valid_pkts;
    out_res->uniq_ta          = (uint32_t)uniq_ta;
    out_res->uniq_bssid       = (uint32_t)uniq_bs;
    out_res->uniq_ssid        = (uint32_t)uniq_ss;
    out_res->seq_jumps        = seq_jumps;
    out_res->n_bad_fcs        = n_bad_fcs;
    out_res->n_retry          = n_retry;
    out_res->n_eapol          = n_eap;
    out_res->new_bssid_spawns = new_bssid_spawns;
    out_res->active_aps       = active_aps;
    out_res->fcs_fail_pct     = (n_pkts > 0U) ? ((float)n_bad_fcs * 100.0f / (float)n_pkts) : 0.0f;
    out_res->airtime_pct      = fminf((tot_air_us / 250000.0f) * 100.0f, 100.0f);
    out_res->nav_pct          = fminf((tot_nav_us / 250000.0f) * 100.0f, 100.0f);

    float* x = ctx->x16_raw;
    x[EWIDS_FEAT_DEAUTH_DISAS_RATE]     = (float)n_dd * 4.0f;
    x[EWIDS_FEAT_MGMT_SUBTYPE_ENTROPY]  = mgmt_subtype_entropy;
    x[EWIDS_FEAT_SUBTYPE_JS_DIVERGENCE] = subtype_js_divergence;
    x[EWIDS_FEAT_UNPROT_BCAST_SCORE]    = unprot_data_ratio + bcast_dd_ratio;
    x[EWIDS_FEAT_SEQ_GAP_RATIO]         = (float)seq_jumps / (float)(seq_checked > 0U ? seq_checked : 1U);
    x[EWIDS_FEAT_IE_RSN_MISMATCH]       = ie_rsn_mismatch;
    x[EWIDS_FEAT_TSF_CLOCK_SKEW]        = tsf_clock_skew;
    x[EWIDS_FEAT_MAC_SSID_CARDINALITY]  = log1pf((float)uniq_ta) + 0.5f * log1pf((float)(uniq_bs + uniq_ss));
    x[EWIDS_FEAT_RSSI_DUAL_IIR_RES]     = max_rssi_res;
    x[EWIDS_FEAT_BEACON_FFT_COMB_RATIO] = beacon_fft_comb_ratio;
    x[EWIDS_FEAT_HAAR_DWT_BURST_RATIO]  = haar_dwt_burst_ratio;
    x[EWIDS_FEAT_PSD_SPECTRAL_FLATNESS] = psd_spectral_flatness;
    x[EWIDS_FEAT_NAV_AIRTIME_RATIO]     = fminf(tot_nav_us / 250000.0f, 2.0f);
    x[EWIDS_FEAT_RF_AIRTIME_UTIL]       = fminf(tot_air_us / 250000.0f, 2.0f);
    x[EWIDS_FEAT_RETRY_PWRMGT_SCORE]    = ((float)n_retry / np_f) + ((float)n_pwr_flips / fminf(np_f, 64.0f));
    x[EWIDS_FEAT_EAPOL_HANDSHAKE_ASYM]  = (float)(n_assoc_req + n_m1) / (float)(n_m2 + 1U);

    /* Reuse the gate score when this window does not change normalization. */
    /* After a rejected cold calibration the restored training reference
     * must also guard slow tracking. Only a first fit has no reference. */
    const bool gate_ran = valid_pkts > 0U && (ctx->backup_valid || ctx->calibrated);
    float pre_cal_risk = 0.0f;
    bool normalization_changed = false;
    if (gate_ran) {
        ewids_scale_raw16(ctx->x16_raw, ctx->feat_med, ctx->feat_scale, ctx->z16_norm);
        uint32_t gate_start = read_cycles();
        pre_cal_risk = ewids_score_fp32(ctx->z16_norm);
        out_res->cycles_risk_gate = read_cycles() - gate_start;
    }
    const bool risk_clean = !gate_ran || (pre_cal_risk <= FP32_GATE);
    bool window_is_clean = (n_dd == 0U) && (!spoofed_trusted_ap) &&
                           (ie_rsn_mismatch < 1.0f) &&
                           (x[EWIDS_FEAT_EAPOL_HANDSHAKE_ASYM] < 3.0f) &&
                           risk_clean;
    if (n_dd > 0U)                                    unclean_flags |= EWIDS_UNCLEAN_DEAUTH_DISAS;
    if (ie_rsn_mismatch >= 1.0f)                      unclean_flags |= EWIDS_UNCLEAN_RSN_MISMATCH;
    if (x[EWIDS_FEAT_EAPOL_HANDSHAKE_ASYM] >= 3.0f)  unclean_flags |= EWIDS_UNCLEAN_EAPOL_ASYM;
    if (!risk_clean)                                  unclean_flags |= EWIDS_UNCLEAN_RISK_GATE;
    if (valid_pkts == 0U)                             unclean_flags |= EWIDS_UNCLEAN_NO_VALID_RX;
    out_res->unclean_flags = unclean_flags;

    /* Windows without usable frames increment neither calibration counter. */
    if (calibrating && valid_pkts > 0U) {
        /* A newly selected channel has no continuous signal history. Keep
         * protocol evidence, but never learn from the transition window. */
        const uint32_t transient = EWIDS_UNCLEAN_RSSI_JUMP | EWIDS_UNCLEAN_RISK_GATE;
        const bool settling = out_res->in_hop_warmup && !(unclean_flags & ~transient);
        /* Multiple BSSIDs can legitimately advertise the same SSID.
         * Exclude (never learn from) a name-only match below the alert
         * threshold. Bound deferrals, and always count corroborating evidence.
         * Cold calibration has no prior reference and stays conservative. */
        const bool shared_only = unclean_flags == EWIDS_UNCLEAN_SSID_CLONE &&
                                 gate_ran && pre_cal_risk < FP32_TAU &&
                                 ctx->cal_shared_wins < ctx->cal_target_wins;
        if (!settling && window_is_clean) {
            for (uint32_t k = 0; k < EWIDS_SUBTYPE_BINS; ++k) ctx->calib_subtype_hist[k] += cur_hist48[k];
            ctx->cal_clean_wins++;
            for (int k = 0; k < EWIDS_DIM; ++k) {
                ctx->cal_sum_xl[k] += sym_log1p_f32(ctx->x16_raw[k]);
            }
            if (ctx->cal_clean_wins >= ctx->cal_target_wins) {
                normalization_changed = true;
                for (int k = 0; k < EWIDS_DIM; ++k) {
                    if (EWIDS_IS_AMBIENT[k]) {
                        float mean_xl = ctx->cal_sum_xl[k] / (float)ctx->cal_clean_wins;
                        ctx->feat_med[k] = mean_xl - FP32_MU[k] * ctx->feat_scale[k];
                    } else {
                        ctx->feat_med[k] = FP32_MED[k];
                    }
                }
                ctx->cal_state      = EWIDS_CAL_LOCKED_CLEAN;
                ctx->calibrated     = true;
                ctx->has_prev_score = false;
                for (uint32_t i = 0; i < EWIDS_BSSID_MAX; ++i) {
                    if (ctx->bssid_table[i].active && ctx->bssid_table[i].total_obs_wins >= 2U) {
                        ctx->bssid_table[i].trusted = 1U;
                    }
                }
            }
        } else {
            memcpy(ctx->bssid_table, window_bssids, sizeof(window_bssids));
            ctx->bssid_count = window_bssid_count;
            ctx->base_ie_len = window_base_ie_len;
            ctx->base_pmf_enabled = window_base_pmf_enabled;
            /* The RF snapshot is restored for BOTH rejected and skipped
             * observations, so neither can change the trusted AP table. */
            if (settling) {
                ctx->cal_settle_wins++;
            } else if (shared_only) {
                ctx->cal_shared_wins++;
            } else {
                ctx->cal_reject_flags |= unclean_flags;
                ctx->cal_contaminated_wins++;
            }
            uint32_t max_contam = (ctx->cal_target_wins / 10U >= 3U) ? (ctx->cal_target_wins / 10U) : 3U;
            if (ctx->cal_contaminated_wins >= max_contam) {
                normalization_changed = true;
                ctx->cal_state  = EWIDS_CAL_REJECTED_CONTAMINATED;
                ctx->calibrated = true;
                if (ctx->backup_valid) {
                    memcpy(ctx->feat_med,   ctx->backup_feat_med,   sizeof(ctx->feat_med));
                    memcpy(ctx->feat_scale, ctx->backup_feat_scale, sizeof(ctx->feat_scale));
                } else {
                    memcpy(ctx->feat_med,   FP32_MED,   sizeof(ctx->feat_med));
                    memcpy(ctx->feat_scale, FP32_SCALE, sizeof(ctx->feat_scale));
                }
                restore_rf_reference(ctx);
                ctx->has_prev_score = false;
            }
            out_res->active_aps = ctx->bssid_count;
        }
    } else if (ctx->calibrated && window_is_clean && valid_pkts > 0U && !out_res->in_hop_warmup) {
        /* Slow ambient tracking (alpha = 0.001) on clean windows only */
        normalization_changed = true;
        for (int k = 0; k < EWIDS_DIM; ++k) {
            if (EWIDS_IS_AMBIENT[k]) {
                float target_med = sym_log1p_f32(ctx->x16_raw[k]) - FP32_MU[k] * ctx->feat_scale[k];
                ctx->feat_med[k] = 0.999f * ctx->feat_med[k] + 0.001f * target_med;
            }
        }
    }

    bool compute_final_score = !gate_ran || normalization_changed || ctx->benchmark_all_backends;
    if (!gate_ran || normalization_changed) {
        ewids_scale_raw16(ctx->x16_raw, ctx->feat_med, ctx->feat_scale, ctx->z16_norm);
    }
    out_res->cycles_dsp = read_cycles() - c_dsp0 - out_res->cycles_risk_gate;

    if (compute_final_score) {
        uint32_t c0 = read_cycles();
        out_res->raw_score = ewids_score_fp32(ctx->z16_norm);
        out_res->cycles_fp32 = read_cycles() - c0;
    } else {
        out_res->raw_score = pre_cal_risk;
    }
    out_res->score_fp32 = out_res->raw_score;
#ifdef EWIDS_REFERENCE_KERNELS
    if (ctx->benchmark_all_backends) {
        uint32_t c0 = read_cycles();
        volatile float scalar = ewids_infer_s16_scalar(ctx->z16_norm);
        out_res->cycles_s16_scalar = read_cycles() - c0;
        c0 = read_cycles();
        out_res->score_s16 = ewids_infer_s16_pie_simd(ctx->z16_norm);
        out_res->cycles_s16_simd = read_cycles() - c0;
        c0 = read_cycles();
        scalar = ewids_infer_s8_scalar(ctx->z16_norm);
        out_res->cycles_s8_scalar = read_cycles() - c0;
        c0 = read_cycles();
        out_res->score_s8 = ewids_infer_s8_pie_simd(ctx->z16_norm);
        out_res->cycles_s8_simd = read_cycles() - c0;
        (void)scalar;
    }
#endif
    out_res->smooth_score = ewids_causal_spike_step(
        out_res->raw_score, &ctx->prev_raw_score, &ctx->has_prev_score
    );

    float thr = (ctx->alert_threshold > 0.5f) ? ctx->alert_threshold : FP32_TAU;
    out_res->is_suspicious = (valid_pkts > 0U) && (out_res->raw_score >= 0.70f * thr);
    out_res->is_alert      = ctx->calibrated && (valid_pkts > 0U) && (out_res->smooth_score >= thr);
    ctx->alarm_active      = out_res->is_alert;

    /* Attack tag for display and telemetry; it does not affect raw_score, smooth_score, or is_alert */
    if (!out_res->is_alert) {
        if (ctx->cal_state == EWIDS_CAL_RUNNING) {
            out_res->attack_name = "CALIBRATING";
        } else if (ctx->cal_state == EWIDS_CAL_REJECTED_CONTAMINATED) {
            out_res->attack_name = "CAL_REJECTED";
        } else {
            out_res->attack_name = out_res->is_suspicious ? "SUSPICIOUS_DWELL" : "SAFE";
        }
    } else if (n_dd > 0U) {
        out_res->attack_name = (n_disas > n_deauth) ? "DISAS" : "DEAUTH";
    } else if (x[EWIDS_FEAT_EAPOL_HANDSHAKE_ASYM] >= 3.0f) {
        out_res->attack_name = "REASSOC";
    } else if (spoofed_trusted_ap) {
        out_res->attack_name = "EVIL_TWIN";
    } else if (new_bssid_spawns > 0U || ie_rsn_mismatch >= 1.0f) {
        out_res->attack_name = "ROGUE_AP";
    } else {
        out_res->attack_name = "L2_ANOMALY";
    }
}
