#ifndef EWIDS_ENGINE_H
#define EWIDS_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if !defined(__cplusplus)
#include <stdatomic.h>
#define EWIDS_ATOMIC_U32 _Atomic uint32_t
#else
#define EWIDS_ATOMIC_U32 volatile uint32_t
#endif

#include "ewids_dsp.h"

#ifdef __cplusplus
extern "C" {
#endif

#define EWIDS_RING_CAPACITY        512U  /* Lock-free SPSC ring buffer between Core 0 and Core 1 */
#define EWIDS_MAC_TABLE_SLOTS      128U  /* Power-of-two per-TA sequence & power-mgmt table      */
#define EWIDS_BSSID_MAX            32U   /* Isolated per-BSSID state table for multi-AP tracking */
#define EWIDS_FLOOD_MAX_PER_WIN    1024U /* Core 0 token-bucket ceiling per 250 ms window        */
#define EWIDS_MGMT_CAP_LEN         512U  /* Beacon/ProbeResp cap to reach RSN Tag 48 on Wi-Fi 6  */
#define EWIDS_CTRL_DATA_CAP_LEN    64U   /* MAC + LLC/SNAP + EAPOL header, no payload            */

#define EWIDS_MOBILITY_STREAK_MIN  12U   /* Consecutive clean unimodal beacons before Huber re-lock */
#define EWIDS_MOBILITY_SPREAD_MAX  4.0f  /* Max 3-pt RSSI spread (dB) for benign unimodal drift     */
#define EWIDS_MOBILITY_HUBER_CLIP  2.0f  /* Max dB step per beacon during slow mobility re-lock     */
#define EWIDS_MOBILITY_HUBER_ALPHA 0.05f /* Re-lock rate (~2-4 s settle, immune to 1 s attacks)     */

#define EWIDS_NVS_MAGIC            0x45573136UL /* "EW16" */
#define EWIDS_NVS_VERSION          7U
#define EWIDS_SUBTYPE_BINS         48U

/* Orthogonal 16-feature vector (4 physical/protocol planes x 4 features = 2 x 128-bit S16 SIMD) */
typedef enum {
    /* Plane 1: IEEE 802.11 Management & Broadcast Frame Dynamics */
    EWIDS_FEAT_DEAUTH_DISAS_RATE     = 0,
    EWIDS_FEAT_MGMT_SUBTYPE_ENTROPY  = 1,
    EWIDS_FEAT_SUBTYPE_JS_DIVERGENCE = 2,
    EWIDS_FEAT_UNPROT_BCAST_SCORE    = 3,
    /* Plane 2: Per-BSSID Sequence, RSN/IE & TSF Clock Integrity */
    EWIDS_FEAT_SEQ_GAP_RATIO         = 4,
    EWIDS_FEAT_IE_RSN_MISMATCH       = 5,
    EWIDS_FEAT_TSF_CLOCK_SKEW        = 6,
    EWIDS_FEAT_MAC_SSID_CARDINALITY  = 7,
    /* Plane 3: Time-Frequency DSP (Median-IIR, 64-pt Hann-FFT, Haar DWT, PSD) */
    EWIDS_FEAT_RSSI_DUAL_IIR_RES     = 8,
    EWIDS_FEAT_BEACON_FFT_COMB_RATIO = 9,
    EWIDS_FEAT_HAAR_DWT_BURST_RATIO  = 10,
    EWIDS_FEAT_PSD_SPECTRAL_FLATNESS = 11,
    /* Plane 4: PHY Airtime, CSMA/CA NAV & 802.11i EAPOL Handshake Symmetry */
    EWIDS_FEAT_NAV_AIRTIME_RATIO     = 12,
    EWIDS_FEAT_RF_AIRTIME_UTIL       = 13,
    EWIDS_FEAT_RETRY_PWRMGT_SCORE    = 14,
    EWIDS_FEAT_EAPOL_HANDSHAKE_ASYM  = 15,
    EWIDS_DIM                        = 16
} ewids_feat_id_t;

typedef enum {
    EWIDS_CAL_BOOT_INIT             = 0,
    EWIDS_CAL_RUNNING               = 1,
    EWIDS_CAL_LOCKED_CLEAN          = 2,
    EWIDS_CAL_REJECTED_CONTAMINATED = 3
} ewids_cal_state_t;

/* Compact Layer-2 frame summary pushed by Core 0 into the lock-free SPSC ring buffer */
#define EWIDS_SSID_MAX_LEN 32U
#define EWIDS_WINDOW_US 250000ULL

typedef struct {
    uint64_t timestamp_us;
    uint64_t tsf_us;
    uint16_t sig_len;
    uint16_t nav_duration_us;
    uint16_t seq_num;
    uint16_t beacon_interval_tu;
    uint16_t reason_code;
    uint16_t ie_total_len;
    int8_t   rssi_dbm;
    int8_t   noise_floor_dbm;
    uint8_t  rate_half_mbps;
    uint8_t  sig_mode;          /* 0: 11b/g, 1: 11n HT, 2: VHT, 3: HE */
    uint8_t  rx_state;          /* 0: FCS valid, !=0: CRC/PHY error (BLE/microwave/collision) */
    uint8_t  fc_type;           /* 0: Mgmt, 1: Ctrl, 2: Data, 3: Misc */
    uint8_t  fc_subtype;
    uint8_t  fc_flags;          /* bit0:ToDS, bit1:FromDS, bit2:MoreFrag, bit3:Retry, bit4:PwrMgt, bit5:MoreData, bit6:Protected */
    uint8_t  is_broadcast_ra;
    uint8_t  is_eapol;
    uint8_t  eapol_msg_nr;      /* 1..4 */
    uint8_t  has_rsn;           /* Tag 48 RSN IE present (WPA2/WPA3) */
    uint8_t  has_mfpc;          /* RSN Capabilities bit 7 (802.11w PMF Capable) */
    uint8_t  has_mfpr;          /* RSN Capabilities bit 6 (802.11w PMF Required) */
    uint8_t  ie_truncated;      /* 1 if capture ended before end of Beacon/ProbeResp IEs */
    uint8_t  ds_chan;
    uint8_t  bssid_hash;
    uint8_t  ta_hash;
    uint8_t  ssid_hash;
    uint16_t bssid_tag;
    uint8_t  ra_mac[6];
    uint8_t  ta_mac[6];
    uint8_t  bssid_mac[6];      /* Resolved 6-byte BSSID via IEEE 802.11 ToDS/FromDS */
    uint8_t  rx_channel;        /* Driver metadata. Zero for fixtures without a channel. */
    uint8_t  ssid_len;
    uint8_t  ssid[EWIDS_SSID_MAX_LEN];
} ewids_pkt_event_t;

typedef struct {
    uint64_t start_us;
    uint32_t count;
    uint32_t overflow;
    uint32_t discarded;
    uint8_t channel;
} ewids_rx_window_t;

typedef struct {
    uint64_t seen_us;
    uint8_t bssid[6];
    uint8_t len;
    uint8_t name[EWIDS_SSID_MAX_LEN];
} ewids_ssid_entry_t;

typedef struct {
    ewids_ssid_entry_t entries[EWIDS_BSSID_MAX];
} ewids_ssid_cache_t;

/* Per-BSSID baseline isolating each network in dense multi-AP deployments (exact 64 bytes) */
typedef struct {
    uint64_t last_tsf;
    uint64_t last_rx_us;
    float    rssi_hist3[3];
    float    iir_fast;
    float    iir_slow;
    uint16_t base_tu;
    uint16_t base_ie_len;
    uint16_t win_bcn_cnt;
    uint16_t total_obs_wins;
    uint8_t  bssid[6];
    uint8_t  ssid_hash;
    uint8_t  ds_channel;
    uint8_t  base_mfpc;
    uint8_t  base_mfpr;
    uint8_t  rssi_init;
    uint8_t  trusted;
    uint8_t  active;
    uint8_t  rssi_drift_streak; /* Clean unimodal streak enabling mobility-safe Huber re-lock */
    /* Previously zeroed padding in stored profiles. A zero length means
     * the full fingerprint is not available yet (legacy or hidden SSID). */
    uint8_t  ssid_length;
    uint8_t  reserved;
    uint32_t ssid_fingerprint;
} ewids_bssid_entry_t;

/* Persistent, versioned calibration profile with a CRC-32 trailer. */
typedef struct {
    uint32_t            magic;
    uint32_t            version;
    float               feat_med[EWIDS_DIM];
    float               feat_scale[EWIDS_DIM];
    uint8_t             ap_count;
    uint8_t             reserved[7];
    ewids_bssid_entry_t aps[EWIDS_BSSID_MAX];
    float               subtype_hist[EWIDS_SUBTYPE_BINS];
    float               base_ie_len;
    float               base_pmf_enabled;
    uint32_t            reserved_tail;
    uint32_t            crc32;
} ewids_nvs_cal_blob_t;

/* Lock-free Single-Producer (Core 0) Single-Consumer (Core 1) ring buffer */
typedef struct {
    EWIDS_ATOMIC_U32  head;
    EWIDS_ATOMIC_U32  tail;
    EWIDS_ATOMIC_U32  dropped_pkts;
    EWIDS_ATOMIC_U32  flood_shed_pkts;
    uint64_t          cur_bucket_id;
    uint32_t          bucket_pkt_cnt;
    ewids_pkt_event_t slots[EWIDS_RING_CAPACITY];
} ewids_ringbuf_t;

#if !defined(__cplusplus)
static inline bool ewids_ring_pop(ewids_ringbuf_t* rb, ewids_pkt_event_t* out) {
    uint32_t tail = atomic_load_explicit(&rb->tail, memory_order_relaxed);
    uint32_t head = atomic_load_explicit(&rb->head, memory_order_acquire);
    if (tail == head) {
        return false;
    }
    if (out) {
        *out = rb->slots[tail];
    }
    atomic_store_explicit(&rb->tail, (tail + 1u) & (EWIDS_RING_CAPACITY - 1u), memory_order_release);
    return true;
}

static inline uint32_t ewids_ring_dropped(const ewids_ringbuf_t* rb) {
    return atomic_load_explicit(&rb->dropped_pkts, memory_order_relaxed);
}

static inline uint32_t ewids_ring_flood_shed(const ewids_ringbuf_t* rb) {
    return atomic_load_explicit(&rb->flood_shed_pkts, memory_order_relaxed);
}
#endif

/* Core 1 online DSP, multi-BSSID table, risk-gated calibration, and EWIDS-16 inference context */
typedef struct {
    float    bcn_ring64[EWIDS_FFT_N];
    float    pkt_ring64[EWIDS_FFT_N];
    float    hann64[EWIDS_FFT_N];

    int16_t             last_seq_by_ta[EWIDS_MAC_TABLE_SLOTS];
    uint16_t            last_tag_by_ta[EWIDS_MAC_TABLE_SLOTS];
    uint8_t             last_pwr_by_ta[EWIDS_MAC_TABLE_SLOTS];
    ewids_bssid_entry_t bssid_table[EWIDS_BSSID_MAX];
    uint8_t             bssid_count;
    uint8_t             current_channel;
    uint8_t             post_hop_warmup; /* 1 on first window after channel hop for DC-matched padding */

    /* Risk-gated local environment calibration */
    ewids_cal_state_t cal_state;
    uint32_t          cal_target_wins;
    uint32_t          cal_clean_wins;
    uint32_t          cal_contaminated_wins;
    uint32_t          cal_reject_flags;   /* union over counted contaminated windows */
    uint32_t          cal_shared_wins;    /* excluded low-score, same-name windows */
    uint32_t          cal_settle_wins;    /* usable but excluded during transitions */
    bool              calibrated;
    bool              backup_valid;
    bool              benchmark_all_backends; /* host/QEMU reference measurements only */
    float             feat_med[EWIDS_DIM];
    float             feat_scale[EWIDS_DIM];
    float             backup_feat_med[EWIDS_DIM];
    float             backup_feat_scale[EWIDS_DIM];
    float             cal_sum_xl[EWIDS_DIM];
    float             calib_subtype_hist[EWIDS_SUBTYPE_BINS];
    float             backup_subtype_hist[EWIDS_SUBTYPE_BINS];
    ewids_bssid_entry_t backup_bssid_table[EWIDS_BSSID_MAX];
    uint8_t           backup_bssid_count;
    float             backup_base_ie_len;
    float             backup_base_pmf_enabled;

    float    alert_threshold;
    float    base_ie_len;
    float    base_pmf_enabled;

    /* Causal O(1) asymmetric spike suppressor: s[t] = 0.75*a[t] + 0.25*min(a[t], a[t-1]) */
    float    prev_raw_score;
    bool     has_prev_score;
    bool     alarm_active;
    uint8_t  last_target_mac[6];
    uint8_t  last_victim_bssid[6];

    /* 16-byte aligned feature buffers for Xtensa PIE 128-bit SIMD */
    float    x16_raw[EWIDS_DIM]  __attribute__((aligned(16)));
    float    z16_norm[EWIDS_DIM] __attribute__((aligned(16)));
} ewids_dsp_ctx_t;

/* Output telemetry of one 250 ms window evaluation */
typedef struct {
    uint32_t    win_index;
    uint32_t    pkt_count;
    uint32_t    valid_pkt_count;
    float       score_fp32;
    float       score_s16;
    float       score_s8;
    float       raw_score;
    float       smooth_score;
    bool        is_alert;
    bool        is_suspicious;
    bool        in_hop_warmup;
    const char* attack_name;
    uint32_t    cycles_dsp;
    uint32_t    cycles_risk_gate;
    uint32_t    cycles_fp32;
    uint32_t    cycles_s16_scalar;
    uint32_t    cycles_s16_simd;
    uint32_t    cycles_s8_scalar;
    uint32_t    cycles_s8_simd;
    uint32_t    uniq_ta;
    uint32_t    uniq_bssid;
    uint32_t    uniq_ssid;
    uint32_t    seq_jumps;
    uint32_t    n_bad_fcs;
    uint32_t    n_retry;
    uint32_t    n_eapol;
    uint32_t    new_bssid_spawns;
    uint32_t    active_aps;
    float       fcs_fail_pct;   /* Co-channel / BLE / microwave PHY corruption percentage */
    float       airtime_pct;
    float       nav_pct;
    uint32_t    unclean_flags;  /* EWIDS_UNCLEAN_* reasons why the window is not usable for calibration */
} ewids_window_result_t;

/* Bits of ewids_window_result_t.unclean_flags */
#define EWIDS_UNCLEAN_DEAUTH_DISAS   (1U << 0)  /* deauthentication or disassociation frames seen */
#define EWIDS_UNCLEAN_SSID_CLONE     (1U << 1)  /* new BSSID advertises the SSID of a trusted AP */
#define EWIDS_UNCLEAN_TSF_REWIND     (1U << 2)  /* beacon TSF of a trusted AP moved backwards */
#define EWIDS_UNCLEAN_IE_LENGTH      (1U << 3)  /* beacon IE length of a trusted AP changed by >= 30% */
#define EWIDS_UNCLEAN_PMF_DOWNGRADE  (1U << 4)  /* trusted AP stopped advertising PMF capability */
#define EWIDS_UNCLEAN_RSSI_JUMP      (1U << 5)  /* RSSI of a trusted AP jumped >= 12 dB without drift */
#define EWIDS_UNCLEAN_RSN_MISMATCH   (1U << 6)  /* ie_rsn_mismatch feature >= 1 */
#define EWIDS_UNCLEAN_EAPOL_ASYM     (1U << 7)  /* association / EAPOL M1 frames without matching M2 */
#define EWIDS_UNCLEAN_RISK_GATE      (1U << 8)  /* recalibration: model score above the calibration gate */
#define EWIDS_UNCLEAN_NO_VALID_RX    (1U << 9)  /* no usable RF observations; wait for traffic */

void ewids_ring_init(ewids_ringbuf_t* rb);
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
);
static inline bool ewids_core0_parse_and_push(
    ewids_ringbuf_t* rb, uint64_t timestamp_us, int8_t rssi_dbm, int8_t noise_floor_dbm,
    uint8_t rate_half_mbps, uint8_t sig_mode, uint8_t rx_state, uint16_t sig_len,
    const uint8_t* payload, uint16_t cap_len
) {
    return ewids_core0_parse_and_push_on_channel(rb, timestamp_us, rssi_dbm, noise_floor_dbm,
                                                rate_half_mbps, sig_mode, rx_state, sig_len,
                                                payload, cap_len, 0U);
}

void ewids_collect_window(ewids_ringbuf_t* rb, ewids_rx_window_t* window,
                          ewids_pkt_event_t* events, uint32_t capacity);
void ewids_ssid_remember(ewids_ssid_cache_t* cache, const ewids_pkt_event_t* event);
bool ewids_ssid_display(const ewids_ssid_cache_t* cache, const uint8_t bssid[6],
                       uint64_t now_us, char out[EWIDS_SSID_MAX_LEN + 1U]);

void ewids_dsp_init(ewids_dsp_ctx_t* ctx);
void ewids_request_calibration(ewids_dsp_ctx_t* ctx, uint32_t target_windows);
void ewids_on_channel_hop(ewids_dsp_ctx_t* ctx, uint8_t new_channel);
void ewids_reset_rx_history(ewids_dsp_ctx_t* ctx);
void ewids_export_nvs_blob(const ewids_dsp_ctx_t* ctx, ewids_nvs_cal_blob_t* out_blob);
bool ewids_import_nvs_blob(ewids_dsp_ctx_t* ctx, const ewids_nvs_cal_blob_t* in_blob);
const char* ewids_cal_state_name(ewids_cal_state_t state);

void ewids_core1_process_window(
    ewids_dsp_ctx_t* ctx,
    const ewids_pkt_event_t* pkts,
    uint32_t n_pkts,
    uint64_t win_start_us,
    uint32_t win_index,
    ewids_window_result_t* out_res
);

/* Direct 1-to-1 EWIDS-16 mathematical & PIE SIMD kernels */
void  ewids_scale_raw16(
    const float x_raw[EWIDS_DIM],
    const float med[EWIDS_DIM],
    const float scale[EWIDS_DIM],
    float z_out[EWIDS_DIM]
);
float ewids_score_fp32(const float z[EWIDS_DIM]);
#ifdef EWIDS_REFERENCE_KERNELS
float ewids_infer_fp32(const float z[EWIDS_DIM]);
float ewids_infer_s16_scalar(const float z[EWIDS_DIM]);
float ewids_infer_s16_pie_simd(const float z[EWIDS_DIM]);
float ewids_infer_s8_scalar(const float z[EWIDS_DIM]);
float ewids_infer_s8_pie_simd(const float z[EWIDS_DIM]);
#endif
float ewids_causal_spike_step(float a_curr, float* prev_a, bool* has_prev);
bool  ewids_debounce_step(bool raw_alert, uint8_t* consec_hits, uint8_t req_hits);

/* Feature-vector evaluation & calibration verification APIs (no labels involved) */
void ewids_eval_feature_vector(
    const float x_raw[EWIDS_DIM],
    float* prev_raw_score,
    bool* has_prev_score,
    uint32_t win_index,
    bool benchmark_all_backends,
    ewids_window_result_t* out_res
);

void ewids_eval_replay_cal_step(
    ewids_dsp_ctx_t* cal_ctx,
    const float x_raw[EWIDS_DIM],
    uint32_t win_index,
    ewids_window_result_t* out_res
);

#ifdef __cplusplus
}
#endif

#endif /* EWIDS_ENGINE_H */
