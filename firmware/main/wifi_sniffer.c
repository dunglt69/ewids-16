#include "wifi_sniffer.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"

/* Weighted 2.4 GHz hop schedule prioritizing non-overlapping channels 1, 6, 11 */
static const uint8_t HOP_SCHEDULE[22] = {
    1, 6, 11, 2, 3,
    1, 6, 11, 4, 5,
    1, 6, 11, 7, 8,
    1, 6, 11, 9, 10, 12, 13
};

static ewids_ringbuf_t* s_rb = NULL;

static uint8_t rx_rate_half_mbps(const wifi_pkt_rx_ctrl_t* c) {
    if (c->sig_mode == 0) {
        switch (c->rate) {
            case 0x00: return 2U;   /* 1.0 Mbps CCK  */
            case 0x01: return 4U;   /* 2.0 Mbps CCK  */
            case 0x02: return 11U;  /* 5.5 Mbps CCK  */
            case 0x03: return 22U;  /* 11.0 Mbps CCK */
            case 0x0B: return 12U;  /* 6.0 Mbps OFDM */
            case 0x0F: return 18U;  /* 9.0 Mbps OFDM */
            case 0x0A: return 24U;  /* 12.0 Mbps OFDM */
            case 0x0E: return 36U;  /* 18.0 Mbps OFDM */
            case 0x09: return 48U;  /* 24.0 Mbps OFDM */
            case 0x0D: return 72U;  /* 36.0 Mbps OFDM */
            case 0x08: return 96U;  /* 48.0 Mbps OFDM */
            case 0x0C: return 108U; /* 54.0 Mbps OFDM */
            default:   return 12U;
        }
    }
    if (c->sig_mode == 1) {
        static const uint8_t ht20_half[8] = { 13U, 26U, 39U, 52U, 78U, 104U, 117U, 130U };
        return ht20_half[c->mcs & 7U];
    }
    return 130U;
}

static void sniffer_rx_cb(void* buf, wifi_promiscuous_pkt_type_t type) {
    if (!s_rb || !buf) return;
    const wifi_promiscuous_pkt_t* pkt = (const wifi_promiscuous_pkt_t*)buf;
    const wifi_pkt_rx_ctrl_t* c       = &pkt->rx_ctrl;

    /* Type-aware Layer-2 capture ceiling:
     * - Management frames up to 512 B so the RSN element (tag 48) behind vendor and HE elements is kept.
     * - Control and Data frames capped at 64 B (MAC + LLC/SNAP + EAPOL header; payload is not kept).
     * - WIFI_PKT_MISC / FCS-failed frames pass no payload and are only counted as PHY errors. */
    uint16_t cap_len = 0U;
    if (type == WIFI_PKT_MGMT && c->rx_state == 0) {
        cap_len = (c->sig_len > EWIDS_MGMT_CAP_LEN) ? (uint16_t)EWIDS_MGMT_CAP_LEN : (uint16_t)c->sig_len;
    } else if ((type == WIFI_PKT_CTRL || type == WIFI_PKT_DATA) && c->rx_state == 0) {
        cap_len = (c->sig_len > EWIDS_CTRL_DATA_CAP_LEN) ? (uint16_t)EWIDS_CTRL_DATA_CAP_LEN : (uint16_t)c->sig_len;
    }

    /* ESP-IDF sig_len includes four FCS bytes. Keep the on-air length
     * for airtime, but never expose any of the FCS as MAC bytes. */
    const uint16_t mac_len = c->sig_len > 4U ? (uint16_t)(c->sig_len - 4U) : 0U;
    if (cap_len > mac_len) cap_len = mac_len;

    (void)ewids_core0_parse_and_push_on_channel(
        s_rb,
        (uint64_t)esp_timer_get_time(),
        (int8_t)c->rssi,
        (int8_t)c->noise_floor,
        rx_rate_half_mbps(c),
        (uint8_t)c->sig_mode,
        (uint8_t)c->rx_state,
        (uint16_t)c->sig_len,
        (cap_len > 0U) ? pkt->payload : NULL,
        cap_len,
        (uint8_t)c->channel
    );
}

void ewids_sniffer_start(ewids_ringbuf_t* rb, uint8_t initial_channel) {
    s_rb = rb;
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    cfg.nvs_enable = 0;
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    /* Receive-only: the sniffer never transmits */
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_NULL));
    ESP_ERROR_CHECK(esp_wifi_start());

    wifi_promiscuous_filter_t filt = {
        .filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT |
                       WIFI_PROMIS_FILTER_MASK_CTRL |
                       WIFI_PROMIS_FILTER_MASK_DATA |
                       WIFI_PROMIS_FILTER_MASK_DATA_AMPDU |
                       WIFI_PROMIS_FILTER_MASK_FCSFAIL
    };
    wifi_promiscuous_filter_t ctrl_filt = {
        .filter_mask = WIFI_PROMIS_CTRL_FILTER_MASK_ALL
    };
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&filt));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_ctrl_filter(&ctrl_filt));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_rx_cb(&sniffer_rx_cb));
    ESP_ERROR_CHECK(ewids_sniffer_set_channel(initial_channel));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
}

esp_err_t ewids_sniffer_set_channel(uint8_t channel) {
    if (channel < 1U || channel > 13U) return ESP_ERR_INVALID_ARG;
    return esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE);
}

uint8_t ewids_sniffer_next_hop_channel(uint8_t* slot_idx) {
    if (!slot_idx) return 1U;
    *slot_idx = (uint8_t)((*slot_idx + 1U) % sizeof(HOP_SCHEDULE));
    return HOP_SCHEDULE[*slot_idx];
}
