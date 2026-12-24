/* The receiver. In promiscuous mode the radio hands over every frame it can decode, whoever it is for. */
#include "wifi_sniffer.h"
#include "esp_cpu.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include <stdlib.h>
#include <string.h>

static ewids_queue_t *frames;
static ewids_network_t kept; /* changed only while the receiver is off */
static bool keep_all;        /* recording build */
static _Atomic uint32_t cycles, received;

/* PHY rate in 100 kbit/s. */
static uint16_t rate(const wifi_pkt_rx_ctrl_t *c) {
    static const uint16_t legacy[16] = {10,  20,  55,  110, 10,  20,  55,  110, /* DSSS and CCK */
                                        480, 240, 120, 60,  540, 360, 180, 90}; /* OFDM */
    static const uint16_t ht20[8] = {65, 130, 195, 260, 390, 520, 585, 650};
    static const uint16_t ht40[8] = {135, 270, 405, 540, 810, 1080, 1215, 1350};
    if (c->sig_mode == 0) {
        return legacy[c->rate & 15];
    }
    const uint32_t r = (c->cwb ? ht40 : ht20)[c->mcs & 7];
    return (uint16_t)(c->sgi ? r * 10 / 9 : r);
}

/* Called by the Wi-Fi driver for every frame. Must be quick: parse, keep only our network, put it into the
 * queue. */
static void on_frame(void *buffer, wifi_promiscuous_pkt_type_t type) {
    const uint32_t start = esp_cpu_get_cycle_count();
    const wifi_promiscuous_pkt_t *packet = buffer;
    const wifi_pkt_rx_ctrl_t *c = &packet->rx_ctrl;
    if (type == WIFI_PKT_MISC || c->rx_state || c->sig_len <= 4) {
        return;
    }
    const ewids_rx_t rx = {.t_us = (uint64_t)esp_timer_get_time(),
                           .mac_us = c->timestamp,
                           .len = c->sig_len,
                           .rate = rate(c),
                           .rssi = c->rssi,
                           .channel = c->channel};
    ewids_frame_t f;
    if (ewids_parse(&rx, packet->payload, c->sig_len - 4U, &f)) { /* the last four bytes are the FCS */
        atomic_fetch_add_explicit(&received, 1, memory_order_relaxed);
        if (keep_all ? f.ta != 0 : ewids_belongs(&kept, &f)) {
            ewids_queue_push(frames, &f);
        }
    }
    atomic_fetch_add_explicit(&cycles, esp_cpu_get_cycle_count() - start, memory_order_relaxed);
}

void ewids_sniffer_start(ewids_queue_t *queue) {
    frames = queue;
    wifi_init_config_t config = WIFI_INIT_CONFIG_DEFAULT();
    config.nvs_enable = 0;
    const wifi_promiscuous_filter_t types = {.filter_mask = WIFI_PROMIS_FILTER_MASK_MGMT |
                                                            WIFI_PROMIS_FILTER_MASK_CTRL |
                                                            WIFI_PROMIS_FILTER_MASK_DATA};
    const wifi_promiscuous_filter_t control = {.filter_mask = WIFI_PROMIS_CTRL_FILTER_MASK_ALL};
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ESP_ERROR_CHECK(esp_wifi_init(&config));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_NULL)); /* neither station nor access point */
    ESP_ERROR_CHECK(esp_wifi_start());
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_filter(&types));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_ctrl_filter(&control));
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous_rx_cb(on_frame));
}

unsigned ewids_sniffer_scan(ewids_access_point_t *list, unsigned room) {
    /* 250 ms per channel hold at least two beacons, so a weak network is seldom missed. The whole scan must
     * stay below the watchdog period. A passive scan sends no probe requests. */
    const wifi_scan_config_t passive = {.scan_type = WIFI_SCAN_TYPE_PASSIVE, .scan_time.passive = 250};
    uint16_t n = 0;
    wifi_ap_record_t *records = NULL;
    bool ok = esp_wifi_set_promiscuous(false) == ESP_OK && esp_wifi_set_mode(WIFI_MODE_STA) == ESP_OK &&
              esp_wifi_scan_start(&passive, true) == ESP_OK && esp_wifi_scan_get_ap_num(&n) == ESP_OK && n;
    ok = ok && (records = malloc(n * sizeof(*records))) &&
         esp_wifi_scan_get_ap_records(&n, records) == ESP_OK;
    if (!ok) {
        esp_wifi_clear_ap_list();
    }
    esp_wifi_set_mode(WIFI_MODE_NULL);
    unsigned count = 0;
    for (unsigned i = 0; ok && i < n && count < room; ++i) {
        const wifi_ap_record_t *r = &records[i];
        const size_t length = strlen((const char *)r->ssid);
        if (!length) {
            continue;
        }
        ewids_access_point_t *ap = &list[count++];
        *ap = (ewids_access_point_t){.network = {ewids_hash(r->bssid, 6), ewids_hash(r->ssid, length)},
                                     .channel = r->primary,
                                     .security = (uint8_t)r->authmode,
                                     .rssi = r->rssi};
        for (size_t k = 0; k < length; ++k) {
            ap->name[k] = r->ssid[k] < 0x20 || r->ssid[k] == 0x7F ? '?' : (char)r->ssid[k];
        }
    }
    free(records);
    return count;
}

/* Switch the receiver on, on one channel. */
static void receive(uint8_t channel) {
    ESP_ERROR_CHECK(esp_wifi_set_promiscuous(true));
    ESP_ERROR_CHECK(esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE));
}

void ewids_sniffer_listen_all(uint8_t channel) {
    esp_wifi_set_promiscuous(false);
    keep_all = true;
    receive(channel);
}

void ewids_sniffer_listen(const ewids_network_t *network, uint8_t channel) {
    esp_wifi_set_promiscuous(false);
    kept = *network;
    keep_all = false;
    receive(channel);
}

void ewids_sniffer_tune(uint8_t channel) { esp_wifi_set_channel(channel, WIFI_SECOND_CHAN_NONE); }

uint32_t ewids_sniffer_take_cycles(void) { return atomic_exchange(&cycles, 0); }

uint32_t ewids_sniffer_take_received(void) { return atomic_exchange(&received, 0); }
