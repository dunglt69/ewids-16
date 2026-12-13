#ifndef EWIDS_WIFI_SNIFFER_H
#define EWIDS_WIFI_SNIFFER_H

#include <stdint.h>
#include "esp_err.h"
#include "ewids_engine.h"

void ewids_sniffer_start(ewids_ringbuf_t* rb, uint8_t initial_channel);
esp_err_t ewids_sniffer_set_channel(uint8_t channel);
uint8_t ewids_sniffer_next_hop_channel(uint8_t* slot_idx);

#endif /* EWIDS_WIFI_SNIFFER_H */
