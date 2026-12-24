/* The Wi-Fi receiver. The board only listens. It never sends a frame and never joins a network. */
#pragma once

#include "ewids_frame.h"

#define EWIDS_CHANNELS 13U /* of the 2.4 GHz band */

typedef struct {
    ewids_network_t network;
    char name[33]; /* control characters replaced, so that a name cannot forge a line on the console */
    uint8_t channel;
    uint8_t security; /* wifi_auth_mode_t */
    int8_t rssi;
} ewids_access_point_t;

/* Start the radio. It only receives: scans are passive and the board never joins a network. */
void ewids_sniffer_start(ewids_queue_t *queue);

/* Listen on every channel, about three and a half seconds in all, and list the access points heard. Hidden
 * networks are left out. Returns their number. Call ewids_sniffer_listen to go on. */
unsigned ewids_sniffer_scan(ewids_access_point_t *list, unsigned room);

/* Stay on one channel and queue the frames of one network. */
void ewids_sniffer_listen(const ewids_network_t *network, uint8_t channel);

/* Move to another channel and go on queueing the frames of the same network. */
void ewids_sniffer_tune(uint8_t channel);

/* Stay on one channel and queue every frame that names its sender, of all networks. For recordings only. */
void ewids_sniffer_listen_all(uint8_t channel);

/* CPU cycles spent on received frames, and number of frames of all networks, since the previous call. */
uint32_t ewids_sniffer_take_cycles(void);
uint32_t ewids_sniffer_take_received(void);
