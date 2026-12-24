/* From frames to the 16 features of one 250 ms window. `python/ewids/features.py` is the reference.
 *
 * Every received frame goes to ewids_window_add. At the end of the window ewids_window_end completes the
 * sums, and ewids_features turns them into 16 numbers with the help of what is usual in this network. */
#pragma once

#include "ewids_frame.h"

#define EWIDS_DIM 16
#define EWIDS_WINDOW_US 250000U
#define EWIDS_BIN_US 10000U /* frames are counted in steps of 10 ms for the signal processing */
#define EWIDS_BINS (EWIDS_WINDOW_US / EWIDS_BIN_US)
#define EWIDS_HISTORY 64   /* bins of the last 640 ms, one block of the Fourier and Haar transforms */
#define EWIDS_KINDS 48     /* management, control and data frames with 16 subtypes each */
#define EWIDS_CONNECTION 8 /* of them, beacons and the frames that start or end a connection */
#define EWIDS_TX_SETS 32U
#define EWIDS_TX_WAYS 4U
#define EWIDS_KNOWN_APS 16U
#define EWIDS_UNIQUE_SLOTS 512U
#define EWIDS_UNIQUE_MAX 384U
#define EWIDS_ELSEWHERE_US                                                                                 \
    2700000U /* a copy on another channel counts until three more visits heard nothing */

/* What one window contributes before anything is known about the network. */
typedef struct {
    uint16_t kinds[EWIDS_KINDS]; /* frames of every type and subtype */
    uint16_t data;               /* data frames with content, without handshake messages */
    uint16_t open;               /* of these, not encrypted */
    uint16_t checked;            /* sequence numbers that could be compared with the one before */
    uint16_t gaps;               /* of these, jumps */
    uint16_t retries;            /* beacons and connection frames that were sent again */
    uint16_t farewell_all;       /* deauthentication or disassociation sent to everybody */
    uint16_t message1;           /* first message of the handshake, from the access point */
    uint16_t message2;           /* second message, the answer of the station */
    float beacons;               /* beacons and probe responses in the last 640 ms */
    float packets;               /* all frames in the last 640 ms */
    float stranger;              /* F6 */
    float clock;                 /* F7 */
    float addresses;             /* F8 */
    float level;                 /* F9 */
    float comb;                  /* F10 before it is steadied */
    float haar;                  /* F11 before it is steadied */
    float flatness;              /* F12 before it is steadied */
    float nav;                   /* F13 */
    float airtime;               /* F14 */
} ewids_sums_t;

/* Habits of the protected network, learned: the mix of its connection frames and the usual value of six
 * ratios. */
typedef struct {
    float kinds[EWIDS_CONNECTION];
    float open;
    float gaps;
    float retries;
    float comb;
    float haar;
    float flatness;
} ewids_usual_t;

/* An access point that carries the name of the network. */
typedef struct {
    uint32_t bssid;
    uint32_t ssid;
    uint16_t ie_len; /* length of the elements in its beacons */
    int16_t pmf;     /* beacons with PMF minus beacons without */
} ewids_known_ap_t;

typedef struct {
    ewids_known_ap_t ap[EWIDS_KNOWN_APS];
    uint32_t count;
} ewids_known_t;

/* What is remembered about one sender. */
typedef struct {
    uint64_t tsf_us;
    uint32_t id; /* hash of the address, zero for a free entry */
    uint32_t used;
    uint32_t visit;
    uint32_t rx_us;
    float fast;
    float slow;
    int16_t seq;
    int8_t rssi[2];
    bool has_rssi;
} ewids_transmitter_t;

/* State kept from one window to the next. */
typedef struct {
    ewids_known_t known; /* written only while learning */
    ewids_transmitter_t tx[EWIDS_TX_SETS][EWIDS_TX_WAYS];
    float packets[EWIDS_HISTORY];
    float beacons[EWIDS_HISTORY];
    uint64_t elsewhere_until_us;
    float elsewhere;           /* F6 of an unknown access point heard on another channel */
    uint8_t elsewhere_channel; /* where a copy was heard, visited until it is gone */
    uint32_t visit;
    uint32_t clock;
    bool new_visit;
} ewids_channel_t;

/* A set of address hashes, to count distinct ones. */
typedef struct {
    uint32_t slot[EWIDS_UNIQUE_SLOTS];
    uint32_t count;
} ewids_unique_t;

/* The window that is being filled. */
typedef struct {
    uint64_t start_us;
    uint32_t frames;
    uint32_t nav_us;
    float airtime_us;
    uint16_t packet_bins[EWIDS_BINS];
    uint16_t beacon_bins[EWIDS_BINS];
    ewids_unique_t ta;
    ewids_unique_t bssid;
    ewids_unique_t ssid;
    ewids_sums_t sums;
} ewids_window_t;

void ewids_channel_init(ewids_channel_t *c);
/* Call after a long gap in the reception. Counters, clocks and rhythms are compared again from here on. */
void ewids_channel_visit(ewids_channel_t *c);

void ewids_window_begin(ewids_window_t *w, uint64_t start_us);
/* `learn` also stores new access points and follows the content of their beacons. */
void ewids_window_add(ewids_window_t *w, ewids_channel_t *c, const ewids_frame_t *f, bool learn);
/* Completes w->sums. Returns false for a window without frames. */
bool ewids_window_end(ewids_window_t *w, ewids_channel_t *c);
/* A frame of the network received during a short visit to another channel. An unknown access point under
 * our name is a copy. So is our own address when its beacons announce another channel than `own_channel`.
 */
void ewids_elsewhere(ewids_channel_t *c, const ewids_frame_t *f, uint32_t own, uint8_t own_channel,
                     bool learn);

/* Learn the habits from the rows with a true flag in `used`. */
void ewids_learn_usual(const ewids_sums_t *rows, const bool *used, int n, ewids_usual_t *u);
void ewids_features(const ewids_sums_t *s, const ewids_usual_t *u, float x[EWIDS_DIM]);

/* Short capital name for the display and the log, at most 17 characters. */
const char *ewids_feature_name(int index);
