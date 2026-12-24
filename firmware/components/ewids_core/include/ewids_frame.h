/* Received frames, reduced to what the 16 features need. */
#pragma once

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define EWIDS_QUEUE_FRAMES 512U /* power of two */

enum {
    EWIDS_RETRY = 1 << 0,
    EWIDS_POWER_SAVE = 1 << 1,
    EWIDS_PROTECTED = 1 << 2,
    EWIDS_BROADCAST = 1 << 3,
    EWIDS_PMF = 1 << 4,      /* RSN capabilities advertise management frame protection */
    EWIDS_ELEMENTS = 1 << 5, /* the element list was read to its end */
};

/* Addresses and SSIDs are kept only as 32-bit FNV-1a hashes. A zero hash means "absent".
 * `python/ewids/features.py` uses the same 48-byte layout. */
typedef struct {
    uint64_t t_us;   /* system clock, selects the window and the 10 ms bin */
    uint64_t tsf_us; /* timestamp field of beacons and probe responses */
    uint32_t mac_us; /* receiver clock at reception, wraps after 71 minutes */
    uint32_t ta;
    uint32_t bssid;
    uint32_t ssid;
    uint16_t len;  /* bytes on air, FCS included */
    uint16_t rate; /* 100 kbit/s */
    uint16_t nav;
    uint16_t ie_len; /* sum of the element lengths */
    int16_t seq;     /* -1 when the frame has none */
    int8_t rssi;
    uint8_t kind; /* type << 4 | subtype */
    uint8_t flags;
    uint8_t eapol;   /* 0 none, 1 to 4 handshake message, 5 other */
    uint8_t channel; /* on which it was received */
    uint8_t home;    /* channel that a beacon announces, zero when it does not say */
} ewids_frame_t;

_Static_assert(sizeof(ewids_frame_t) == 48, "the Python reader depends on this layout");

typedef struct {
    uint64_t t_us;
    uint32_t mac_us;
    uint16_t len;
    uint16_t rate;
    int8_t rssi;
    uint8_t channel;
} ewids_rx_t;

/* The network that the device protects. A frame belongs to it when it carries the address or the name of
 * its access point. All other traffic on the channel is dropped before any feature is computed. */
typedef struct {
    uint32_t bssid;
    uint32_t ssid;
} ewids_network_t;

static inline bool ewids_belongs(const ewids_network_t *net, const ewids_frame_t *f) {
    return f->bssid == net->bssid || f->ta == net->bssid || (f->ssid && f->ssid == net->ssid);
}

/* 32-bit FNV-1a of an address or a name. Never zero. */
uint32_t ewids_hash(const uint8_t *bytes, size_t n);

/* Read the MAC header, and the elements of management frames. `size` excludes the FCS.
 * Returns false for frames that are damaged, truncated or of an unknown type. */
bool ewids_parse(const ewids_rx_t *rx, const uint8_t *mac, size_t size, ewids_frame_t *out);

/* Queue between the Wi-Fi task and the monitor task. One producer, one consumer. */
typedef struct {
    _Atomic uint32_t head;
    _Atomic uint32_t tail;
    _Atomic uint32_t dropped;
    ewids_frame_t slots[EWIDS_QUEUE_FRAMES];
} ewids_queue_t;

bool ewids_queue_push(ewids_queue_t *q, const ewids_frame_t *f);
/* The oldest frame, or NULL. It stays valid until ewids_queue_pop. */
const ewids_frame_t *ewids_queue_peek(ewids_queue_t *q);
void ewids_queue_pop(ewids_queue_t *q);
