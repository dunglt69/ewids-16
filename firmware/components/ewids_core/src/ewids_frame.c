/* Reading a Wi-Fi frame. The radio delivers raw bytes. This file finds the few fields that the features
 * need and packs them into a record of 48 bytes. It also holds the queue between the receiver and the
 * monitor. */
#include "ewids_frame.h"
#include <string.h>

enum { MANAGEMENT, CONTROL, DATA, EXTENSION };
enum { ASSOC_REQUEST = 0, REASSOC_REQUEST = 2, PROBE_REQUEST = 4, PROBE_RESPONSE = 5, BEACON = 8 };
enum { WRAPPER = 7, CTS = 12, ACK = 13 }; /* control frames without a transmitter address */

uint32_t ewids_hash(const uint8_t *p, size_t n) {
    uint32_t h = 2166136261U;
    while (n--) {
        h = (h ^ *p++) * 16777619U;
    }
    return h ? h : 1;
}

/* Two bytes, low byte first, as everywhere in IEEE 802.11. */
static uint16_t u16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }

/* Does the RSN element of a beacon announce protected management frames? Its parts are version, group
 * cipher, pairwise list, AKM list and capabilities. */
static bool has_pmf(const uint8_t *p, size_t n) {
    size_t pos = 6;
    for (int list = 0; list < 2; ++list) {
        if (pos + 2 > n) {
            return false;
        }
        pos += 2U + 4U * u16(p + pos);
    }
    return pos + 2 <= n && (u16(p + pos) & 0x80);
}

/* Walk through the list of elements at the end of a management frame: find the network name, the channel
 * and the PMF bit, and add up the lengths. A copy of a network seldom has exactly the same list. */
static void parse_elements(const uint8_t *p, size_t n, bool beacon, ewids_frame_t *f) {
    size_t pos = 0, total = 0;
    while (pos + 2 <= n && pos + 2 + p[pos + 1] <= n) {
        const uint8_t id = p[pos], len = p[pos + 1], *body = p + pos + 2;
        if (id == 0 && len && len <= 32 && !f->ssid) {
            for (unsigned i = 0; i < len; ++i) {
                if (body[i]) { /* a hidden SSID may be sent as zero bytes */
                    f->ssid = ewids_hash(body, len);
                    break;
                }
            }
        } else if (id == 3 && beacon && len == 1) {
            f->home = body[0];
        } else if (id == 48 && beacon && has_pmf(body, len)) {
            f->flags |= EWIDS_PMF;
        }
        total += len;
        pos += 2U + len;
    }
    if (beacon && total && pos == n) {
        f->ie_len = (uint16_t)total;
        f->flags |= EWIDS_ELEMENTS;
    }
}

/* Which message of the four-way handshake is this data frame? The bytes are the LLC/SNAP header, the EAPOL
 * header and the key information field. Returns 0 for other data and 5 for other EAPOL messages. */
static uint8_t eapol_message(const uint8_t *p, size_t n) {
    static const uint8_t snap[] = {0xAA, 0xAA, 0x03, 0x00, 0x00, 0x00, 0x88, 0x8E};
    if (n < sizeof(snap) || memcmp(p, snap, sizeof(snap))) {
        return 0;
    }
    if (n < 15 || p[9] != 3) {
        return 5;
    }
    const uint16_t info = (uint16_t)(p[13] << 8 | p[14]);
    if (info & 0x80) { /* sent by the access point */
        return info & 0x100 ? 3 : 1;
    }
    return info & 0x200 ? 4 : 2; /* only message 4 is marked secure */
}

bool ewids_parse(const ewids_rx_t *rx, const uint8_t *mac, size_t size, ewids_frame_t *out) {
    if (size < 10 || (mac[0] & 3)) {
        return false;
    }
    const uint8_t type = mac[0] >> 2 & 3, subtype = mac[0] >> 4, control = mac[1];
    if (type == EXTENSION) {
        return false;
    }
    ewids_frame_t f = {
        .t_us = rx->t_us,
        .mac_us = rx->mac_us,
        .len = rx->len,
        .rate = rx->rate ? rx->rate : 10,
        .rssi = rx->rssi,
        .channel = rx->channel,
        .kind = (uint8_t)(type << 4 | subtype),
        .seq = -1,
        .flags = (uint8_t)((control & 0x08 ? EWIDS_RETRY : 0) | (control & 0x10 ? EWIDS_POWER_SAVE : 0) |
                           (control & 0x40 ? EWIDS_PROTECTED : 0)),
    };
    const uint16_t duration = u16(mac + 2);
    f.nav = duration & 0x8000 ? 0 : duration;
    static const uint8_t broadcast[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
    if (!memcmp(mac + 4, broadcast, 6)) {
        f.flags |= EWIDS_BROADCAST;
    }

    /* Control frames are short and carry at most the address of the sender. */
    if (type == CONTROL) {
        if (size >= 16 && subtype != WRAPPER && subtype != CTS && subtype != ACK) {
            f.ta = ewids_hash(mac + 10, 6);
        }
        *out = f;
        return true;
    }

    /* Management and data frames: addresses and sequence number. The two DS bits tell which address is the
     * BSSID. */
    const bool to_ds = type == DATA && (control & 1), from_ds = type == DATA && (control & 2);
    size_t header = 24;
    if (type == DATA) {
        header += (to_ds && from_ds ? 6U : 0U) + (subtype & 8 ? 2U : 0U);
    }
    if ((control & 0x80) && (type == MANAGEMENT || (subtype & 8))) {
        header += 4; /* HT control */
    }
    if (size < header) {
        return false;
    }
    f.ta = ewids_hash(mac + 10, 6);
    if (!(to_ds && from_ds)) { /* four-address frames carry no BSSID */
        f.bssid = ewids_hash(mac + (to_ds ? 4 : from_ds ? 10 : 16), 6);
    }
    f.seq = (int16_t)(u16(mac + 22) >> 4);

    /* The body can be read only when it is not encrypted. */
    const uint8_t *body = mac + header;
    const size_t room = size - header;
    if (f.flags & EWIDS_PROTECTED) {
        *out = f;
        return true;
    }
    if (type == DATA) {
        f.eapol = subtype & 4 ? 0 : eapol_message(body, room);
    } else {
        const bool beacon = subtype == BEACON || subtype == PROBE_RESPONSE;
        const size_t fixed = beacon                       ? 12
                             : subtype == ASSOC_REQUEST   ? 4
                             : subtype == REASSOC_REQUEST ? 10
                             : subtype == PROBE_REQUEST   ? 0
                                                          : SIZE_MAX;
        if (fixed <= room) {
            if (beacon) {
                for (int i = 7; i >= 0; --i) {
                    f.tsf_us = f.tsf_us << 8 | body[i];
                }
            }
            parse_elements(body + fixed, room - fixed, beacon, &f);
        }
    }
    *out = f;
    return true;
}

bool ewids_queue_push(ewids_queue_t *q, const ewids_frame_t *f) {
    const uint32_t head = atomic_load_explicit(&q->head, memory_order_relaxed);
    if (head - atomic_load_explicit(&q->tail, memory_order_acquire) == EWIDS_QUEUE_FRAMES) {
        atomic_fetch_add_explicit(&q->dropped, 1, memory_order_relaxed);
        return false;
    }
    q->slots[head % EWIDS_QUEUE_FRAMES] = *f;
    atomic_store_explicit(&q->head, head + 1, memory_order_release);
    return true;
}

const ewids_frame_t *ewids_queue_peek(ewids_queue_t *q) {
    const uint32_t tail = atomic_load_explicit(&q->tail, memory_order_relaxed);
    return tail == atomic_load_explicit(&q->head, memory_order_acquire)
               ? NULL
               : &q->slots[tail % EWIDS_QUEUE_FRAMES];
}

void ewids_queue_pop(ewids_queue_t *q) {
    const uint32_t tail = atomic_load_explicit(&q->tail, memory_order_relaxed);
    atomic_store_explicit(&q->tail, tail + 1, memory_order_release);
}
