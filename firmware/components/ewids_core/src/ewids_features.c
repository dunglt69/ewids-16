/* Feature extraction. See ewids_features.h for the order of the calls. */
#include "ewids_features.h"
#include "ewids_dsp.h"
#include <math.h>
#include <string.h>

#define PULL 8.0f /* imaginary frames of usual traffic added to every ratio */

enum { ASSOC_REQUEST = 0x00, REASSOC_REQUEST = 0x02, PROBE_RESPONSE = 0x05 };
enum { BEACON = 0x08, DISASSOC = 0x0A, DEAUTH = 0x0C, FIRST_CONTROL = 0x10, FIRST_DATA = 0x20 };
#define NO_CONTENT 0x04 /* this bit of the subtype marks a data frame without content (Null frame) */

/* One bit for every subtype of the beacons and of the frames that start or end a connection: association
 * and reassociation with their answers (0 to 3), beacon (8), disassociation (10), authentication (11) and
 * deauthentication (12). The attacks need them, the everyday use of a network hardly does. */
#define CONNECTION 0x1D0FU
static bool connects(unsigned kind) { return kind < FIRST_CONTROL && (CONNECTION >> kind & 1U); }

void ewids_channel_init(ewids_channel_t *c) {
    memset(c, 0, sizeof(*c));
    c->new_visit = true;
}

void ewids_channel_visit(ewids_channel_t *c) {
    ++c->visit;
    c->new_visit = true;
}

/* Find a sender in the set-associative table. In a full set the one that has been silent longest makes
 * room. */
static ewids_transmitter_t *find_transmitter(ewids_channel_t *c, uint32_t id) {
    ewids_transmitter_t *set = c->tx[id % EWIDS_TX_SETS], *t = set;
    for (unsigned i = 0; i < EWIDS_TX_WAYS; ++i) {
        if (set[i].id == id) {
            t = &set[i];
            break;
        }
        if (set[i].used < t->used) {
            t = &set[i];
        }
    }
    const bool found = t->id == id;
    if (!found) {
        *t = (ewids_transmitter_t){.id = id};
    }
    if (!found || t->visit != c->visit) {
        t->visit = c->visit;
        t->seq = -1;
        t->tsf_us = 0;
    }
    t->used = ++c->clock;
    return t;
}

/* Count an address or a name that has not appeared in this window yet. */
static void count_unique(ewids_unique_t *u, uint32_t id) {
    if (!id || u->count == EWIDS_UNIQUE_MAX) {
        return;
    }
    uint32_t i = id % EWIDS_UNIQUE_SLOTS;
    while (u->slot[i] && u->slot[i] != id) {
        i = (i + 1) % EWIDS_UNIQUE_SLOTS;
    }
    if (!u->slot[i]) {
        u->slot[i] = id;
        ++u->count;
    }
}

/* F5: a sender numbers its frames one after the other. A second sender with the same address breaks the
 * row. */
static void check_sequence(ewids_sums_t *s, ewids_transmitter_t *t, const ewids_frame_t *f) {
    if (t->seq >= 0) {
        const unsigned step = (unsigned)(f->seq - t->seq) & 4095U;
        ++s->checked;
        s->gaps += (step == 0 && !(f->flags & EWIDS_RETRY)) || (step > 8 && step < 4090);
    }
    t->seq = f->seq;
}

/* F9: distance between the signal level now and its slow average, after a median of three. */
static void follow_level(ewids_sums_t *s, ewids_transmitter_t *t, int8_t rssi) {
    if (!t->has_rssi) {
        t->has_rssi = true;
        t->rssi[0] = t->rssi[1] = rssi;
        t->fast = t->slow = rssi;
    }
    const float middle = ewids_median3(t->rssi[0], t->rssi[1], rssi);
    t->rssi[0] = t->rssi[1];
    t->rssi[1] = rssi;
    t->fast = 0.2f * middle + 0.8f * t->fast;
    s->level = fmaxf(s->level, fmaxf(fabsf(middle - t->slow), fabsf(t->fast - t->slow)));
    t->slow = 0.02f * middle + 0.98f * t->slow;
}

/* F7: the clock in the beacons must run as fast as our own. A copy cannot keep both the time and the pace.
 */
static void check_clock(ewids_sums_t *s, ewids_transmitter_t *t, const ewids_frame_t *f) {
    if (!f->tsf_us) {
        return;
    }
    if (t->tsf_us) {
        const uint32_t elapsed = f->mac_us - t->rx_us;
        const int64_t step = (int64_t)(f->tsf_us - t->tsf_us);
        if (step < -500) {
            s->clock = fmaxf(s->clock, log10f(1.0f - (float)step));
        } else if (elapsed > 1000 && elapsed <= 1500000) {
            s->clock = fmaxf(s->clock, log10f(1.0f + fabsf((float)(step - elapsed)) * 0.01f));
        }
    }
    t->tsf_us = f->tsf_us;
    t->rx_us = f->mac_us;
}

static bool is_known(const ewids_known_t *known, uint32_t bssid) {
    for (uint32_t i = 0; i < known->count; ++i) {
        if (known->ap[i].bssid == bssid) {
            return true;
        }
    }
    return false;
}

/* F6: compare a beacon with the known access point of the same address. An unknown address under the name
 * of the network is a second access point that was not there while learning: one, plus its difference from
 * the known one. A lost PMF bit adds one more. */
static float compare_beacon(ewids_known_t *known, const ewids_frame_t *f, bool learn) {
    const bool pmf = f->flags & EWIDS_PMF;
    ewids_known_ap_t *own = NULL, *namesake = NULL;
    for (uint32_t i = 0; i < known->count && !own; ++i) {
        if (known->ap[i].bssid == f->bssid) {
            own = &known->ap[i];
        } else if (!namesake && f->ssid && known->ap[i].ssid == f->ssid) {
            namesake = &known->ap[i];
        }
    }
    float value = 0;
    const ewids_known_ap_t *like = own ? own : namesake;
    if (!own && learn && known->count < EWIDS_KNOWN_APS) {
        own = &known->ap[known->count++];
        *own = (ewids_known_ap_t){.bssid = f->bssid, .ssid = f->ssid, .ie_len = f->ie_len};
    } else if (like) {
        value = (own ? 0.0f : 1.0f) + (like->pmf > 0 && !pmf ? 1.0f : 0.0f) +
                fabsf((float)f->ie_len - like->ie_len) / fmaxf(like->ie_len, 20.0f);
    }
    if (learn && own) { /* one step towards the median */
        own->ie_len = (uint16_t)(own->ie_len + (f->ie_len > own->ie_len) - (f->ie_len < own->ie_len));
        if (pmf ? own->pmf < INT16_MAX : own->pmf > -INT16_MAX) {
            own->pmf = (int16_t)(own->pmf + (pmf ? 1 : -1));
        }
    }
    return value;
}

void ewids_elsewhere(ewids_channel_t *c, const ewids_frame_t *f, uint32_t own, uint8_t own_channel,
                     bool learn) {
    if (f->kind != BEACON || !(f->flags & EWIDS_ELEMENTS)) {
        return;
    }
    float value = 0;
    if (f->bssid ==
        own) { /* a strong signal also reaches the neighbouring channels, but it names its own */
        value = f->home && f->home != own_channel ? 1.0f : 0.0f;
    } else if (!is_known(&c->known, f->bssid)) {
        value = compare_beacon(&c->known, f, learn);
    }
    if (value > 0) {
        c->elsewhere = value;
        c->elsewhere_channel = f->channel;
        c->elsewhere_until_us = f->t_us + EWIDS_ELSEWHERE_US;
    }
}

void ewids_window_begin(ewids_window_t *w, uint64_t start_us) {
    memset(w, 0, sizeof(*w));
    w->start_us = start_us;
}

void ewids_window_add(ewids_window_t *w, ewids_channel_t *c, const ewids_frame_t *f, bool learn) {
    const uint8_t kind = f->kind;
    if (kind >= EWIDS_KINDS) {
        return;
    }
    ewids_sums_t *s = &w->sums;
    ++w->frames;
    ++s->kinds[kind];
    const uint64_t offset = f->t_us > w->start_us ? (f->t_us - w->start_us) / EWIDS_BIN_US : 0;
    const unsigned bin = offset < EWIDS_BINS ? (unsigned)offset : EWIDS_BINS - 1;
    ++w->packet_bins[bin];
    w->beacon_bins[bin] += kind == BEACON || kind == PROBE_RESPONSE;

    w->nav_us += f->nav;
    w->airtime_us += 20.0f + 80.0f * (float)f->len / (float)f->rate;
    s->retries += connects(kind) && (f->flags & EWIDS_RETRY);
    s->message1 += f->eapol == 1;
    s->message2 += f->eapol == 2;
    if (kind >= FIRST_DATA && !(kind & NO_CONTENT) && !f->eapol) {
        ++s->data;
        s->open += !(f->flags & EWIDS_PROTECTED);
    }
    if (kind == DEAUTH || kind == DISASSOC) {
        s->farewell_all += (f->flags & EWIDS_BROADCAST) != 0;
    }
    count_unique(&w->ta, f->ta);
    count_unique(&w->bssid, f->bssid);
    count_unique(&w->ssid, f->ssid);
    if (!f->ta) {
        return;
    }

    ewids_transmitter_t *t = find_transmitter(c, f->ta);
    if (kind >= FIRST_CONTROL) {
        return;
    }
    /* A station counts all its frames together, so its numbers also jump when it transfers data. */
    if (f->seq >= 0 && (f->ta == f->bssid || connects(kind))) {
        check_sequence(s, t, f);
    }
    if (f->ta == f->bssid) {
        follow_level(s, t, f->rssi);
    }
    if (kind == BEACON) {
        check_clock(s, t, f);
        if (f->flags & EWIDS_ELEMENTS) {
            s->stranger = fmaxf(s->stranger, compare_beacon(&c->known, f, learn));
        }
    }
}

/* Append the bins of the window. After a gap there is no past, so the mean of the window fills it. */
static float push_history(float history[EWIDS_HISTORY], const uint16_t bins[EWIDS_BINS], bool new_visit) {
    const int keep = EWIDS_HISTORY - EWIDS_BINS;
    memmove(history, history + EWIDS_BINS, (size_t)keep * sizeof(float));
    float sum = 0;
    for (unsigned i = 0; i < EWIDS_BINS; ++i) {
        history[keep + (int)i] = bins[i];
        sum += bins[i];
    }
    for (int i = 0; i < keep; ++i) {
        if (new_visit) {
            history[i] = sum / EWIDS_BINS;
        }
    }
    float total = 0;
    for (int i = 0; i < EWIDS_HISTORY; ++i) {
        total += history[i];
    }
    return total;
}

/* F10: share of the power at the rate of the beacons and its first two harmonics. */
static float comb_ratio(const float history[EWIDS_HISTORY]) {
    float power[EWIDS_HISTORY / 2], sum = 0;
    ewids_power_spectrum(history, power);
    for (int k = 0; k < EWIDS_HISTORY / 2; ++k) {
        sum += power[k];
    }
    /* Beacons come every 102.4 ms. Their rate and its first two harmonics fall on bins 6.25, 12.5
     * and 18.75. power[0] is bin 1. */
    const float comb = power[5] + power[6] + power[11] + power[12] + power[17] + power[18];
    return sum > 1e-9f ? comb / sum : 0.0f;
}

/* F12: geometric mean of the spectrum divided by its arithmetic mean. One for noise, near zero for a pure
 * tone. */
static float flatness(const float history[EWIDS_HISTORY]) {
    float power[EWIDS_HISTORY / 2], mean = 0, logs = 0;
    ewids_power_spectrum(history, power);
    for (int k = 0; k < EWIDS_HISTORY / 2; ++k) {
        mean += power[k] / (EWIDS_HISTORY / 2);
    }
    if (mean <= 1e-9f) {
        return 0.0f;
    }
    const float floor = 1e-6f * mean;
    for (int k = 0; k < EWIDS_HISTORY / 2; ++k) {
        logs += logf(power[k] + floor);
    }
    return expf(logs / (EWIDS_HISTORY / 2)) / (mean + floor);
}

bool ewids_window_end(ewids_window_t *w, ewids_channel_t *c) {
    ewids_sums_t *s = &w->sums;
    s->packets = push_history(c->packets, w->packet_bins, c->new_visit);
    s->beacons = push_history(c->beacons, w->beacon_bins, c->new_visit);
    c->new_visit = false;
    if (!w->frames) {
        return false;
    }
    s->comb = comb_ratio(c->beacons);
    s->haar = ewids_haar_ratio(c->packets);
    s->flatness = flatness(c->packets);
    s->nav = fminf(2.0f, (float)w->nav_us / EWIDS_WINDOW_US);
    s->airtime = fminf(2.0f, w->airtime_us / EWIDS_WINDOW_US);
    s->addresses = log1pf((float)w->ta.count) + 0.5f * log1pf((float)(w->bssid.count + w->ssid.count));
    if (w->start_us < c->elsewhere_until_us) {
        s->stranger = fmaxf(s->stranger, c->elsewhere);
    }
    return true;
}

/* Counts of the connection frames in the order of their subtypes. Returns the sum. */
static float connection_frames(const ewids_sums_t *s, float counts[EWIDS_CONNECTION]) {
    float sum = 0;
    for (unsigned kind = 0, i = 0; kind < FIRST_CONTROL; ++kind) {
        if (connects(kind)) {
            counts[i++] = s->kinds[kind];
            sum += s->kinds[kind];
        }
    }
    return sum;
}

void ewids_learn_usual(const ewids_sums_t *rows, const bool *used, int n, ewids_usual_t *u) {
    /* Parts and wholes of the six ratios. Every frame counts the same. */
    double part[6] = {0}, whole[6] = {0}, kinds[EWIDS_CONNECTION] = {0}, seen = 0;
    for (int i = 0; i < n; ++i) {
        const ewids_sums_t *s = &rows[i];
        if (!used[i]) {
            continue;
        }
        float counts[EWIDS_CONNECTION];
        const float connection = connection_frames(s, counts);
        for (int k = 0; k < EWIDS_CONNECTION; ++k) {
            kinds[k] += counts[k];
        }
        const double parts[6] = {s->open,
                                 s->gaps,
                                 s->retries,
                                 (double)s->comb * s->beacons,
                                 (double)s->haar * s->packets,
                                 (double)s->flatness * s->packets};
        const double wholes[6] = {s->data, s->checked, connection, s->beacons, s->packets, s->packets};
        for (int k = 0; k < 6; ++k) {
            part[k] += parts[k];
            whole[k] += wholes[k];
        }
    }
    for (int k = 0; k < EWIDS_CONNECTION; ++k) {
        kinds[k] += 0.1; /* a type that never came must not count as impossible */
        seen += kinds[k];
    }
    for (int k = 0; k < EWIDS_CONNECTION; ++k) {
        u->kinds[k] = (float)(kinds[k] / seen);
    }
    float *const values[6] = {&u->open, &u->gaps, &u->retries, &u->comb, &u->haar, &u->flatness};
    for (int k = 0; k < 6; ++k) {
        *values[k] = (float)(part[k] / fmax(1.0, whole[k]));
    }
}

/* A ratio of two frames says little: one retry is already 50%. The imaginary frames decide while a window
 * is nearly empty and vanish in a busy one. */
static float steady(float part, float whole, float usual) { return (part + PULL * usual) / (whole + PULL); }

/* F2: how evenly the types of connection frames are spread. Eight types give at most three bits. */
static float type_entropy(const float *counts, const float *usual, float sum) {
    float h = 0;
    for (int i = 0; i < EWIDS_CONNECTION; ++i) {
        const float p = steady(counts[i], sum, usual[i]);
        h -= p * log2f(p);
    }
    return h / 3.0f;
}

/* F3: Jensen-Shannon divergence between the mix of connection frames and the usual mix. */
static float type_divergence(const float *counts, const float *usual, float sum) {
    float divergence = 0;
    for (int i = 0; i < EWIDS_CONNECTION; ++i) {
        const float p = steady(counts[i], sum, usual[i]), q = usual[i], middle = 0.5f * (p + q);
        divergence += p * log2f(p / middle) + q * log2f(q / middle);
    }
    return fminf(1.0f, fmaxf(0.0f, 0.5f * divergence));
}

/* F2, F3 and F15 look at beacons and connection frames only. How much the owners use their network changes
 * from hour to hour and is no sign of an attack, so it must not move these features. */
void ewids_features(const ewids_sums_t *s, const ewids_usual_t *u, float x[EWIDS_DIM]) {
    float counts[EWIDS_CONNECTION];
    const float connection = connection_frames(s, counts);
    const float farewell = (float)(s->kinds[DEAUTH] + s->kinds[DISASSOC]);
    x[0] = farewell * (1e6f / EWIDS_WINDOW_US);
    x[1] = type_entropy(counts, u->kinds, connection);
    x[2] = type_divergence(counts, u->kinds, connection);
    x[3] = steady(s->open, s->data, u->open) + s->farewell_all / (farewell + PULL);
    x[4] = steady(s->gaps, s->checked, u->gaps);
    x[5] = s->stranger;
    x[6] = s->clock;
    x[7] = s->addresses;
    x[8] = s->level;
    x[9] = steady(s->comb * s->beacons, s->beacons, u->comb);
    x[10] = steady(s->haar * s->packets, s->packets, u->haar);
    x[11] = steady(s->flatness * s->packets, s->packets, u->flatness);
    x[12] = s->nav;
    x[13] = s->airtime;
    x[14] = steady(s->retries, connection, u->retries);
    x[15] = (float)(s->kinds[ASSOC_REQUEST] + s->kinds[REASSOC_REQUEST] + s->message1) /
            (float)(s->message2 + 1);
}

const char *ewids_feature_name(int index) {
    static const char *const names[EWIDS_DIM] = {
        "DEAUTH RATE",  "MANAGEMENT MIX", "FRAME TYPES", "OPEN FRAMES",   "SEQUENCE GAPS", "BEACON CONTENT",
        "AP CLOCK",     "ADDRESS COUNT",  "RSSI SHIFT",  "BEACON RHYTHM", "PACKET RHYTHM", "SPECTRUM",
        "NAV RESERVED", "AIRTIME",        "RETRIES",     "HANDSHAKES"};
    return index >= 0 && index < EWIDS_DIM ? names[index] : "UNKNOWN";
}
