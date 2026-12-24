/* The sums and features of hand-made windows, visits to other channels, and the frame queue. */
#include "ewids_features.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

enum { BEACON = 0x08, DEAUTH = 0x0C, ACTION = 0x0D, QOS_DATA = 0x28, QOS_NULL = 0x2C };
enum { AP = 11, STATION = 22, SSID = 33 };

static ewids_channel_t channel;
static ewids_window_t window;
static const ewids_sums_t *const sums = &window.sums;

static ewids_frame_t frame(uint8_t kind, uint32_t ta, uint64_t t_us) {
    return (ewids_frame_t){.kind = kind,
                           .ta = ta,
                           .bssid = AP,
                           .t_us = t_us,
                           .mac_us = (uint32_t)t_us,
                           .seq = -1,
                           .rssi = -50,
                           .len = 100,
                           .rate = 60,
                           .channel = 1};
}

static ewids_frame_t beacon(uint64_t t_us, int16_t seq, uint64_t tsf_us) {
    ewids_frame_t f = frame(BEACON, AP, t_us);
    f.seq = seq;
    f.tsf_us = tsf_us;
    f.ssid = SSID;
    f.ie_len = 200;
    f.flags = EWIDS_ELEMENTS | EWIDS_PMF;
    return f;
}

static void add(ewids_frame_t f, bool learn) { ewids_window_add(&window, &channel, &f, learn); }

static void begin(uint64_t start_us) { ewids_window_begin(&window, start_us); }

static bool end(void) { return ewids_window_end(&window, &channel); }

static void test_clock_and_sequence(void) {
    ewids_channel_init(&channel);
    const uint64_t offset = 5000000;
    begin(0);
    add(beacon(20000, 1, offset + 20000), true);
    add(beacon(122400, 2, offset + 122400), true);
    assert(end() && sums->clock < 0.01f && sums->gaps == 0);
    /* The reference is kept from one window to the next. */
    begin(250000);
    add(beacon(327200, 4, offset + 327200), false);
    assert(end() && sums->clock < 0.01f && sums->gaps == 0);
    /* A second transmitter that copies the address but not the clock or the counter. */
    begin(500000);
    add(beacon(532000, 6, offset + 532000), false);
    add(beacon(540000, 900, 90000), false);
    assert(end() && sums->clock > 5 && sums->checked == 2 && sums->gaps == 1);
}

static void test_new_visit(void) {
    ewids_channel_init(&channel);
    begin(0);
    add(beacon(0, 1, 1000), false);
    end();
    ewids_channel_visit(&channel);
    /* The radio was away. A large step of the counter and of the clock says nothing. */
    begin(3000000);
    add(beacon(3000000, 2000, 900000000), false);
    assert(end() && sums->checked == 0 && sums->clock == 0);
}

static void test_beacon_content(void) {
    ewids_channel_init(&channel);
    begin(0);
    add(beacon(0, 1, 0), true);
    end();
    begin(250000);
    ewids_frame_t twin = beacon(260000, 2, 0);
    twin.bssid = twin.ta = 77; /* same SSID, other address, shorter elements, no PMF */
    twin.ie_len = 100;
    twin.flags = EWIDS_ELEMENTS;
    add(twin, false);
    assert(end() && fabsf(sums->stranger - 2.5f) < 1e-6f);
    assert(channel.known.count == 1); /* nothing is learned while monitoring */
    begin(500000);
    twin = beacon(510000, 3, 0);
    twin.bssid = twin.ta = 78; /* everything copied except the address */
    add(twin, false);
    assert(end() && sums->stranger == 1.0f);
}

/* A copy of the network on another channel is heard only during a visit, but counts until
 * three more visits heard nothing. */
static void test_other_channel(void) {
    ewids_channel_init(&channel);
    begin(0);
    add(beacon(0, 1, 0), true);
    end();
    ewids_frame_t own = beacon(300000, 2, 0), copy = beacon(300000, 2, 0);
    own.home = copy.home = 1;
    own.channel = 2;
    ewids_elsewhere(&channel, &own, AP, 1, false); /* our own signal reaches the neighbouring channels */
    begin(500000);
    add(beacon(510000, 5, 510000), false);
    assert(end() && sums->stranger == 0);
    own.home = 3; /* our address in use on another channel, heard next to it */
    ewids_elsewhere(&channel, &own, AP, 1, false);
    assert(channel.elsewhere == 1.0f && channel.elsewhere_until_us > own.t_us);
    channel.elsewhere_until_us = 0;
    copy.bssid = copy.ta = 77;
    ewids_elsewhere(&channel, &copy, AP, 1, false);
    begin(750000);
    add(beacon(760000, 7, 760000), false);
    assert(end() && sums->stranger == 1.0f);
    begin(copy.t_us + EWIDS_ELSEWHERE_US);
    add(beacon(window.start_us, 8, window.start_us), false);
    assert(end() && sums->stranger == 0);
    ewids_elsewhere(&channel, &copy, AP, 1,
                    true); /* a second access point of our own, heard while learning */
    assert(channel.known.count == 2);
    channel.elsewhere_until_us = 0;
    ewids_elsewhere(&channel, &copy, AP, 1, false);
    assert(channel.elsewhere_until_us == 0);
}

static void test_one_network(void) {
    const ewids_network_t home = {.bssid = AP, .ssid = SSID};
    ewids_frame_t f = beacon(0, 1, 0);
    assert(ewids_belongs(&home, &f));
    f.bssid = f.ta = 77; /* our name under another address */
    assert(ewids_belongs(&home, &f));
    f.ssid = 99; /* a neighbour */
    assert(!ewids_belongs(&home, &f));
    f.ssid = 0; /* no name */
    assert(!ewids_belongs(&home, &f));
    f = frame(QOS_DATA, STATION, 0); /* a station of our access point */
    assert(ewids_belongs(&home, &f));
    f = frame(0x1B, AP, 0); /* RTS sent by our access point, no BSSID field */
    f.bssid = 0;
    assert(ewids_belongs(&home, &f));
    f.ta = 0; /* an acknowledgement names no sender */
    assert(!ewids_belongs(&home, &f));
}

static void test_features(void) {
    static const ewids_usual_t none = {
        .kinds = {[EWIDS_CONNECTION - 1] = 1.0f}}; /* deauthentication only */
    float x[EWIDS_DIM];
    ewids_channel_init(&channel);
    begin(0);
    ewids_frame_t f = frame(DEAUTH, AP, 1000);
    f.flags = EWIDS_BROADCAST;
    add(f, false);
    f.flags |= EWIDS_RETRY;
    add(f, false);
    f = frame(QOS_DATA, STATION, 2000);
    f.flags = EWIDS_PROTECTED;
    f.nav = 500;
    add(f, false);
    f.flags = 0;
    add(f, false);
    assert(end() && sums->data == 2 && sums->open == 1 && sums->retries == 1 && sums->farewell_all == 2);
    ewids_features(sums, &none, x);
    assert(x[0] == 8.0f);                                  /* two frames in 0.25 s */
    assert(fabsf(x[3] - (1.0f / 10 + 2.0f / 10)) < 1e-6f); /* eight imaginary frames join each ratio */
    assert(fabsf(x[12] - 1000.0f / 250000) < 1e-7f);       /* NAV */
    assert(fabsf(x[13] - 4 * (20 + 800.0f / 6) / 250000) < 1e-6f); /* airtime */
    assert(fabsf(x[14] - 1.0f / 10) < 1e-6f); /* one of two connection frames came again */
    assert(x[2] < 1e-6f);                     /* the usual mix of connection frames */
    begin(250000);
    assert(!end()); /* an empty window has no features */
}

/* One odd frame must weigh little in a thin window and fully in a busy one. */
static void test_steady_ratios(void) {
    static ewids_sums_t rows[3];
    static const bool used[3] = {true, true, false};
    ewids_usual_t usual;
    float x[EWIDS_DIM];
    rows[0].kinds[BEACON] = rows[1].kinds[BEACON] = 50;
    rows[0].retries = 10;
    rows[2].retries = 1000; /* not used */
    ewids_learn_usual(rows, used, 3, &usual);
    assert(fabsf(usual.retries - 0.1f) < 1e-6f);
    rows[2] = (ewids_sums_t){.kinds = {[BEACON] = 1}, .retries = 1};
    ewids_features(&rows[2], &usual, x);
    assert(fabsf(x[14] - 0.2f) < 1e-6f); /* (1 + 8 * 0.1) / 9 instead of 1 */
    rows[2] = (ewids_sums_t){.kinds = {[BEACON] = 792}, .retries = 792};
    ewids_features(&rows[2], &usual, x);
    assert(x[14] > 0.99f);
}

/* Nobody used the network while the device learned. Using it afterwards must not look like an attack. */
static void test_use_of_the_network(void) {
    static const bool used[1] = {true};
    ewids_usual_t usual;
    float quiet[EWIDS_DIM], busy[EWIDS_DIM];
    ewids_channel_init(&channel);
    begin(0);
    add(beacon(0, 1, 0), true);
    add(beacon(102400, 2, 102400), true);
    assert(end());
    ewids_learn_usual(sums, used, 1, &usual);
    ewids_features(sums, &usual, quiet);
    begin(250000);
    add(beacon(256000, 3, 256000), false);
    add(beacon(358400, 4, 358400), false);
    for (uint32_t i = 0; i < 100; ++i) {
        ewids_frame_t f = frame(QOS_DATA, STATION, 260000 + i * 2000);
        f.flags = EWIDS_PROTECTED | EWIDS_RETRY;
        add(f, false);
        add(frame(QOS_NULL, STATION, 261000 + i * 2000), false); /* never encrypted, it has no content */
        f = frame(ACTION, STATION, 261500 + i * 2000);           /* prepares a transfer of data */
        f.flags = EWIDS_RETRY;
        f.seq = (int16_t)(i * 40);
        add(f, false);
    }
    assert(end() && sums->data == 100 && sums->open == 0 && sums->retries == 0);
    ewids_features(sums, &usual, busy);
    static const int steady[] = {1, 2, 3, 4, 14}; /* F2, F3, F4, F5 and F15 */
    for (unsigned i = 0; i < sizeof(steady) / sizeof(steady[0]); ++i) {
        assert(fabsf(busy[steady[i]] - quiet[steady[i]]) < 1e-6f);
    }
}

static void test_table_replacement(void) {
    ewids_channel_init(&channel);
    begin(0);
    for (uint32_t i = 1; i <= 1000; ++i) {
        add(frame(QOS_DATA, i * EWIDS_TX_SETS, i), false); /* all in one set of the table */
    }
    assert(end());
    assert(window.ta.count == EWIDS_UNIQUE_MAX);
    assert(fabsf(sums->addresses - (log1pf(384) + 0.5f * log1pf(1))) < 1e-5f);
}

static void test_queue(void) {
    static ewids_queue_t q;
    const ewids_frame_t f = frame(BEACON, AP, 1);
    for (unsigned i = 0; i < EWIDS_QUEUE_FRAMES; ++i) {
        assert(ewids_queue_push(&q, &f));
    }
    assert(!ewids_queue_push(&q, &f) && q.dropped == 1);
    for (unsigned i = 0; i < EWIDS_QUEUE_FRAMES; ++i) {
        assert(ewids_queue_peek(&q));
        ewids_queue_pop(&q);
    }
    assert(!ewids_queue_peek(&q));
}

int main(void) {
    test_clock_and_sequence();
    test_new_visit();
    test_beacon_content();
    test_other_channel();
    test_one_network();
    test_features();
    test_steady_ratios();
    test_use_of_the_network();
    test_table_replacement();
    test_queue();
    puts("[FEATURES] PASS");
    return 0;
}
