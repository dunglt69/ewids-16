/* The frame parser on hand-written bytes: every header layout, the handshake, and damaged input. */
#include "ewids_frame.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

#define AP 0x02, 0, 0, 0, 0, 0x01
#define STATION 0x02, 0, 0, 0, 0, 0x02
#define PEER 0x02, 0, 0, 0, 0, 0x03
#define EVERYONE 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF
#define LLC_EAPOL 0xAA, 0xAA, 0x03, 0, 0, 0, 0x88, 0x8E

static ewids_frame_t f;

static bool parse(const uint8_t *mac, size_t n) {
    const ewids_rx_t rx = {.t_us = 7, .mac_us = 9, .len = 123, .rate = 0, .rssi = -61, .channel = 6};
    memset(&f, 0xEE, sizeof(f));
    return ewids_parse(&rx, mac, n, &f);
}

#define PARSE(...) parse((const uint8_t[]){__VA_ARGS__}, sizeof((const uint8_t[]){__VA_ARGS__}))

static uint32_t hash(const uint8_t *p, size_t n) {
    uint32_t h = 2166136261U;
    while (n--) {
        h = (h ^ *p++) * 16777619U;
    }
    return h;
}

static uint32_t address(uint8_t last) { return hash((const uint8_t[]){0x02, 0, 0, 0, 0, last}, 6); }

static const uint8_t beacon[] = {
    0x80, 0x00, 0,   0,   EVERYONE, AP,   AP,   0x30, 0x12,             /* sequence 0x123 */
    1,    2,    3,   4,   5,        6,    7,    8,    100,  0, 0x11, 0, /* TSF, interval, capabilities */
    0,    4,    'H', 'o', 'm',      'e',                                /* SSID */
    48,   20,   1,   0,   0,        0x0F, 0xAC, 4,    1,    0, 0,    0x0F,
    0xAC, 4,    1,   0,   0,        0x0F, 0xAC, 2,    0x80, 0, /* RSN, PMF capable */
    221,  3,    1,   2,   3,        3,    1,    11};           /* channel */

static void test_beacon(void) {
    assert(parse(beacon, sizeof(beacon)));
    assert(f.kind == 0x08 && f.t_us == 7 && f.mac_us == 9 && f.len == 123 && f.rssi == -61 &&
           f.channel == 6);
    assert(f.rate == 10); /* an unknown rate counts as 1 Mbit/s */
    assert(f.ta == address(1) && f.bssid == address(1) && f.ssid == hash((const uint8_t *)"Home", 4));
    assert(f.seq == 0x123 && f.tsf_us == 0x0807060504030201ULL && f.ie_len == 28);
    assert(f.home == 11);
    assert(f.flags == (EWIDS_BROADCAST | EWIDS_PMF | EWIDS_ELEMENTS));

    /* A cut element list still gives the SSID but no element length. */
    assert(parse(beacon, sizeof(beacon) - 1) && f.ssid && f.ie_len == 0 && !(f.flags & EWIDS_ELEMENTS));
    /* Without the fixed fields there is nothing to read after the header. */
    assert(parse(beacon, 30) && f.tsf_us == 0 && f.ssid == 0);
    for (size_t n = 0; n < 24; ++n) {
        assert(!parse(beacon, n));
    }
    /* Hidden network: the SSID is sent as zeros. */
    uint8_t hidden[sizeof(beacon)];
    memcpy(hidden, beacon, sizeof(beacon));
    memset(hidden + 38, 0, 4);
    assert(parse(hidden, sizeof(hidden)) && f.ssid == 0 && f.ie_len == 28);
    /* RSN lists that point past the end of the element. */
    memcpy(hidden, beacon, sizeof(beacon));
    hidden[50] = 200;
    assert(parse(hidden, sizeof(hidden)) && !(f.flags & EWIDS_PMF));
}

static void test_addresses(void) {
    assert(PARSE(0xC0, 0x08, 0x3A, 0x01, EVERYONE, AP, AP, 0x10, 0, 7, 0)); /* deauthentication, retried */
    assert(f.kind == 0x0C && f.flags == (EWIDS_BROADCAST | EWIDS_RETRY) && f.nav == 0x13A && f.seq == 1);
    assert(PARSE(0x88, 0x41, 0, 0, AP, STATION, PEER, 0, 0, 0, 0)); /* QoS data to the AP, protected */
    assert(f.kind == 0x28 && f.ta == address(2) && f.bssid == address(1) && f.flags == EWIDS_PROTECTED);
    assert(PARSE(0x08, 0x12, 0, 0, STATION, AP, PEER, 0, 0)); /* from the AP, power management set */
    assert(f.kind == 0x20 && f.ta == address(1) && f.bssid == address(1) && f.flags == EWIDS_POWER_SAVE);
    assert(PARSE(0x08, 0x03, 0, 0, STATION, AP, PEER, 0, 0, AP) && f.ta == address(1) && f.bssid == 0);
    assert(!PARSE(0x08, 0x03, 0, 0, STATION, AP, PEER, 0, 0)); /* the fourth address is missing */
}

static void test_control(void) {
    assert(PARSE(0xD4, 0, 0, 0, AP) && f.kind == 0x1D && f.ta == 0 && f.seq == -1); /* ACK */
    assert(PARSE(0xB4, 0, 0x64, 0, AP, STATION) && f.kind == 0x1B && f.ta == address(2) &&
           f.nav == 100); /* RTS */
    assert(PARSE(0xA4, 0, 0x01, 0xC0, AP, STATION) &&
           f.nav == 0);                    /* PS-Poll carries an identifier, not a time */
    assert(!PARSE(0xD5, 0, 0, 0, AP));     /* wrong protocol version */
    assert(!PARSE(0x0C, 0, 0, 0, AP, AP)); /* extension frame */
}

static uint8_t handshake(uint8_t high, uint8_t low) {
    assert(PARSE(0x88, 0x01, 0, 0, AP, STATION, AP, 0, 0, 0, 0, LLC_EAPOL, 2, 3, 0, 0, 2, high, low));
    return f.eapol;
}

static void test_eapol(void) {
    assert(handshake(0x00, 0x8A) == 1 && handshake(0x01, 0x0A) == 2);
    assert(handshake(0x13, 0xCA) == 3 && handshake(0x03, 0x0A) == 4);
    assert(PARSE(0x88, 0x01, 0, 0, AP, STATION, AP, 0, 0, 0, 0, LLC_EAPOL, 1, 0, 0, 0) && f.eapol == 5);
    assert(PARSE(0x88, 0x01, 0, 0, AP, STATION, AP, 0, 0, 0, 0, 0xAA, 0xAA, 3, 0, 0, 0, 8, 0) &&
           f.eapol == 0);
    /* The body of a protected frame is ciphertext. */
    assert(PARSE(0x88, 0x41, 0, 0, AP, STATION, AP, 0, 0, 0, 0, LLC_EAPOL, 2, 3, 0, 0, 2, 0, 0x8A) &&
           !f.eapol);
}

/* Random bytes must never read outside the buffer. Run with -fsanitize=address to check. */
static void test_noise(void) {
    uint32_t state = 1;
    for (int i = 0; i < 200000; ++i) {
        uint8_t mac[96];
        for (size_t k = 0; k < sizeof(mac); ++k) {
            state = state * 1664525U + 1013904223U;
            mac[k] = (uint8_t)(state >> 24);
        }
        mac[0] &= 0xFC;
        const size_t n = state % sizeof(mac);
        if (parse(mac + sizeof(mac) - n, n)) {
            assert(f.kind < 48 && f.eapol <= 5 && f.seq >= -1);
        }
    }
}

int main(void) {
    test_beacon();
    test_addresses();
    test_control();
    test_eapol();
    test_noise();
    puts("[FRAME] PASS");
    return 0;
}
