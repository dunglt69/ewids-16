/* Feed normalized RX metadata and captured MAC bytes through the production C engine.
 * Input is offline and read-only. See docs/ARCHITECTURE.md for the CSV contract.
 */
#include "ewids_engine.h"
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static ewids_ringbuf_t ring;
static ewids_dsp_ctx_t detector;
static ewids_pkt_event_t events[EWIDS_RING_CAPACITY];
static uint32_t next_window_id;
static uint8_t alert_streak;

static bool parse_uint(const char* value, uint64_t max, uint64_t* out) {
    if (*value < '0' || *value > '9') return false;
    char* end;
    errno = 0;
    uintmax_t parsed = strtoumax(value, &end, 10);
    if (errno || *end || parsed > max) return false;
    *out = (uint64_t)parsed;
    return true;
}

static bool parse_dbm(const char* value, int8_t* out) {
    char* end;
    errno = 0;
    long parsed = strtol(value, &end, 10);
    if (errno || end == value || *end || parsed < INT8_MIN || parsed > INT8_MAX) return false;
    *out = (int8_t)parsed;
    return true;
}

static int hex_digit(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool parse_bytes(const char* hex, uint8_t* data, uint16_t* len) {
    *len = 0;
    if (strcmp(hex, "-") == 0) return true;
    size_t n = strlen(hex);
    if ((n & 1U) || n > 2U * EWIDS_MGMT_CAP_LEN) return false;
    for (size_t i = 0; i < n; i += 2U) {
        int high = hex_digit(hex[i]), low = hex_digit(hex[i + 1U]);
        if (high < 0 || low < 0) return false;
        data[i / 2U] = (uint8_t)(16 * high + low);
    }
    *len = (uint16_t)(n / 2U);
    return true;
}

static void print_window(const ewids_rx_window_t* window, uint8_t debounce, bool partial) {
    ewids_window_result_t result;
    ewids_core1_process_window(&detector, events, window->count, window->start_us, next_window_id++, &result);
    bool alert = ewids_debounce_step(result.is_alert && !result.in_hop_warmup, &alert_streak, debounce);
    printf("%" PRIu32 ",%" PRIu64 ",%u,%d,%" PRIu32 ",%" PRIu32 ",%" PRIu32 ",%s,%d,%d,%.9g,%.9g",
           result.win_index, window->start_us, (unsigned)window->channel, partial, window->count,
           result.valid_pkt_count, window->overflow, ewids_cal_state_name(detector.cal_state),
           result.is_alert, alert, (double)result.raw_score, (double)result.smooth_score);
    for (uint32_t i = 0; i < EWIDS_DIM; ++i) printf(",%.9g", (double)detector.x16_raw[i]);
    putchar('\n');
}

int main(int argc, char** argv) {
    uint64_t debounce = 2U;
    if (argc > 2 || (argc == 2 && !parse_uint(argv[1], UINT8_MAX, &debounce)) || debounce == 0U) {
        fprintf(stderr, "Usage: score_rx_trace [debounce_windows] < trace.csv > windows.csv\n");
        return EXIT_FAILURE;
    }
    static const char header[] = "timestamp_us,channel,rssi_dbm,noise_floor_dbm,rate_half_mbps,sig_mode,rx_state,sig_len,mpdu_hex";
    char line[2U * EWIDS_MGMT_CAP_LEN + 160U];
    if (!fgets(line, sizeof(line), stdin) || !strchr(line, '\n') ||
        strcspn(line, "\r\n") != strlen(header) || memcmp(line, header, strlen(header)) != 0) {
        fprintf(stderr, "Expected trace header: %s\n", header);
        return EXIT_FAILURE;
    }
    printf("win,start_us,channel,partial,packets,valid,overflow,cal,raw_alert,alert,raw_score,smooth_score");
    for (uint32_t i = 0; i < EWIDS_DIM; ++i) printf(",x%02u", (unsigned)i);
    putchar('\n');

    ewids_ring_init(&ring);
    ewids_dsp_init(&detector);
    ewids_rx_window_t window = {0};
    uint64_t last_rx = 0U;
    uint64_t line_no = 1U, discarded_on_switch = 0U;
    while (fgets(line, sizeof(line), stdin)) {
        ++line_no;
        if (!strchr(line, '\n') && !feof(stdin)) goto malformed;
        char* fields[9];
        fields[0] = strtok(line, ",\r\n");
        if (!fields[0]) goto malformed;
        for (size_t i = 1; i < 9U; ++i) {
            fields[i] = strtok(NULL, ",\r\n");
            if (!fields[i]) goto malformed;
        }
        uint64_t timestamp, channel, rate, mode, state, sig_len;
        int8_t rssi, noise;
        uint8_t data[EWIDS_MGMT_CAP_LEN];
        uint16_t len;
        if (strtok(NULL, ",\r\n") ||
            !parse_uint(fields[0], UINT64_MAX - EWIDS_WINDOW_US, &timestamp) || timestamp < last_rx ||
            !parse_uint(fields[1], 13U, &channel) || channel == 0U ||
            !parse_dbm(fields[2], &rssi) || !parse_dbm(fields[3], &noise) ||
            !parse_uint(fields[4], UINT8_MAX, &rate) || !parse_uint(fields[5], 3U, &mode) ||
            !parse_uint(fields[6], UINT8_MAX, &state) || !parse_uint(fields[7], UINT16_MAX, &sig_len) ||
            !parse_bytes(fields[8], data, &len) || len > sig_len) {
            goto malformed;
        }
        last_rx = timestamp;
        if (!window.channel) {
            window.start_us = timestamp;
            window.channel = (uint8_t)channel;
            ewids_on_channel_hop(&detector, window.channel);
        }
        while (timestamp >= window.start_us + EWIDS_WINDOW_US) {
            print_window(&window, (uint8_t)debounce, false);
            window = (ewids_rx_window_t){ .start_us = window.start_us + EWIDS_WINDOW_US,
                                         .channel = window.channel };
        }
        if (window.channel != channel) {
            discarded_on_switch += window.count;
            window = (ewids_rx_window_t){ .start_us = timestamp, .channel = (uint8_t)channel };
            ewids_on_channel_hop(&detector, window.channel);
            alert_streak = 0U;
        }
        if (state == 0U && len > EWIDS_CTRL_DATA_CAP_LEN && ((data[0] >> 2) & 3U) != 0U) {
            len = EWIDS_CTRL_DATA_CAP_LEN;
        }
        ewids_core0_parse_and_push_on_channel(&ring, timestamp, rssi, noise, (uint8_t)rate, (uint8_t)mode,
                                            (uint8_t)state, (uint16_t)sig_len, len ? data : NULL, len,
                                            (uint8_t)channel);
        ewids_collect_window(&ring, &window, events, EWIDS_RING_CAPACITY);
    }
    if (ferror(stdin) || !window.channel) goto malformed;
    print_window(&window, (uint8_t)debounce, true);
    fprintf(stderr, "Discarded on channel switch: %" PRIu64 "; token-bucket shed: %" PRIu32 "\n",
            discarded_on_switch, ewids_ring_flood_shed(&ring));
    return ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;

malformed:
    fprintf(stderr, "Invalid RX trace record at line %" PRIu64 "\n", line_no);
    return EXIT_FAILURE;
}
