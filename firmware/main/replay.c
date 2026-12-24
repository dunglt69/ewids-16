#include "replay.h"
#include "esp_cpu.h"
#include "esp_partition.h"
#include "ewids_dsp.h"
#include "ewids_model.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

#define LONGEST 1600 /* bytes. No record written by tools/make_replay.py is longer */

/* Layout written by tools/make_replay.py, little-endian. */
typedef struct {
    char magic[4];
    uint32_t segments;
} header_t;

typedef struct {
    char name[16];
    uint32_t frames;
    uint32_t bytes; /* of the records that follow */
    float whitening[EWIDS_DIM * EWIDS_DIM];
    ewids_network_t network;
    ewids_model_t model;
    ewids_known_t known;
} segment_t;

_Static_assert(sizeof(segment_t) == 1792, "tools/make_replay.py writes this layout");

typedef struct {
    uint32_t t_us;
    uint16_t len;
    uint16_t rate;
    int16_t rssi;
    uint16_t size; /* MAC bytes that follow, padded to a multiple of four */
} record_t;

static segment_t segment;
static int16_t weights16[EWIDS_DIM * EWIDS_DIM] __attribute__((aligned(16)));
static float step16[EWIDS_DIM];

/* The same whitening matrix with 16-bit weights. The INT8 weights come with the model. */
static void prepare_int16(void) {
    for (int j = 0; j < EWIDS_DIM; ++j) {
        float peak = 0;
        for (int i = 0; i < EWIDS_DIM; ++i) {
            peak = fmaxf(peak, fabsf(segment.whitening[EWIDS_DIM * j + i]));
        }
        step16[j] = peak / 32767.0f;
        for (int i = 0; i < EWIDS_DIM; ++i) {
            weights16[EWIDS_DIM * j + i] =
                (int16_t)lrintf(segment.whitening[EWIDS_DIM * j + i] / step16[j]);
        }
    }
}

/* The score with other number formats, for comparison with ewids_score. `kernel` receives the cycles of the
 * matrix product alone. */
static float score_with(const float x[EWIDS_DIM], int bits, bool simd, uint32_t *kernel) {
    const ewids_model_t *m = &segment.model;
    float d[EWIDS_DIM], v[EWIDS_DIM], peak = 1e-12f, sum = 0;
    uint32_t t;
    for (int i = 0; i < EWIDS_DIM; ++i) {
        d[i] = (copysignf(log1pf(fabsf(x[i])), x[i]) - m->median[i]) / m->scale[i];
        peak = fmaxf(peak, fabsf(d[i]));
    }
    if (bits == 32) {
        t = esp_cpu_get_cycle_count();
        for (int j = 0; j < EWIDS_DIM; ++j) {
            v[j] = 0;
            for (int i = 0; i < EWIDS_DIM; ++i) {
                v[j] += segment.whitening[EWIDS_DIM * j + i] * d[i];
            }
        }
        *kernel = esp_cpu_get_cycle_count() - t;
    } else if (bits == 16) {
        int16_t q[EWIDS_DIM] __attribute__((aligned(16)));
        int64_t y[EWIDS_DIM];
        const float step = peak / 32767.0f;
        for (int i = 0; i < EWIDS_DIM; ++i) {
            q[i] = (int16_t)lrintf(d[i] / step);
        }
        t = esp_cpu_get_cycle_count();
        ewids_matvec_s16(q, weights16, y, simd);
        *kernel = esp_cpu_get_cycle_count() - t;
        for (int j = 0; j < EWIDS_DIM; ++j) {
            v[j] = (float)y[j] * step * step16[j];
        }
    } else {
        int8_t q[EWIDS_DIM] __attribute__((aligned(16)));
        int32_t y[EWIDS_DIM];
        const float step = peak / 127.0f;
        for (int i = 0; i < EWIDS_DIM; ++i) {
            q[i] = (int8_t)lrintf(d[i] / step);
        }
        t = esp_cpu_get_cycle_count();
        ewids_matvec_s8(q, m->weights, y, simd);
        *kernel = esp_cpu_get_cycle_count() - t;
        for (int j = 0; j < EWIDS_DIM; ++j) {
            v[j] = (float)y[j] * step * m->step[j];
        }
    }
    for (int j = 0; j < EWIDS_DIM; ++j) {
        sum += v[j] * v[j];
    }
    return log1pf(sum);
}

/* Finish one window, score it with all five kernels and print cycles, scores and features. */
static void print_window(ewids_window_t *w, ewids_channel_t *c, uint32_t parse, uint32_t add) {
    static const struct {
        int bits;
        bool simd;
    } kernel[5] = {{32, false}, {16, false}, {16, true}, {8, false}, {8, true}};
    float x[EWIDS_DIM], score[5];
    uint32_t cycles[5], product[5];
    const unsigned index = (unsigned)(w->start_us / EWIDS_WINDOW_US);
    uint32_t t = esp_cpu_get_cycle_count();
    if (!ewids_window_end(w, c)) {
        return;
    }
    ewids_features(&w->sums, &segment.model.usual, x);
    const uint32_t end = esp_cpu_get_cycle_count() - t;
    for (int pass = 0; pass < 5; ++pass) { /* rotate the order so that no kernel always starts cold */
        const int k = (pass + (int)index) % 5;
        t = esp_cpu_get_cycle_count();
        score[k] = score_with(x, kernel[k].bits, kernel[k].simd, &product[k]);
        cycles[k] = esp_cpu_get_cycle_count() - t;
    }
    const float final = ewids_score(&segment.model, x, NULL);
    printf("@RAW,%s,%u,%u,%u,%u,%u", segment.name, index, (unsigned)w->frames, (unsigned)parse,
           (unsigned)add, (unsigned)end);
    for (int k = 0; k < 5; ++k) {
        printf(",%u,%u", (unsigned)cycles[k], (unsigned)product[k]);
    }
    printf(",%d,%.7g,%.7g,%d", score[1] == score[2] && score[3] == score[4] && score[4] == final,
           (double)score[0], (double) final, final > segment.model.threshold);
    for (int i = 0; i < EWIDS_DIM; ++i) {
        printf(",%.7g", (double)x[i]);
    }
    printf("\n");
}

/* Parse, filter, add and score the frames of one recording. Returns false when the flash cannot be read. */
static bool replay_segment(const esp_partition_t *p, uint32_t pos) {
    static ewids_channel_t channel;
    static ewids_window_t window;
    static ewids_queue_t queue;
    static uint8_t buffer[4096] __attribute__((aligned(4)));
    ewids_channel_init(&channel);
    channel.known = segment.known;
    ewids_window_begin(&window, 0);
    uint32_t parse = 0, add = 0, have = 0, used = 0, left = segment.bytes, ours = 0, bad = 0;
    for (uint32_t i = 0; i < segment.frames; ++i) {
        if (have - used < sizeof(record_t) + LONGEST && left) { /* refill between two frames */
            memmove(buffer, buffer + used, have - used);
            have -= used;
            used = 0;
            uint32_t n = sizeof(buffer) - have;
            n = n < left ? n : left;
            if (esp_partition_read(p, pos, buffer + have, n) != ESP_OK) {
                return false;
            }
            pos += n;
            left -= n;
            have += n;
        }
        record_t r;
        memcpy(&r, buffer + used, sizeof(r));
        const uint8_t *mac = buffer + used + sizeof(r);
        used += sizeof(r) + ((r.size + 3U) & ~3U);
        while (r.t_us >= window.start_us + EWIDS_WINDOW_US) {
            print_window(&window, &channel, parse, add);
            parse = add = 0;
            ewids_window_begin(&window, window.start_us + EWIDS_WINDOW_US);
            vTaskDelay(1);
        }
        const ewids_rx_t rx = {.t_us = r.t_us,
                               .mac_us = r.t_us,
                               .len = r.len,
                               .rate = r.rate,
                               .rssi = (int8_t)r.rssi,
                               .channel = 1};
        ewids_frame_t f;
        uint32_t t = esp_cpu_get_cycle_count();
        const bool ok = ewids_parse(&rx, mac, r.size, &f);
        const bool queued = ok && ewids_belongs(&segment.network, &f) && ewids_queue_push(&queue, &f);
        parse += esp_cpu_get_cycle_count() - t;
        bad += !ok;
        if (!queued) {
            continue;
        }
        ++ours;
        t = esp_cpu_get_cycle_count();
        ewids_window_add(&window, &channel, ewids_queue_peek(&queue), false);
        ewids_queue_pop(&queue);
        add += esp_cpu_get_cycle_count() - t;
    }
    print_window(&window, &channel, parse, add);
    printf("@DONE,%s,%u,%u,%u\n", segment.name, (unsigned)segment.frames, (unsigned)ours, (unsigned)bad);
    return true;
}

void ewids_replay(void) {
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x41, "replay");
    header_t h;
    if (!p || esp_partition_read(p, 0, &h, sizeof(h)) != ESP_OK || memcmp(h.magic, "EWR1", 4)) {
        puts("[EWIDS] No replay data");
        return;
    }
    uint32_t pos = sizeof(h);
    for (uint32_t s = 0; s < h.segments; ++s) {
        if (esp_partition_read(p, pos, &segment, sizeof(segment)) != ESP_OK) {
            return;
        }
        pos += sizeof(segment);
        prepare_int16();
        if (!replay_segment(p, pos)) {
            return;
        }
        pos += segment.bytes;
    }
    puts("@END");
}
