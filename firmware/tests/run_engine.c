/* Run the firmware engine on recorded frame records: keep one network, learn it, then score every window.
 * Usage: run_engine FRAMES OFFSET BSSID SSID LEARN OUTPUT
 * OUTPUT holds the learned model, the known access points, then one record per window that heard the
 * network. */
#include "ewids_model.h"
#include <stdio.h>
#include <stdlib.h>

typedef struct {
    uint32_t window;
    float x[EWIDS_DIM];
    float score;
    int32_t cause;
} row_t;

static ewids_channel_t channel;
static ewids_window_t window;
static ewids_sums_t *sums;
static uint32_t *numbers;
static size_t count, room;
static size_t learn;

/* Keep the sums of the finished window and start the next one. */
static void finish_window(void) {
    if (count == room) {
        room = room ? 2 * room : 1024;
        sums = realloc(sums, room * sizeof(*sums));
        numbers = realloc(numbers, room * sizeof(*numbers));
        if (!sums || !numbers) {
            exit(3);
        }
    }
    if (ewids_window_end(&window, &channel)) {
        numbers[count] = (uint32_t)(window.start_us / EWIDS_WINDOW_US);
        sums[count++] = window.sums;
    }
    ewids_window_begin(&window, window.start_us + EWIDS_WINDOW_US);
}

int main(int argc, char **argv) {
    static ewids_frame_t buffer[4096];
    if (argc != 7) {
        return 2;
    }
    const ewids_network_t network = {(uint32_t)strtoul(argv[3], NULL, 10),
                                     (uint32_t)strtoul(argv[4], NULL, 10)};
    learn = strtoul(argv[5], NULL, 10);
    FILE *in = fopen(argv[1], "rb"), *out = fopen(argv[6], "wb");
    if (!in || !out || fseek(in, atol(argv[2]), SEEK_SET)) {
        return 2;
    }
    ewids_channel_init(&channel);
    ewids_window_begin(&window, 0);
    size_t n;
    while ((n = fread(buffer, sizeof(buffer[0]), 4096, in)) > 0) {
        for (size_t i = 0; i < n; ++i) {
            while (buffer[i].t_us >= window.start_us + EWIDS_WINDOW_US) {
                finish_window();
            }
            if (ewids_belongs(&network, &buffer[i])) {
                ewids_window_add(&window, &channel, &buffer[i], count < learn);
            }
        }
    }
    finish_window();

    static ewids_model_t model;
    void *scratch = malloc(EWIDS_LEARN_BYTES(learn));
    if (!scratch || count < learn || !ewids_learn(sums, (int)learn, scratch, &model)) {
        return 1;
    }
    fwrite(&model, sizeof(model), 1, out);
    fwrite(&channel.known, sizeof(channel.known), 1, out);
    for (size_t i = 0; i < count; ++i) {
        row_t row = {.window = numbers[i]};
        int cause;
        ewids_features(&sums[i], &model.usual, row.x);
        row.score = ewids_score(&model, row.x, &cause);
        row.cause = cause;
        fwrite(&row, sizeof(row), 1, out);
    }
    free(scratch);
    free(sums);
    free(numbers);
    return fclose(in) | fclose(out);
}
