/* Learning, score and alarm on hand-made windows. */
#include "ewids_factory.h"
#include "ewids_model.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

enum { BEACON = 0x08, DEAUTH = 0x0C, QOS_DATA = 0x28, N = 600 };

static ewids_sums_t rows[N];
static ewids_model_t model;

static int upto(int n) { return rand() % (n + 1); }

/* A quiet network: two or three beacons and a few data frames per window. */
static ewids_sums_t quiet_window(void) {
    ewids_sums_t s = {.kinds = {[BEACON] = (uint16_t)(2 + upto(1)), [QOS_DATA] = (uint16_t)upto(4)}};
    const int frames = s.kinds[BEACON] + s.kinds[QOS_DATA];
    s.data = s.kinds[QOS_DATA];
    s.checked = 2;
    s.retries = (uint16_t)(upto(9) == 0);
    s.beacons = 6;
    s.packets = 2.5f * (float)frames;
    s.comb = 0.6f + 0.01f * (float)upto(10);
    s.haar = 0.5f + 0.01f * (float)upto(10);
    s.flatness = 0.3f + 0.01f * (float)upto(10);
    s.addresses = 1.5f;
    s.level = (float)upto(3);
    return s;
}

static ewids_sums_t flood_window(void) {
    ewids_sums_t s = quiet_window();
    s.kinds[DEAUTH] = 60;
    s.farewell_all = 60;
    return s;
}

static float score(const ewids_sums_t *s, int *cause) {
    float x[EWIDS_DIM];
    ewids_features(s, &model.usual, x);
    return ewids_score(&model, x, cause);
}

static int learn(int n) {
    void *scratch = malloc(EWIDS_LEARN_BYTES(n));
    assert(scratch);
    const int used = ewids_learn(rows, n, scratch, &model);
    free(scratch);
    return used;
}

static void test_learning(void) {
    for (int i = 0; i < N; ++i) {
        rows[i] = quiet_window();
    }
    assert(learn(N) == N);
    assert(model.threshold == EWIDS_FACTORY_LIMIT); /* quieter than the factory expects */
    int above = 0, cause;
    for (int i = 0; i < 1000; ++i) {
        const ewids_sums_t s = quiet_window();
        above += score(&s, NULL) > model.threshold;
    }
    assert(above == 0);
    ewids_sums_t s = flood_window();
    assert(score(&s, &cause) > model.threshold && cause == 0);
    assert(learn(99) == 0); /* too few windows */
}

/* Four of ten learning windows belong to an attack. They must not become normal. */
static void test_disturbed_learning(void) {
    for (int i = 0; i < N; ++i) {
        rows[i] = i % 10 < 4 ? flood_window() : quiet_window();
    }
    assert(learn(N) == N * 6 / 10);
    ewids_sums_t s = flood_window();
    assert(score(&s, NULL) > model.threshold + 1);
    s = quiet_window();
    assert(score(&s, NULL) < model.threshold);
}

static void test_watch(void) {
    ewids_watch_t w = {0};
    /* A single event of one second is forgiven, however extreme it is. */
    assert(ewids_watch(&w, 100) && !ewids_watch(&w, 100) && !ewids_watch(&w, 100) && !ewids_watch(&w, 100));
    assert(w.level == 4 && !w.on);
    for (int i = 0; i < 201; ++i) {
        ewids_watch(&w, -3);
    }
    assert(w.level == 0 && w.quiet == 0);
    /* A lasting attack is reported after five windows and ends two seconds after its last one. */
    int windows = 0;
    for (; !w.on; ++windows) {
        ewids_watch(&w, 2);
    }
    assert(windows == 5);
    for (int i = 0; i < 1000; ++i) {
        ewids_watch(&w, 5);
    }
    for (windows = 0; w.on; ++windows) {
        ewids_watch(&w, -1);
    }
    assert(windows == 8 && w.level == 0);
    /* An event of half a second that comes back every six seconds adds up, and stays one alarm. */
    for (windows = 0; !w.on; ++windows) {
        ewids_watch(&w, windows % 24 < 2 ? 1 : -1);
    }
    assert(windows > 24 && windows < 240); /* between six seconds and one minute */
    for (int i = 0; i < 480; ++i, ++windows) {
        ewids_watch(&w, windows % 24 < 2 ? 1 : -1);
        assert(w.on);
    }
    /* The beginning is the first window of the attack, not of an odd window half a minute earlier. */
    w = (ewids_watch_t){0};
    assert(ewids_watch(&w, 1) && !ewids_watch(&w, 1) && !ewids_watch(&w, 1));
    for (int i = 0; i < 120; ++i) {
        ewids_watch(&w, -1);
    }
    assert(w.level > 0 && ewids_watch(&w, 1));
    /* That half minute is not a pause of the attack. The alarm still ends after two seconds. */
    for (int i = 0; i < 7; ++i) {
        ewids_watch(&w, 1);
    }
    for (windows = 0; w.on; ++windows) {
        ewids_watch(&w, -1);
    }
    assert(windows == 8);
}

/* Every window of a long learning time must have the same chance to stay in the table. */
static void test_sampling(void) {
    enum { ROWS = 200, WINDOWS = 5000, TRIALS = 2000, PARTS = 5 };
    static int table[ROWS];
    int kept[PARTS] = {0};
    uint64_t state = 1;
    for (int trial = 0; trial < TRIALS; ++trial) {
        for (uint32_t n = 0; n < WINDOWS; ++n) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            const int row = ewids_sample_row(n, ROWS, (uint32_t)(state >> 32));
            assert(row < ROWS && (n >= ROWS || row == (int)n));
            if (row >= 0) {
                table[row] = (int)n;
            }
        }
        for (int i = 0; i < ROWS; ++i) {
            ++kept[table[i] / (WINDOWS / PARTS)];
        }
    }
    for (int p = 0; p < PARTS; ++p) {
        assert(abs(kept[p] - TRIALS * ROWS / PARTS) < TRIALS * ROWS / PARTS / 50); /* within 2% */
    }
}

int main(void) {
    srand(7);
    test_learning();
    test_disturbed_learning();
    test_watch();
    test_sampling();
    puts("[MODEL] PASS");
    return 0;
}
