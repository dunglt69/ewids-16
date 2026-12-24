/* The alarm journal on an emulated flash chip, where a programmed bit cannot be set back to one. */
#include "alert_log.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static unsigned char flash[2U * EWIDS_LOG_ERASE_BYTES];
static unsigned writes, erases;
static uint32_t fail_after = UINT32_MAX;
static bool fail_erase, fail_read;

static bool read_bytes(void *unused, uint32_t pos, void *out, uint32_t n) {
    (void)unused;
    assert(pos <= sizeof(flash) && n <= sizeof(flash) - pos);
    if (fail_read) {
        return false;
    }
    memcpy(out, flash + pos, n);
    return true;
}

static bool write_bytes(void *unused, uint32_t pos, const void *data, uint32_t n) {
    (void)unused;
    assert(pos <= sizeof(flash) && n <= sizeof(flash) - pos && n == 32);
    ++writes;
    for (uint32_t i = 0; i < n; ++i) {
        if (i == fail_after) {
            return false;
        }
        assert(flash[pos + i] == 0xff);
        flash[pos + i] = ((const unsigned char *)data)[i];
    }
    return true;
}

static bool erase_sector(void *unused, uint32_t pos) {
    (void)unused;
    assert(pos % EWIDS_LOG_ERASE_BYTES == 0 && pos < sizeof(flash));
    if (fail_erase) {
        return false;
    }
    memset(flash + pos, 0xff, EWIDS_LOG_ERASE_BYTES);
    ++erases;
    return true;
}

static bool replace_slot(void *unused, uint32_t pos, const void *data, uint32_t bytes) {
    (void)unused;
    if (pos % 64 == 0) {
        memset(flash + pos, 0xff, 64);
    }
    memcpy(flash + pos, data, bytes);
    return true;
}

static ewids_alert_log_t l;

/* One window with its alarm cause and score. */
static bool step(uint64_t ms, uint8_t channel, int cause, float score) {
    const ewids_log_window_t w = {
        .start_ms = ms, .since_ms = ms, .unix_s = 5, .channel = channel, .cause = cause, .score = score};
    return ewids_log_step(&l, &w, 250);
}

int main(void) {
    ewids_log_record_t r;
    ewids_log_io_t io = {NULL, sizeof(flash), read_bytes, write_bytes, erase_sector};
    memset(flash, 0xff, sizeof(flash));
    assert(!ewids_log_init(&l, (ewids_log_io_t){0}, 0));
    assert(ewids_log_init(&l, io, 1) && l.capacity == 128 && !l.newest);
    assert(!step(0, 0, 1, 14));
    assert(!step(0, 1, 1, NAN));
    assert(!step(0, 1, 16, 14));
    assert(step(0, 1, EWIDS_LOG_NO_ALERT, 0) && !writes);
    for (unsigned i = 1; i <= 7200; ++i) {
        assert(step(250U * i, 1, 1, 14));
    }
    assert(writes == 1 && ewids_log_get(&l, 1, &r) == EWIDS_LOG_OPEN);
    assert(r.end.hits == 7200 && r.end.bursts == 1);
    uint64_t t = r.end.last_ms + EWIDS_LOG_QUIET_MS - 250;
    assert(step(t, 6, 2, 25));
    assert(step(t + EWIDS_LOG_QUIET_MS, 6, EWIDS_LOG_NO_ALERT, 0));
    assert(ewids_log_get(&l, 1, &r) == EWIDS_LOG_COMPLETE && writes == 2);
    assert(r.end.hits == 7201 && r.end.bursts == 2 && r.end.last_ms == t + 250);
    assert(r.end.channels == 33 && r.end.causes == 6 && r.end.peak_score == 25);
    assert(step(t + EWIDS_LOG_QUIET_MS + 250, 6, 3, 12));
    assert(step(t + 2 * EWIDS_LOG_QUIET_MS + 500, 6, 3, 12) && l.newest == 3);
    assert(ewids_log_init(&l, io, 2) && l.newest == 3);
    assert(ewids_log_get(&l, 3, &r) == EWIDS_LOG_INCOMPLETE && r.start.boot_id == 1);
    assert(step(0, 1, 4, 12));
    fail_after = 18;
    assert(!ewids_log_close(&l) && !l.writable);
    assert(ewids_log_init(&l, io, 3));
    assert(ewids_log_get(&l, 4, &r) == EWIDS_LOG_INCOMPLETE && !r.end.hits);
    assert(!step(0, 1, 1, 10));
    fail_after = UINT32_MAX;
    assert(ewids_log_init(&l, io, 4) && l.newest == 4);
    assert(step(0, 1, 1, 10) && l.newest == 6);
    assert(ewids_log_get(&l, 5, &r) == EWIDS_LOG_MISSING);
    assert(ewids_log_close(&l));
    flash[0] ^= 1;
    assert(ewids_log_get(&l, 1, &r) == EWIDS_LOG_MISSING);
    for (unsigned i = 7; i <= 128; ++i) {
        assert(step(250U * i, 1, 2, 11));
        assert(ewids_log_close(&l) && l.newest == i);
    }
    fail_erase = true;
    assert(!step(34000, 1, 2, 11));
    fail_erase = false;
    assert(ewids_log_init(&l, io, 5) && l.newest == 128);
    assert(step(10, 1, 5, 13) && erases == 1);
    assert(ewids_log_close(&l) && ewids_log_init(&l, io, 6) && l.newest == 129);
    assert(ewids_log_get(&l, 64, &r) == EWIDS_LOG_MISSING);
    for (uint32_t id = 65; id <= 129; ++id) {
        assert(ewids_log_get(&l, id, &r) == EWIDS_LOG_COMPLETE && r.start.sequence == id);
    }
    assert(ewids_log_get(&l, 130, &r) == EWIDS_LOG_MISSING);
    fail_read = true;
    assert(!ewids_log_init(&l, io, 7) && !l.writable);
    fail_read = false;
    /* Records of an older format, or anything else in the partition, must not stop the log. */
    for (unsigned old = 1; old <= 128; old += 9) {
        memset(flash, 0xff, sizeof(flash));
        memset(flash, 0x5a, old * 64);
        io = (ewids_log_io_t){NULL, sizeof(flash), read_bytes, write_bytes, erase_sector};
        assert(ewids_log_init(&l, io, 8) && !l.newest);
        for (unsigned i = 0; i < 200; ++i) {
            assert(step(20000U * i, 1, 2, 11) && ewids_log_close(&l));
        }
        assert(ewids_log_init(&l, io, 9) && l.newest >= 200);
        assert(ewids_log_get(&l, l.newest, &r) == EWIDS_LOG_COMPLETE);
    }
    memset(flash, 0xff, sizeof(flash));
    io = (ewids_log_io_t){NULL, 16 * 64, read_bytes, replace_slot, NULL};
    assert(ewids_log_init(&l, io, 10));
    for (int i = 0; i < 17; ++i) {
        assert(step(i * 20000, 6, 0, 7));
        if (i < 16) {
            assert(ewids_log_close(&l));
        }
    }
    assert(ewids_log_init(&l, io, 11) && l.newest == 17);
    assert(ewids_log_get(&l, 1, &r) == EWIDS_LOG_MISSING);
    assert(ewids_log_get(&l, 16, &r) == EWIDS_LOG_COMPLETE);
    assert(ewids_log_get(&l, 17, &r) == EWIDS_LOG_INCOMPLETE);
    puts("[ALERT-LOG] PASS");
    return 0;
}
