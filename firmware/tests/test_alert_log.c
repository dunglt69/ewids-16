/* NOR flash emulator: no rewriting a programmed bit back to one. */
#include "alert_log.h"
#include "serial_cli.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static unsigned char flash[2U * EWIDS_LOG_ERASE_BYTES];
static unsigned writes, erases;
static uint32_t fail_after = UINT32_MAX;
static bool fail_erase, fail_read;

static bool read_bytes(void* unused, uint32_t pos, void* out, uint32_t n) {
    (void)unused;
    assert(pos <= sizeof(flash) && n <= sizeof(flash) - pos);
    if (fail_read) return false;
    memcpy(out, flash + pos, n);
    return true;
}

static bool write_bytes(void* unused, uint32_t pos, const void* data, uint32_t n) {
    (void)unused;
    assert(pos <= sizeof(flash) && n <= sizeof(flash) - pos && n == 32);
    ++writes;
    for (uint32_t i = 0; i < n; ++i) {
        if (i == fail_after) return false;
        assert(flash[pos + i] == 0xff);
        flash[pos + i] = ((const unsigned char*)data)[i];
    }
    return true;
}

static bool erase_sector(void* unused, uint32_t pos) {
    (void)unused;
    assert(pos % EWIDS_LOG_ERASE_BYTES == 0 && pos < sizeof(flash));
    if (fail_erase) return false;
    memset(flash + pos, 0xff, EWIDS_LOG_ERASE_BYTES);
    ++erases;
    return true;
}

static uint64_t queried;
static bool status_seen;
static void on_log(uint64_t id, bool status) {
    queried = id;
    status_seen = status;
}
static void command(const char* text) {
    char line[64];
    const ewids_cli_callbacks_t callbacks = {.on_log = on_log};
    strcpy(line, text);
    ewids_cli_dispatch_line(line, &callbacks);
}

int main(void) {
    ewids_alert_log_t l;
    ewids_log_record_t r;
    ewids_log_io_t io = {NULL, sizeof(flash), read_bytes, write_bytes, erase_sector};
    memset(flash, 0xff, sizeof(flash));
    assert(!ewids_log_init(&l, (ewids_log_io_t){0}, 0));
    assert(ewids_log_init(&l, io, 1) && l.capacity == 128 && !l.newest);
    assert(!ewids_log_step(&l, 0, 250, 0, "DEAUTH", 14, 0));
    assert(!ewids_log_step(&l, 0, 250, 1, "DEAUTH", NAN, 0));
    assert(ewids_log_step(&l, 0, 250, 1, NULL, 0, 0) && !writes);
    for (unsigned i = 1; i <= 7200; ++i)
        assert(ewids_log_step(&l, 250U*i, 250, 1, "DEAUTH", 14, 0));
    assert(writes == 1 && ewids_log_get(&l, 1, &r) == EWIDS_LOG_OPEN);
    assert(r.end.hits == 7200 && r.end.bursts == 1);
    uint64_t t = r.end.last_ms + EWIDS_LOG_QUIET_MS - 250;
    assert(ewids_log_step(&l, t, 250, 6, "DISAS", 25, 0));
    assert(ewids_log_step(&l, t+10000, 250, 6, NULL, 0, 0));
    assert(ewids_log_get(&l, 1, &r) == EWIDS_LOG_COMPLETE && writes == 2);
    assert(r.end.hits == 7201 && r.end.bursts == 2 && r.end.last_ms == t + 250);
    assert(r.end.channels == 33 && r.end.kinds == 6 && r.end.peak_score == 25);
    assert(ewids_log_step(&l, t+10250, 250, 6, "REASSOC", 12, 0));
    assert(ewids_log_step(&l, t+20500, 250, 6, "REASSOC", 12, 0) && l.newest == 3);
    assert(ewids_log_init(&l, io, 2) && l.newest == 3);
    assert(ewids_log_get(&l, 3, &r) == EWIDS_LOG_INCOMPLETE && r.start.boot_id == 1);
    assert(ewids_log_step(&l, 0, 250, 1, "ROGUE_AP", 12, 0));
    fail_after = 18;
    assert(!ewids_log_close(&l) && !l.writable);
    assert(ewids_log_init(&l, io, 3));
    assert(ewids_log_get(&l, 4, &r) == EWIDS_LOG_INCOMPLETE && !r.end.hits);
    assert(!ewids_log_step(&l, 0, 250, 1, "DEAUTH", 10, 0));
    fail_after = UINT32_MAX;
    assert(ewids_log_init(&l, io, 4) && l.newest == 4);
    assert(ewids_log_step(&l, 0, 250, 1, "DEAUTH", 10, 0) && l.newest == 6);
    assert(ewids_log_get(&l, 5, &r) == EWIDS_LOG_MISSING);
    assert(ewids_log_close(&l));
    flash[0] ^= 1;
    assert(ewids_log_get(&l, 1, &r) == EWIDS_LOG_MISSING);
    for (unsigned i = 7; i <= 128; ++i) {
        assert(ewids_log_step(&l, 250U*i, 250, 1, "DISAS", 11, 0));
        assert(ewids_log_close(&l) && l.newest == i);
    }
    fail_erase = true;
    assert(!ewids_log_step(&l, 34000, 250, 1, "DISAS", 11, 0));
    fail_erase = false;
    assert(ewids_log_init(&l, io, 5) && l.newest == 128);
    assert(ewids_log_step(&l, 10, 250, 1, "EVIL_TWIN", 13, 0) && erases == 1);
    assert(ewids_log_close(&l) && ewids_log_init(&l, io, 6) && l.newest == 129);
    assert(ewids_log_get(&l, 64, &r) == EWIDS_LOG_MISSING);
    for (uint64_t id = 65; id <= 129; ++id)
        assert(ewids_log_get(&l, id, &r) == EWIDS_LOG_COMPLETE && r.start.sequence == id);
    assert(ewids_log_get(&l, 130, &r) == EWIDS_LOG_MISSING);
    fail_read = true;
    assert(!ewids_log_init(&l, io, 7) && !l.writable);
    command("LOG:STATUS");
    assert(status_seen);
    command("LOG:READ:18446744073709551615");
    assert(!status_seen && queried == UINT64_MAX);
    command("LOG:READ:-2"); command("LOG:READ:2x"); command("LOG:READ:0");
    command("LOG:READ:18446744073709551616");
    assert(queried == UINT64_MAX);
    command("LOG:READ");
    assert(queried == 0 && !status_seen);
    puts("[ALERT-LOG] PASS");
    return 0;
}
