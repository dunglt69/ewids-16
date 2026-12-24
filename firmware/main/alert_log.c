#include "alert_log.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

/* Fixed little-endian layout. Each half of a record is programmed only once and has its own checksum. A
 * record whose second half is missing or damaged is reported as incomplete, never as a finished alarm. */
#define LOG_FORMAT 0xE103U /* change it together with the layout */
#define CAUSES 16
#define SLOT_BYTES ((uint32_t)sizeof(ewids_log_record_t))
#define PER_SECTOR (EWIDS_LOG_ERASE_BYTES / SLOT_BYTES)
_Static_assert(sizeof(ewids_log_record_t) == 64U, "change format before changing slot size");
_Static_assert(offsetof(ewids_log_start_t, crc) == 28U, "start layout");
_Static_assert(offsetof(ewids_log_end_t, crc) == 28U, "end layout");

/* CRC-32 of the 28 bytes before the checksum field. */
static uint32_t checksum(const void *bytes, uint32_t seed) {
    const uint8_t *p = bytes;
    uint32_t crc = ~seed;
    for (unsigned i = 0; i < 28U; ++i) {
        crc ^= p[i];
        for (unsigned bit = 0; bit < 8U; ++bit) {
            crc = (crc >> 1U) ^ (0xedb88320U & (0U - (crc & 1U)));
        }
    }
    return ~crc;
}

static bool valid_start(const ewids_log_start_t *s) {
    return s->format == LOG_FORMAT && s->sequence && s->channel && s->channel <= 14U && s->cause < CAUSES &&
           isfinite(s->first_score) && s->crc == checksum(s, 0);
}

/* After a flash error the log stops writing. Monitoring goes on without it. */
static bool io_error(ewids_alert_log_t *log) {
    ++log->errors;
    log->writable = false; /* never guess where to erase after an I/O fault */
    return false;
}

/* Place of a record in the ring. */
static uint32_t offset(const ewids_alert_log_t *log, uint32_t id) {
    return (id - 1U) % log->capacity * SLOT_BYTES;
}

bool ewids_log_init(ewids_alert_log_t *log, ewids_log_io_t io, uint32_t boot) {
    *log = (ewids_alert_log_t){.io = io, .boot_id = boot};
    if (!io.read || !io.write || !io.bytes || io.bytes % (8U * SLOT_BYTES) ||
        (io.erase && (io.bytes < 2U * EWIDS_LOG_ERASE_BYTES || io.bytes % EWIDS_LOG_ERASE_BYTES))) {
        return false;
    }
    log->capacity = io.bytes / SLOT_BYTES;
    /* Scan in small batches once at boot. No mutable index or erase on boot. */
    ewids_log_record_t batch[8];
    for (uint32_t pos = 0; pos < io.bytes; pos += sizeof(batch)) {
        if (!io.read(io.context, pos, batch, sizeof(batch))) {
            return io_error(log);
        }
        for (unsigned i = 0; i < sizeof(batch) / SLOT_BYTES; ++i) {
            const ewids_log_start_t *s = &batch[i].start;
            if (valid_start(s) && offset(log, s->sequence) == pos + i * SLOT_BYTES &&
                s->sequence > log->newest) {
                log->newest = s->sequence;
            }
        }
    }
    log->writable = true;
    return true;
}

static bool blank(const ewids_log_record_t *record) {
    const unsigned char *p = (const unsigned char *)record;
    for (unsigned i = 0; i < SLOT_BYTES; ++i) {
        if (p[i] != 0xffU) {
            return false;
        }
    }
    return true;
}

/* Open a record: find the next free place, erase its sector if the ring has come round, write the first
 * half. */
static bool begin(ewids_alert_log_t *log, const ewids_log_window_t *w) {
    uint32_t id = log->newest;
    uint32_t pos;
    /* Skip any torn write in the current sector. Only recycle an entire
     * sector upon entry, never the sector containing the newest record. */
    for (;;) {
        if (id == UINT32_MAX || id - log->newest > PER_SECTOR) {
            return io_error(log);
        }
        pos = offset(log, ++id);
        if (!log->io.erase) {
            break; /* Atomic replacement of a single NVS key. */
        }
        ewids_log_record_t target;
        if (!log->io.read(log->io.context, pos, &target, SLOT_BYTES)) {
            return io_error(log);
        }
        /* A new sector is erased when the ring has come round, and also when it holds something else, for
         * example the records of an older version. */
        if ((id - 1U) % PER_SECTOR == 0U && (id > log->capacity || !blank(&target))) {
            if (!log->io.erase(log->io.context, pos)) {
                return io_error(log);
            }
            break;
        }
        if (blank(&target)) {
            break;
        }
    }
    log->current = (ewids_log_record_t){.start = {.sequence = id,
                                                  .unix_s = w->unix_s,
                                                  .first_ms = w->since_ms,
                                                  .boot_id = log->boot_id,
                                                  .first_score = w->score,
                                                  .format = LOG_FORMAT,
                                                  .channel = w->channel,
                                                  .cause = (uint8_t)w->cause},
                                        .end = {.peak_score = w->score}};
    ewids_log_start_t *s = &log->current.start;
    s->crc = checksum(s, 0);
    if (!log->io.write(log->io.context, pos, s, sizeof(*s))) {
        return io_error(log);
    }
    log->newest = id;
    log->open = true;
    return true;
}

bool ewids_log_close(ewids_alert_log_t *log) {
    if (!log->open) {
        return true;
    }
    if (!log->writable) {
        return false;
    }
    ewids_log_end_t *e = &log->current.end;
    e->crc = checksum(e, log->current.start.crc);
    log->open = false;
    const uint32_t pos = offset(log, log->newest) + sizeof(ewids_log_start_t);
    if (!log->io.write(log->io.context, pos, e, sizeof(*e))) {
        return io_error(log);
    }
    return true;
}

bool ewids_log_step(ewids_alert_log_t *log, const ewids_log_window_t *w, uint32_t window_ms) {
    if (!log->writable || !window_ms || w->start_ms > UINT64_MAX - window_ms) {
        return false;
    }
    ewids_log_end_t *e = &log->current.end;
    if (log->open && w->start_ms < e->last_ms) {
        return false; /* time ran backwards */
    }
    const uint64_t gap = log->open ? w->start_ms - e->last_ms : 0;
    const uint32_t quiet = w->cause >= 0 ? 0U : window_ms;
    if (log->open && (gap + quiet >= EWIDS_LOG_QUIET_MS || e->hits == UINT32_MAX) &&
        !ewids_log_close(log)) {
        return false;
    }
    if (w->cause < 0) {
        return true;
    }
    if (!w->channel || w->channel > 14U || w->cause >= CAUSES || !isfinite(w->score) ||
        w->since_ms > w->start_ms) {
        return false;
    }
    if (!log->open && !begin(log, w)) {
        return false;
    }
    if (!e->hits || gap) {
        ++e->bursts;
    }
    ++e->hits;
    e->last_ms = w->start_ms + window_ms;
    e->channels |= (uint16_t)(1U << (w->channel - 1U));
    e->causes |= (uint16_t)(1U << w->cause);
    e->peak_score = fmaxf(e->peak_score, w->score);
    e->missed = w->missed;
    return true;
}

ewids_log_state_t ewids_log_get(ewids_alert_log_t *log, uint32_t id, ewids_log_record_t *out) {
    if (!id || !log->capacity || id > log->newest || log->newest - id >= log->capacity) {
        return EWIDS_LOG_MISSING;
    }
    if (log->open && id == log->newest) {
        *out = log->current;
        return EWIDS_LOG_OPEN;
    }
    if (!log->io.read(log->io.context, offset(log, id), out, SLOT_BYTES)) {
        io_error(log);
        return EWIDS_LOG_MISSING;
    }
    if (!valid_start(&out->start) || out->start.sequence != id) {
        return EWIDS_LOG_MISSING;
    }
    const ewids_log_end_t *e = &out->end;
    if (!e->hits || !e->bursts || e->bursts > e->hits || e->last_ms <= out->start.first_ms ||
        !isfinite(e->peak_score) || e->crc != checksum(e, out->start.crc)) {
        out->end = (ewids_log_end_t){0};
        return EWIDS_LOG_INCOMPLETE;
    }
    return EWIDS_LOG_COMPLETE;
}
