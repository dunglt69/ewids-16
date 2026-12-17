#include "alert_log.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

/* Fixed little-endian ESP32-S3 layout. Each half is programmed only once.
 * Invalid or missing footers are never interpreted as a completed incident. */
#define LOG_FORMAT 0xE101U
#define SLOT_BYTES ((uint32_t)sizeof(ewids_log_record_t))
#define PER_SECTOR (EWIDS_LOG_ERASE_BYTES / SLOT_BYTES)
_Static_assert(sizeof(ewids_log_record_t) == 64U, "change format before changing slot size");
_Static_assert(offsetof(ewids_log_start_t, crc) == 28U, "start layout");
_Static_assert(offsetof(ewids_log_end_t, crc) == 28U, "end layout");

static const char* const kinds[] = {
    "L2_ANOMALY", "DEAUTH", "DISAS", "REASSOC", "ROGUE_AP", "EVIL_TWIN"
};
#define KIND_COUNT (sizeof(kinds) / sizeof(kinds[0]))

const char* ewids_log_kind(uint8_t kind) {
    return kind < KIND_COUNT ? kinds[kind] : kinds[0];
}

static uint8_t kind_id(const char* tag) {
    for (uint8_t i = 1; i < KIND_COUNT; ++i) {
        if (strcmp(tag, kinds[i]) == 0) return i;
    }
    return 0;
}

static uint32_t checksum(const void* bytes, uint32_t seed) {
    const uint8_t* p = bytes;
    uint32_t crc = ~seed;
    for (unsigned i = 0; i < 28U; ++i) {
        crc ^= p[i];
        for (unsigned bit = 0; bit < 8U; ++bit)
            crc = (crc >> 1U) ^ (0xedb88320U & (0U - (crc & 1U)));
    }
    return ~crc;
}

static bool valid_start(const ewids_log_start_t* s) {
    return s->format == LOG_FORMAT && s->sequence && s->channel && s->channel <= 14U &&
           s->kind < KIND_COUNT && isfinite(s->first_score) && s->crc == checksum(s, 0);
}

static bool io_error(ewids_alert_log_t* log) {
    ++log->errors;
    log->writable = false; /* never guess where to erase after an I/O fault */
    return false;
}

static uint32_t offset(const ewids_alert_log_t* log, uint64_t id) {
    return (uint32_t)((id - 1U) % log->capacity) * SLOT_BYTES;
}

bool ewids_log_init(ewids_alert_log_t* log, ewids_log_io_t io, uint32_t boot) {
    *log = (ewids_alert_log_t){.io = io, .boot_id = boot};
    if (!io.read || !io.write || !io.erase || io.bytes < 2U * EWIDS_LOG_ERASE_BYTES ||
        io.bytes % EWIDS_LOG_ERASE_BYTES) return false;
    log->capacity = io.bytes / SLOT_BYTES;
    /* Scan in small batches once at boot. No mutable index or erase on boot. */
    ewids_log_record_t batch[8];
    for (uint32_t pos = 0; pos < io.bytes; pos += sizeof(batch)) {
        if (!io.read(io.context, pos, batch, sizeof(batch))) return io_error(log);
        for (unsigned i = 0; i < sizeof(batch) / SLOT_BYTES; ++i) {
            const ewids_log_start_t* s = &batch[i].start;
            if (valid_start(s) && offset(log, s->sequence) == pos + i * SLOT_BYTES &&
                s->sequence > log->newest) log->newest = s->sequence;
        }
    }
    log->writable = true;
    return true;
}

static bool blank(const ewids_log_record_t* record) {
    const unsigned char* p = (const unsigned char*)record;
    for (unsigned i = 0; i < SLOT_BYTES; ++i) if (p[i] != 0xffU) return false;
    return true;
}

static bool begin(ewids_alert_log_t* log, uint64_t ms, uint8_t ch, uint8_t kind, float score) {
    uint64_t id = log->newest;
    uint32_t pos;
    /* Skip any torn write in the current sector. Only recycle an entire
     * sector upon entry, never the sector containing the newest record. */
    for (;;) {
        if (id == UINT64_MAX || id - log->newest > PER_SECTOR) return io_error(log);
        pos = offset(log, ++id);
        ewids_log_record_t target;
        if (!log->io.read(log->io.context, pos, &target, SLOT_BYTES)) return io_error(log);
        if ((id - 1U) % PER_SECTOR == 0U && id > log->capacity) {
            if (!log->io.erase(log->io.context, pos)) return io_error(log);
            break;
        }
        if (blank(&target)) break;
    }
    log->current = (ewids_log_record_t){
        .start = {.sequence = id, .first_ms = ms, .boot_id = log->boot_id,
                  .first_score = score, .format = LOG_FORMAT, .channel = ch, .kind = kind},
        .end = {.peak_score = score}
    };
    ewids_log_start_t* s = &log->current.start;
    s->crc = checksum(s, 0);
    if (!log->io.write(log->io.context, pos, s, sizeof(*s))) return io_error(log);
    log->newest = id;
    log->open = true;
    return true;
}

bool ewids_log_close(ewids_alert_log_t* log) {
    if (!log->open) return true;
    if (!log->writable) return false;
    ewids_log_end_t* e = &log->current.end;
    e->crc = checksum(e, log->current.start.crc);
    log->open = false;
    const uint32_t pos = offset(log, log->newest) + sizeof(ewids_log_start_t);
    if (!log->io.write(log->io.context, pos, e, sizeof(*e))) return io_error(log);
    return true;
}

bool ewids_log_step(ewids_alert_log_t* log, uint64_t ms, uint32_t window_ms,
                    uint8_t channel, const char* tag, float score, uint32_t missed) {
    if (!log->writable || !window_ms || ms > UINT64_MAX - window_ms) return false;
    ewids_log_end_t* e = &log->current.end;
    if (log->open && ms < e->last_ms) return false;
    const uint64_t gap = log->open ? ms - e->last_ms : 0;
    if (log->open && (gap + (tag ? 0U : window_ms) >= EWIDS_LOG_QUIET_MS || e->hits == UINT32_MAX)) {
        if (!ewids_log_close(log)) return false;
    }
    if (!tag) return true;
    if (!channel || channel > 14U || !isfinite(score)) return false;
    uint8_t kind = kind_id(tag);
    if (!log->open && !begin(log, ms, channel, kind, score)) return false;
    if (!e->hits || gap) ++e->bursts;
    ++e->hits;
    e->last_ms = ms + window_ms;
    e->channels |= (uint16_t)(1U << (channel - 1U));
    e->kinds |= (uint16_t)(1U << kind);
    if (score > e->peak_score) e->peak_score = score;
    e->missed = missed;
    return true;
}

ewids_log_state_t ewids_log_get(ewids_alert_log_t* log, uint64_t id, ewids_log_record_t* out) {
    if (!id || !log->capacity || id > log->newest || log->newest - id >= log->capacity)
        return EWIDS_LOG_MISSING;
    if (log->open && id == log->newest) {
        *out = log->current;
        return EWIDS_LOG_OPEN;
    }
    if (!log->io.read(log->io.context, offset(log, id), out, SLOT_BYTES)) {
        io_error(log);
        return EWIDS_LOG_MISSING;
    }
    if (!valid_start(&out->start) || out->start.sequence != id) return EWIDS_LOG_MISSING;
    const ewids_log_end_t* e = &out->end;
    if (!e->hits || !e->bursts || e->bursts > e->hits || e->last_ms <= out->start.first_ms ||
        !isfinite(e->peak_score) || e->crc != checksum(e, out->start.crc)) {
        out->end = (ewids_log_end_t){0};
        return EWIDS_LOG_INCOMPLETE;
    }
    return EWIDS_LOG_COMPLETE;
}
