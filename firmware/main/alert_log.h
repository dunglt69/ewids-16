#ifndef EWIDS_ALERT_LOG_H
#define EWIDS_ALERT_LOG_H

#include <stdbool.h>
#include <stdint.h>

/* All storage and episode state belongs to one writer. Times are milliseconds
 * since boot, never clock time. No MAC, SSID, payload or wall-clock is stored. */
#define EWIDS_LOG_ERASE_BYTES 4096U
#define EWIDS_LOG_QUIET_MS    10000U

typedef struct {
    void* context;
    uint32_t bytes;
    bool (*read)(void*, uint32_t, void*, uint32_t);
    bool (*write)(void*, uint32_t, const void*, uint32_t);
    bool (*erase)(void*, uint32_t);
} ewids_log_io_t;

typedef struct {
    uint64_t sequence;
    uint64_t first_ms;
    uint32_t boot_id;
    float first_score;
    uint16_t format;
    uint8_t channel;
    uint8_t kind;
    uint32_t crc;
} ewids_log_start_t;

typedef struct {
    uint64_t last_ms;
    uint32_t hits;
    uint32_t bursts;
    float peak_score;
    uint16_t channels;
    uint16_t kinds;
    uint32_t missed;
    uint32_t crc;
} ewids_log_end_t;

typedef struct {
    ewids_log_start_t start;
    ewids_log_end_t end;
} ewids_log_record_t;

typedef struct {
    ewids_log_io_t io;
    ewids_log_record_t current;
    uint64_t newest;
    uint32_t capacity;
    uint32_t boot_id;
    uint32_t errors;
    bool open;
    bool writable;
} ewids_alert_log_t;

typedef enum {
    EWIDS_LOG_MISSING, EWIDS_LOG_OPEN, EWIDS_LOG_COMPLETE, EWIDS_LOG_INCOMPLETE
} ewids_log_state_t;

bool ewids_log_init(ewids_alert_log_t* log, ewids_log_io_t io, uint32_t boot);
bool ewids_log_step(ewids_alert_log_t* log, uint64_t start_ms, uint32_t window_ms,
                    uint8_t channel, const char* confirmed_tag, float score,
                    uint32_t missed);
bool ewids_log_close(ewids_alert_log_t* log);
ewids_log_state_t ewids_log_get(ewids_alert_log_t* log, uint64_t sequence, ewids_log_record_t* out);
const char* ewids_log_kind(uint8_t kind);
#endif
