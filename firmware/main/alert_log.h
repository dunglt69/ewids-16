#ifndef EWIDS_ALERT_LOG_H
#define EWIDS_ALERT_LOG_H

#include <stdbool.h>
#include <stdint.h>

/* Journal of the alarms in flash. One record per alarm, 64 bytes, in a ring: when it is full the oldest
 * records make room. The first half of a record is written when the alarm starts and the second half when
 * it ends, so a power cut loses only the end. No address, network name or content is stored. One task owns
 * all of this. */
#define EWIDS_LOG_ERASE_BYTES 4096U
#define EWIDS_LOG_QUIET_MS 10000U /* alarms closer together than this share one record */

typedef struct {
    void *context;
    uint32_t bytes;
    bool (*read)(void *, uint32_t, void *, uint32_t);
    bool (*write)(void *, uint32_t, const void *, uint32_t);
    /* NULL only for atomic, rewritable slot storage. */
    bool (*erase)(void *, uint32_t);
} ewids_log_io_t;

typedef struct {
    uint32_t sequence;
    uint32_t unix_s;   /* clock time of the beginning, zero when nobody told the board the time */
    uint64_t first_ms; /* the same moment since the board started */
    uint32_t boot_id;
    float first_score;
    uint16_t format;
    uint8_t channel;
    uint8_t cause; /* feature farthest from normal when the alarm started */
    uint32_t crc;
} ewids_log_start_t;

typedef struct {
    uint64_t last_ms;
    uint32_t hits;   /* windows above the threshold */
    uint32_t bursts; /* groups of such windows */
    float peak_score;
    uint16_t channels; /* bit n for channel n + 1 */
    uint16_t causes;   /* bit n for feature n + 1 */
    uint32_t missed;   /* windows that did not reach the writer since the board started */
    uint32_t crc;
} ewids_log_end_t;

typedef struct {
    ewids_log_start_t start;
    ewids_log_end_t end;
} ewids_log_record_t;

typedef struct {
    ewids_log_io_t io;
    ewids_log_record_t current;
    uint32_t newest;
    uint32_t capacity;
    uint32_t boot_id;
    uint32_t errors;
    bool open;
    bool writable;
} ewids_alert_log_t;

typedef enum {
    EWIDS_LOG_MISSING,
    EWIDS_LOG_OPEN,
    EWIDS_LOG_COMPLETE,
    EWIDS_LOG_INCOMPLETE
} ewids_log_state_t;

#define EWIDS_LOG_NO_ALERT (-1)

/* What the monitor reports about one window. */
typedef struct {
    uint64_t start_ms;
    uint64_t since_ms; /* when the present event began */
    uint32_t unix_s;   /* clock time of since_ms, or zero */
    uint32_t missed;
    float score;
    int cause; /* EWIDS_LOG_NO_ALERT for a window that is normal or outside an alarm */
    uint8_t channel;
} ewids_log_window_t;

/* Find the newest record. Nothing is written or erased. */
bool ewids_log_init(ewids_alert_log_t *log, ewids_log_io_t io, uint32_t boot);
/* Report one window. Opens a record with the first window of an alarm and closes it after the quiet time.
 */
bool ewids_log_step(ewids_alert_log_t *log, const ewids_log_window_t *w, uint32_t window_ms);
bool ewids_log_close(ewids_alert_log_t *log);
ewids_log_state_t ewids_log_get(ewids_alert_log_t *log, uint32_t sequence, ewids_log_record_t *out);
#endif
