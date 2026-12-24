/* A task with a queue in front of the alarm journal. Writing flash takes milliseconds, the monitor must not
 * wait. */
#include "alert_store.h"
#include "ewids_features.h"
#include "esp_random.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>

typedef enum { OBSERVE, SHOW_STATUS, READ_RECORD } command_t;
typedef struct {
    command_t op;
    ewids_log_window_t window; /* for OBSERVE */
    uint32_t sequence;         /* for READ_RECORD */
} request_t;

/* The monitor and console share the queue. Only the worker accesses flash. */
static QueueHandle_t inbox;
static _Atomic uint32_t dropped;
static ewids_alert_log_t journal;

/* Print one record as JSON. */
static void show_record(uint32_t sequence) {
    if (!sequence) {
        sequence = journal.newest;
    }
    ewids_log_record_t r;
    ewids_log_state_t state = ewids_log_get(&journal, sequence, &r);
    if (state == EWIDS_LOG_MISSING) {
        puts("@EWIDS_EVT:{\"evt\":\"LOG_MISSING\"}");
        return;
    }
    const char *status = state == EWIDS_LOG_COMPLETE ? "closed"
                         : state == EWIDS_LOG_OPEN   ? "open"
                                                     : "incomplete";
    char summary[212] = "";
    if (state != EWIDS_LOG_INCOMPLETE) {
        snprintf(summary, sizeof(summary),
                 ",\"last_ms\":%" PRIu64 ",\"hits\":%" PRIu32 ",\"bursts\":%" PRIu32
                 ",\"peak\":%.4g,\"channels\":%u,\"causes\":%u,\"dropped_total\":%" PRIu32,
                 r.end.last_ms, r.end.hits, r.end.bursts, (double)r.end.peak_score,
                 (unsigned)r.end.channels, (unsigned)r.end.causes, r.end.missed);
    }
    printf("@EWIDS_EVT:{\"evt\":\"LOG_RECORD\",\"id\":%" PRIu32 ",\"state\":\"%s\",\"boot\":%" PRIu32
           ",\"time\":%" PRIu32 ",\"first_ms\":%" PRIu64 ",\"ch\":%u,\"cause\":\"%s\",\"score\":%.4g%s}\n",
           sequence, status, r.start.boot_id, r.start.unix_s, r.start.first_ms, (unsigned)r.start.channel,
           ewids_feature_name(r.start.cause), (double)r.start.first_score, summary);
}

/* The only task that touches the journal. */
static void storage_worker(void *arg) {
    (void)arg;
    request_t req;
    for (;;) {
        if (xQueueReceive(inbox, &req, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        if (req.op == OBSERVE) {
            ewids_log_step(&journal, &req.window, EWIDS_WINDOW_US / 1000U);
        } else if (req.op == SHOW_STATUS) {
            printf("@EWIDS_EVT:{\"evt\":\"LOG_STATUS\",\"writable\":%d,\"slots\":%" PRIu32
                   ",\"newest\":%" PRIu32 ",\"open\":%d,\"dropped\":%" PRIu32 ",\"errors\":%" PRIu32
                   ",\"quiet_ms\":%u,\"boot\":%" PRIu32 ",\"now_ms\":%" PRId64 "}\n",
                   journal.writable, journal.capacity, journal.newest, journal.open, (uint32_t)dropped,
                   journal.errors, EWIDS_LOG_QUIET_MS, journal.boot_id, esp_timer_get_time() / 1000);
            fflush(stdout);
        } else {
            show_record(req.sequence);
            fflush(stdout);
        }
    }
}

void ewids_alert_store_start(void) {
    if (!ewids_alert_partition_init(&journal, esp_random())) {
        puts("[EWIDS] Alert log unavailable. Monitoring remains active.");
        return;
    }
    inbox = xQueueCreate(16, sizeof(request_t));
    if (!inbox || xTaskCreate(storage_worker, "ewids_log", 4096, NULL, 2, NULL) != pdPASS) {
        if (inbox) {
            vQueueDelete(inbox);
        }
        inbox = NULL;
        puts("[EWIDS] Alert storage worker unavailable.");
    }
}

/* Put a request into the queue without waiting. */
static bool submit(request_t req) { return inbox && xQueueSend(inbox, &req, 0) == pdTRUE; }

void ewids_alert_store_window(ewids_log_window_t w) {
    w.missed = dropped;
    if (!submit((request_t){.op = OBSERVE, .window = w}) && inbox) {
        ++dropped;
    }
}

void ewids_alert_store_query(uint32_t sequence, bool status) {
    if (!submit((request_t){.op = status ? SHOW_STATUS : READ_RECORD, .sequence = sequence})) {
        puts(inbox ? "@EWIDS_EVT:{\"evt\":\"LOG_BUSY\"}" : "@EWIDS_EVT:{\"evt\":\"LOG_UNAVAILABLE\"}");
        fflush(stdout);
    }
}
