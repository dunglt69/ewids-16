#include "alert_store.h"
#include "ewids_engine.h"
#include "esp_random.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include <inttypes.h>
#include <stdio.h>

typedef enum { OBSERVE, FINISH, SHOW_STATUS, READ_RECORD } command_t;
typedef struct {
    uint64_t value;
    const char* tag; /* static engine label only, never an RX buffer pointer */
    float score;
    uint32_t dropped;
    command_t op;
    uint8_t channel;
} request_t;

/* Only the monitor task submits requests. The worker owns all flash state. */
static QueueHandle_t inbox;
static uint32_t dropped;
static ewids_alert_log_t journal;

static void show_record(uint64_t sequence) {
    if (!sequence) sequence = journal.newest;
    ewids_log_record_t r;
    ewids_log_state_t state = ewids_log_get(&journal, sequence, &r);
    if (state == EWIDS_LOG_MISSING) {
        puts("@EWIDS_EVT:{\"evt\":\"LOG_MISSING\"}");
        return;
    }
    const char* status = state == EWIDS_LOG_COMPLETE ? "closed" :
                         state == EWIDS_LOG_OPEN ? "open" : "incomplete";
    char summary[212] = "";
    if (state != EWIDS_LOG_INCOMPLETE) {
        snprintf(summary, sizeof(summary),
                 ",\"last_ms\":%" PRIu64 ",\"hits\":%" PRIu32 ",\"bursts\":%" PRIu32
                 ",\"peak\":%.4g,\"channels\":%u,\"kinds\":%u,\"dropped_total\":%" PRIu32,
                 r.end.last_ms, r.end.hits, r.end.bursts, (double)r.end.peak_score,
                 (unsigned)r.end.channels, (unsigned)r.end.kinds, r.end.missed);
    }
    printf("@EWIDS_EVT:{\"evt\":\"LOG_RECORD\",\"id\":%" PRIu64
           ",\"state\":\"%s\",\"boot\":%" PRIu32 ",\"first_ms\":%" PRIu64
           ",\"ch\":%u,\"tag\":\"%s\",\"score\":%.4g%s}\n",
           sequence, status, r.start.boot_id, r.start.first_ms, (unsigned)r.start.channel,
           ewids_log_kind(r.start.kind), (double)r.start.first_score, summary);
}

static void storage_worker(void* arg) {
    (void)arg;
    request_t req;
    for (;;) {
        if (xQueueReceive(inbox, &req, portMAX_DELAY) != pdTRUE) continue;
        if (req.op == OBSERVE) {
            ewids_log_step(&journal, req.value, EWIDS_WINDOW_US / 1000U,
                           req.channel, req.tag, req.score, req.dropped);
        } else if (req.op == FINISH) {
            ewids_log_close(&journal);
        } else if (req.op == SHOW_STATUS) {
            printf("@EWIDS_EVT:{\"evt\":\"LOG_STATUS\",\"writable\":%d,\"slots\":%" PRIu32
                   ",\"newest\":%" PRIu64 ",\"open\":%d,\"dropped\":%" PRIu32
                   ",\"errors\":%" PRIu32 ",\"quiet_ms\":%u}\n",
                   journal.writable, journal.capacity, journal.newest, journal.open,
                   req.dropped, journal.errors, EWIDS_LOG_QUIET_MS);
            fflush(stdout);
        } else {
            show_record(req.value);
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
        if (inbox) vQueueDelete(inbox);
        inbox = NULL;
        puts("[EWIDS] Alert storage worker unavailable.");
    }
}

static bool submit(request_t req) {
    if (!inbox) return false;
    req.dropped = dropped;
    if (xQueueSend(inbox, &req, 0) == pdTRUE) return true;
    if (req.op == OBSERVE || req.op == FINISH) ++dropped;
    return false;
}

void ewids_alert_store_window(uint64_t start_us, uint8_t channel, const char* tag, float score) {
    submit((request_t){ .op = OBSERVE, .value = start_us / 1000U,
                        .channel = channel, .tag = tag, .score = score });
}

void ewids_alert_store_finish(void) {
    submit((request_t){.op = FINISH});
}

void ewids_alert_store_query(uint64_t sequence, bool status) {
    if (!submit((request_t){.op = status ? SHOW_STATUS : READ_RECORD, .value = sequence})) {
        puts(inbox ? "@EWIDS_EVT:{\"evt\":\"LOG_BUSY\"}" :
                     "@EWIDS_EVT:{\"evt\":\"LOG_UNAVAILABLE\"}");
        fflush(stdout);
    }
}
