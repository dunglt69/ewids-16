#include "monitor.h"
#include "alert_io.h"
#include "alert_store.h"
#include "device_info.h"
#include "esp_app_desc.h"
#include "esp_cpu.h"
#include "esp_heap_caps.h"
#include "esp_random.h"
#include "esp_task_wdt.h"
#include "esp_timer.h"
#include "ewids_model.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "oled_ui.h"
#include "site_store.h"
#include "wifi_sniffer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define AWAKE_US (CONFIG_EWIDS_OLED_WAKE_SECONDS * 1000000LL)
#define LONG_PRESS_US 3000000LL
#define LOST_US 5000000LL    /* an access point sends ten beacons per second */
#define SEARCH_US 10000000LL /* between two searches for a lost access point */
#define VISIT_EVERY_US                                                                                     \
    750000U                 /* three windows between two visits, a round over all channels takes 10 s      \
                             */
#define VISIT_US 102400U    /* one beacon interval, so the rhythm of our own beacons goes on unbroken */
#define VISIT_STEP 5        /* channels. Neighbours overlap, so a strong copy is often heard early */
#define FEWEST_WINDOWS 120U /* learning goes on until so many windows held a frame */
#define LATE_US 1000U       /* a frame of the finished window may still be on its way from the receiver */
#define LEARNED_ALL 100     /* percent */
#define CLOCK_IS_SET 1700000000 /* any earlier time means that nobody told the board the time */

ewids_requests_t ewids_requests;

static ewids_queue_t queue;   /* from the receiver to this task */
static ewids_channel_t state; /* senders, clocks and rhythms of the network */
static ewids_window_t window; /* the window that is being filled */
static ewids_site_t site;     /* the protected network and its model */
static bool have_model;
static int64_t last_heard, last_search;
static uint64_t next_visit_us;
static float temperature = NAN;

/* The learning time. A random sample of its windows is kept, so a longer time needs no more memory. */
static struct {
    ewids_sums_t *rows; /* the sample, NULL while monitoring */
    void *scratch;      /* for the fit, taken at the start so that it cannot fail after the learning time */
    uint32_t windows;   /* windows with frames heard so far */
    int64_t start, end;
} lesson;

static struct {
    ewids_watch_t watch;
    uint64_t since_ms; /* when the present event began */
    int cause;         /* feature farthest from normal in the latest abnormal window */
} alarm;

/* Result of one window. */
typedef struct {
    float x[EWIDS_DIM];
    float score;
    int cause;
    bool heard; /* the window holds at least one frame */
    bool hit;   /* its score is above the threshold */
    uint32_t score_cycles;
} verdict_t;

static bool learning(void) { return lesson.rows != NULL; }

/* ---------------------------------------------------------------- choosing the network */

static ewids_access_point_t nearby[32];

/* Go back to the channel of the protected network. What was heard before the gap is forgotten. */
static void listen(void) {
    ewids_sniffer_listen(&site.network, site.channel);
    while (ewids_queue_peek(&queue)) {
        ewids_queue_pop(&queue);
    }
    ewids_channel_visit(&state);
    ewids_window_begin(&window, (uint64_t)esp_timer_get_time());
}

static unsigned scan(void) {
    esp_task_wdt_reset(); /* a scan takes 3.6 s, and two may follow each other */
    const unsigned count = ewids_sniffer_scan(nearby, sizeof(nearby) / sizeof(nearby[0]));
    last_search = esp_timer_get_time();
    return count;
}

/* The strongest of the access points just heard, with this name unless it is empty. */
static const ewids_access_point_t *strongest(const char *name, unsigned count) {
    const ewids_access_point_t *best = NULL;
    for (unsigned i = 0; i < count; ++i) {
        if ((!name[0] || !strcmp(nearby[i].name, name)) && (!best || nearby[i].rssi > best->rssi)) {
            best = &nearby[i];
        }
    }
    return best;
}

/* The access point that is protected now. If it is not heard, the strongest one with its name. */
static const ewids_access_point_t *present(unsigned count) {
    for (unsigned i = 0; i < count; ++i) {
        if (nearby[i].network.bssid == site.network.bssid) {
            return &nearby[i];
        }
    }
    return strongest(site.name, count);
}

static void show_network(int rssi) { printf("@NETWORK,%u,%d,%s\n", site.channel, rssi, site.name); }

/* List every access point in reach, one line each. Several lines with one name are several access points.
 */
static void show_nearby(void) {
    const unsigned count = scan();
    if (site.name[0]) {
        listen();
    }
    for (unsigned i = 0; i < count; ++i) {
        printf("@AP,%u,%d,%u,%s\n", nearby[i].channel, nearby[i].rssi, nearby[i].security, nearby[i].name);
    }
    printf("@SCAN,%u\n", count);
}

/* The access point is silent. It may have moved to another channel. */
static void search(void) {
    const ewids_access_point_t *ap = present(scan());
    if (ap && ap->channel != site.channel) {
        site.channel = ap->channel;
        state.elsewhere_until_us = 0; /* a visit may have met it there already */
    }
    listen();
}

/* Where to listen next: all channels in turn. A channel on which a copy was heard is visited until the copy
 * is gone. */
static uint8_t next_visit(void) {
    static uint8_t channel = 1;
    if (window.start_us < state.elsewhere_until_us) {
        return state.elsewhere_channel;
    }
    do {
        channel = (uint8_t)((channel + VISIT_STEP - 1) % EWIDS_CHANNELS + 1);
    } while (channel == site.channel);
    return channel;
}

/* Leave the channel for a moment and listen for the name of our network on another one. A copy of the
 * network usually runs on a channel of its own and would never be heard otherwise. The time away is cut
 * out: the next window starts at `back`. What arrives while the receiver returns belongs to it. */
static void visit_another_channel(void) {
    const uint8_t channel = next_visit();
    const uint64_t back = window.start_us + VISIT_US;
    ewids_sniffer_tune(channel);
    while ((uint64_t)esp_timer_get_time() < back) {
        if (!ewids_oled_poll()) {
            vTaskDelay(pdMS_TO_TICKS(2));
        }
    }
    ewids_sniffer_tune(site.channel);
    const ewids_frame_t *f;
    while ((f = ewids_queue_peek(&queue)) && f->t_us < back) {
        if (f->channel == channel) {
            ewids_elsewhere(&state, f, site.network.bssid, site.channel, learning());
        }
        ewids_queue_pop(&queue);
    }
    ewids_window_begin(&window, back);
    next_visit_us = back + VISIT_EVERY_US;
}

/* ---------------------------------------------------------------- learning */

static void stop_learning(void) {
    free(lesson.rows);
    free(lesson.scratch);
    lesson.rows = lesson.scratch = NULL;
}

/* Take the network with this name and start to learn it. Without a name, take the present one if it can be
 * heard, or else the strongest one. The model in flash stays until the new one is ready. */
static void protect(const char *name, unsigned minutes) {
    const unsigned count = scan();
    const ewids_access_point_t *ap = name[0] ? strongest(name, count) : present(count);
    if (!ap && !name[0]) {
        ap = strongest("", count);
    }
    if (ap && !lesson.rows) {
        lesson.rows = malloc(CONFIG_EWIDS_LEARN_ROWS * sizeof(*lesson.rows));
        lesson.scratch = malloc(EWIDS_LEARN_BYTES(CONFIG_EWIDS_LEARN_ROWS));
        if (!lesson.rows || !lesson.scratch) {
            stop_learning();
        }
    }
    if (!ap || !lesson.rows) {
        puts(ap ? "[EWIDS] Not enough memory to learn" : "[EWIDS] Network not found");
        if (site.name[0]) {
            listen();
        } else {
            ewids_window_begin(&window, (uint64_t)last_search);
        }
        return;
    }
    site.network = ap->network;
    site.channel = ap->channel;
    memcpy(site.name, ap->name, sizeof(site.name));
    ewids_channel_init(&state);
    memset(&alarm, 0, sizeof(alarm));
    listen();
    lesson.windows = 0;
    lesson.start = last_heard = esp_timer_get_time();
    lesson.end = lesson.start + minutes * 60000000LL;
    printf("[EWIDS] Learning for %u minutes. Use the network as usual.\n", minutes);
    show_network(ap->rssi);
}

/* Progress of the learning time in percent. It follows the clock. */
static int learned_percent(void) {
    const int64_t part = LEARNED_ALL * (esp_timer_get_time() - lesson.start) / (lesson.end - lesson.start);
    return part < LEARNED_ALL ? (int)part : LEARNED_ALL;
}

/* Fit the model and store it. If that fails, go back to the model in flash. */
static void finish_learning(void) {
    static ewids_model_t model;
    const int rows =
        (int)(lesson.windows < CONFIG_EWIDS_LEARN_ROWS ? lesson.windows : CONFIG_EWIDS_LEARN_ROWS);
    const int64_t start = esp_timer_get_time();
    const int used = ewids_learn(lesson.rows, rows, lesson.scratch, &model);
    const int64_t elapsed = esp_timer_get_time() - start;
    stop_learning();
    bool saved = false;
    if (used) {
        site.model = model;
        site.known = state.known;
        have_model = true;
        saved = ewids_site_save(&site);
    } else {
        have_model = ewids_site_load(&site);
        state.known = site.known;
    }
    /* Success, windows heard, time, threshold, stored, windows kept, of these used, access points of this
     * name. */
    printf("@LEARNED,%d,%u,%lld,%.6f,%d,%d,%d,%u\n", used > 0, (unsigned)lesson.windows, elapsed,
           (double)site.model.threshold, saved, rows, used, (unsigned)state.known.count);
    listen(); /* frames were lost during the fit */
}

/* Keep the finished window for learning, or drop it by chance. */
static void learn_window(void) {
    const int row = ewids_sample_row(lesson.windows++, CONFIG_EWIDS_LEARN_ROWS, esp_random());
    if (row >= 0) {
        lesson.rows[row] = window.sums;
    }
}

/* ---------------------------------------------------------------- display, button and messages */

typedef struct {
    int64_t awake_until;
    int64_t pressed_at; /* zero while the button is up, negative once a long press was handled */
} panel_t;

/* Somebody touched the device. Look for a display that was plugged in meanwhile. */
static void wake(panel_t *p, int64_t now) {
    p->awake_until = now + AWAKE_US;
    ewids_oled_connect();
}

/* A short press switches the display on. Holding the button for three seconds starts to learn. */
static void read_button(panel_t *p, int64_t now) {
    if (ewids_io_read_button()) {
        p->pressed_at = 0;
    } else if (!p->pressed_at) {
        p->pressed_at = now;
        wake(p, now);
    } else if (p->pressed_at > 0 && now - p->pressed_at >= LONG_PRESS_US) {
        p->pressed_at = -1;
        wake(p, now);
        protect("", CONFIG_EWIDS_LEARN_MINUTES);
    }
}

static void draw(const panel_t *p, int64_t now, bool lost) {
    if (now >= p->awake_until) {
        ewids_oled_sleep();
        return;
    }
    char degrees[24] = "TEMPERATURE: --";
    if (isfinite(temperature)) {
        snprintf(degrees, sizeof(degrees), "TEMPERATURE: %.1f C", (double)temperature);
    }
    if (lost) {
        ewids_oled_show("EWIDS-16", "NO SIGNAL", -1, site.name, degrees);
    } else if (learning()) {
        ewids_oled_show("EWIDS-16", "LEARNING", learned_percent(), "", site.name);
    } else if (!have_model) {
        ewids_oled_show("EWIDS-16", "NO MODEL", -1, "HOLD BOOT TO LEARN", "");
    } else if (alarm.watch.on) {
        ewids_oled_show("EWIDS-16", "STATUS: ALARM", -1, ewids_feature_name(alarm.cause), degrees);
    } else {
        ewids_oled_show("EWIDS-16", "STATUS: NORMAL", -1, site.name, degrees);
    }
}

/* Blue while learning, green when all is well, red during an alarm, orange without a signal or a model. */
static void show_light(bool lost) {
    if (lost || (!learning() && !have_model)) {
        ewids_io_set_rgb(14, 5, 0);
    } else if (learning()) {
        ewids_io_set_rgb(0, 0, 12);
    } else {
        ewids_io_set_rgb(alarm.watch.on ? 40 : 0, alarm.watch.on ? 0 : 8, 0);
    }
}

static void print_status(bool lost, int rssi) {
    const char *name = lost         ? "no signal"
                       : learning() ? "learning"
                       : have_model ? "monitoring"
                                    : "no model";
    printf("@STATUS,EWIDS-16,%u,%u,%u,%s,%d,%.6f,%u,%d,%u,%s\n", ewids_oled_is_ready(),
           ewids_oled_is_awake(), ewids_io_buzzer_ready(), name,
           learning() ? learned_percent() : LEARNED_ALL, (double)site.model.threshold, site.channel,
           LEARNED_ALL, ewids_requests.mute, esp_app_get_description()->version);
    if (site.name[0]) {
        show_network(rssi);
    }
}

/* One line per window for the web page and for `tools/record_device.py`. The evidence is 1 only during an
 * alarm. */
static void print_window(const verdict_t *v, uint32_t index, uint32_t feature_cycles) {
    flockfile(stdout);
    printf("@LIVE,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%.2f,%d,%.6g,%d,%d,%.3f", (unsigned)index,
           site.channel, (unsigned)ewids_sniffer_take_received(), (unsigned)window.frames,
           (unsigned)queue.dropped, (unsigned)ewids_sniffer_take_cycles(), (unsigned)feature_cycles,
           (unsigned)v->score_cycles,
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT),
           ewids_oled_is_ready(), ewids_oled_is_awake(), (double)temperature, learning(), (double)v->score,
           v->hit, v->cause, alarm.watch.on ? 1.0 : fmin(0.999, (double)(alarm.watch.level / EWIDS_ALARM)));
    for (int i = 0; i < EWIDS_DIM; ++i) {
        printf(",%.7g", (double)v->x[i]);
    }
    printf("\n");
    funlockfile(stdout);
}

/* Carry out what the console asked for. */
static void serve_requests(panel_t *panel, int64_t now, bool lost, int rssi) {
    if (atomic_exchange(&ewids_requests.wake, false)) {
        wake(panel, now);
    }
    if (atomic_exchange(&ewids_requests.scan, false)) {
        show_nearby();
    }
    if (ewids_requests.learn_minutes) {
        protect(ewids_requests.network, ewids_requests.learn_minutes);
        ewids_requests.learn_minutes = 0;
    }
    if (atomic_exchange(&ewids_requests.status, false)) {
        print_status(lost, rssi);
    }
    if (atomic_exchange(&ewids_requests.device, false)) {
        ewids_print_device(temperature);
    }
}

/* ---------------------------------------------------------------- scoring and alarm */

/* Features and score of the finished window. */
static verdict_t judge_window(void) {
    verdict_t v = {.heard = ewids_window_end(&window, &state)};
    if (v.heard && have_model && !learning()) {
        ewids_features(&window.sums, &site.model.usual, v.x);
        const uint32_t start = esp_cpu_get_cycle_count();
        v.score = ewids_score(&site.model, v.x, &v.cause);
        v.score_cycles = esp_cpu_get_cycle_count() - start;
        v.hit = v.score > site.model.threshold;
    }
    return v;
}

/* Clock time of a moment since the start, or zero when the time is not known. */
static uint32_t clock_time(uint64_t since_ms) {
    const time_t now = time(NULL);
    return now < CLOCK_IS_SET ? 0
                              : (uint32_t)(now - (time_t)(esp_timer_get_time() / 1000 - since_ms) / 1000);
}

/* Follow the event and hand the window to the journal, which closes its record after a quiet time. While
 * learning no window is abnormal. Returns true in the moment an alarm starts. */
static bool update_alarm(const verdict_t *v) {
    const uint64_t start_ms = window.start_us / 1000;
    const bool was_on = alarm.watch.on;
    if (ewids_watch(&alarm.watch, v->hit ? v->score - site.model.threshold : -1.0f)) {
        alarm.since_ms = start_ms;
    }
    if (v->hit) {
        alarm.cause = v->cause;
    }
    ewids_alert_store_window(
        (ewids_log_window_t){.start_ms = start_ms,
                             .since_ms = alarm.since_ms,
                             .unix_s = clock_time(alarm.since_ms),
                             .score = v->score,
                             .cause = alarm.watch.on && v->hit ? v->cause : EWIDS_LOG_NO_ALERT,
                             .channel = site.channel});
    return alarm.watch.on && !was_on;
}

/* ---------------------------------------------------------------- main loop */

/* Add the frames that arrived to the present window. Returns the CPU cycles spent. */
static uint32_t read_frames(int *rssi) {
    const uint64_t end = window.start_us + EWIDS_WINDOW_US;
    const uint32_t start = esp_cpu_get_cycle_count();
    const ewids_frame_t *f;
    while ((f = ewids_queue_peek(&queue)) && f->t_us < end) {
        if (f->t_us >= window.start_us && f->channel == site.channel) {
            ewids_window_add(&window, &state, f, learning());
            *rssi = f->ta == site.network.bssid ? f->rssi : *rssi;
        }
        ewids_queue_pop(&queue);
    }
    return esp_cpu_get_cycle_count() - start;
}

void ewids_monitor_task(void *unused) {
    (void)unused;
    panel_t panel = {.awake_until = esp_timer_get_time() + AWAKE_US};
    ESP_ERROR_CHECK(esp_task_wdt_add(NULL)); /* a loop that hangs restarts the board */
    ewids_channel_init(&state);
    ewids_sniffer_start(&queue);
    have_model = ewids_site_load(&site);
    if (have_model) {
        state.known = site.known;
        listen();
    } else {
        memset(&site, 0, sizeof(site));
        protect("", CONFIG_EWIDS_LEARN_MINUTES);
    }
    last_heard = esp_timer_get_time();

    int rssi = 0; /* of the access point */
    uint32_t index = 0, feature_cycles = 0;
    for (;;) {
        feature_cycles += read_frames(&rssi);
        int64_t now = esp_timer_get_time();
        const bool lost = now - last_heard > LOST_US;
        read_button(&panel, now);
        serve_requests(&panel, now, lost, rssi);
        if (lost && now - last_search > SEARCH_US) {
            if (site.name[0]) {
                search();
            } else {
                protect("", CONFIG_EWIDS_LEARN_MINUTES);
            }
        }
        now = esp_timer_get_time();
        if ((uint64_t)now < window.start_us + EWIDS_WINDOW_US + LATE_US) { /* the window is not over */
            if (!ewids_oled_poll()) {
                vTaskDelay(pdMS_TO_TICKS(2));
            }
            continue;
        }
        esp_task_wdt_reset();

        const uint32_t start = esp_cpu_get_cycle_count();
        const verdict_t v = judge_window();
        feature_cycles += esp_cpu_get_cycle_count() - start - v.score_cycles;
        if (v.heard) {
            last_heard = now;
        }
        const bool started = update_alarm(&v);
        if (started) {
            wake(&panel, now);
        }
        ewids_io_set_buzzer(alarm.watch.on && !ewids_requests.mute);
        show_light(lost);
        if (!ewids_io_read_die_temp_c(&temperature)) {
            temperature = NAN;
        }
        draw(&panel, now, lost);
        if (ewids_requests.telemetry) {
            print_window(&v, index, feature_cycles);
        }
        ++index;
        feature_cycles = 0;
        if (learning() && v.heard) {
            learn_window();
        }
        if (learning() && now >= lesson.end && lesson.windows >= FEWEST_WINDOWS) {
            finish_learning();
            wake(&panel, esp_timer_get_time());
            continue;
        }
        /* The next window follows without a gap, except for a visit to another channel. */
        ewids_window_begin(&window, window.start_us + EWIDS_WINDOW_US);
        if (site.name[0] && !lost && window.start_us >= next_visit_us) {
            visit_another_channel();
        }
    }
}
