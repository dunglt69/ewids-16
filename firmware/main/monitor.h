/* The main task. It receives the frames of one network, learns what is normal, scores every window of 250
 * ms, and raises the alarm. */
#pragma once

#include <stdatomic.h>
#include <stdbool.h>

/* Requests from the serial console. The console sets them, the monitor carries them out and clears them. */
typedef struct {
    atomic_bool telemetry; /* print every window */
    atomic_bool mute;      /* no sound */
    atomic_bool wake;      /* switch the display on */
    atomic_bool scan;      /* list the networks nearby */
    atomic_bool status;
    atomic_bool device;
    char network[33];          /* name of the network to protect, empty for the present or strongest one */
    atomic_uint learn_minutes; /* zero when nothing is asked. Set after `network` */
} ewids_requests_t;

extern ewids_requests_t ewids_requests;

/* Never returns. */
void ewids_monitor_task(void *unused);
