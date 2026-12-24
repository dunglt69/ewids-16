/* The alarm journal as a task of its own, so that slow flash never delays the monitor. */
#pragma once

#include "alert_log.h"

/* Use the flash partition "alert_log", or NVS on a board without it. */
bool ewids_alert_partition_init(ewids_alert_log_t *log, uint32_t boot);
void ewids_alert_store_start(void);
/* Hand over one window. Never waits. A window that finds the queue full is counted as missed. */
void ewids_alert_store_window(ewids_log_window_t w);
/* Print the state of the log, or one record. Sequence 0 means the newest. */
void ewids_alert_store_query(uint32_t sequence, bool status);
