#ifndef EWIDS_ALERT_STORE_H
#define EWIDS_ALERT_STORE_H

#include "alert_log.h"

bool ewids_alert_partition_init(ewids_alert_log_t* log, uint32_t boot);
void ewids_alert_store_start(void);
void ewids_alert_store_window(uint64_t start_us, uint8_t channel, const char* tag, float score);
void ewids_alert_store_finish(void);
void ewids_alert_store_query(uint64_t sequence, bool status);

#endif
