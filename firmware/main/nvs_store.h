#ifndef EWIDS_NVS_STORE_H
#define EWIDS_NVS_STORE_H

#include <stdbool.h>
#include "ewids_engine.h"

/* Versioned independently from the calibration profile. No identifiers,
 * timestamps or packet contents are retained. NVS checks blob integrity. */
typedef struct {
    uint32_t seen_flags;
    uint32_t last_flags;
    uint32_t settled;
    uint16_t clean;
    uint16_t bad;
    uint16_t target;
    uint8_t channel;
    uint8_t restored;
} ewids_reject_info_t;

bool ewids_nvs_load_reject(ewids_reject_info_t* info);
bool ewids_nvs_save_reject(const ewids_reject_info_t* info);
void ewids_nvs_init(void);
bool ewids_nvs_load_profile(ewids_dsp_ctx_t* ctx);
bool ewids_nvs_save_profile(const ewids_dsp_ctx_t* ctx);
bool ewids_nvs_erase_profile(void);

#endif /* EWIDS_NVS_STORE_H */
