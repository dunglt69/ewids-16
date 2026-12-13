#ifndef EWIDS_NVS_STORE_H
#define EWIDS_NVS_STORE_H

#include <stdbool.h>
#include "ewids_engine.h"

void ewids_nvs_init(void);
bool ewids_nvs_load_profile(ewids_dsp_ctx_t* ctx);
bool ewids_nvs_save_profile(const ewids_dsp_ctx_t* ctx);
bool ewids_nvs_erase_profile(void);

#endif /* EWIDS_NVS_STORE_H */
