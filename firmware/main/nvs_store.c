#include "nvs_store.h"
#include "esp_log.h"
#include "nvs.h"
#include "nvs_flash.h"

#define EWIDS_NVS_NAMESPACE "ewids_cal"
/* Stable key for replacement in place. The blob header determines compatibility. */
#define EWIDS_NVS_KEY       "profile_fp32"

static ewids_nvs_cal_blob_t s_blob_buf;

void ewids_nvs_init(void) {
    esp_err_t ret = nvs_flash_init();
    if (ret != ESP_OK) ESP_LOGE("ewids_nvs", "Calibration storage unavailable: %s", esp_err_to_name(ret));
}

bool ewids_nvs_load_profile(ewids_dsp_ctx_t* ctx) {
    if (!ctx) return false;
    nvs_handle_t h;
    if (nvs_open(EWIDS_NVS_NAMESPACE, NVS_READONLY, &h) != ESP_OK) {
        return false;
    }
    size_t sz = sizeof(s_blob_buf);
    esp_err_t err = nvs_get_blob(h, EWIDS_NVS_KEY, &s_blob_buf, &sz);
    nvs_close(h);
    if (err != ESP_OK || sz != sizeof(s_blob_buf)) {
        return false;
    }
    return ewids_import_nvs_blob(ctx, &s_blob_buf);
}

bool ewids_nvs_save_profile(const ewids_dsp_ctx_t* ctx) {
    if (!ctx) return false;
    nvs_handle_t h;
    if (nvs_open(EWIDS_NVS_NAMESPACE, NVS_READWRITE, &h) != ESP_OK) {
        return false;
    }
    ewids_export_nvs_blob(ctx, &s_blob_buf);
    esp_err_t err = nvs_set_blob(h, EWIDS_NVS_KEY, &s_blob_buf, sizeof(s_blob_buf));
    if (err == ESP_OK) {
        err = nvs_commit(h);
    }
    nvs_close(h);
    return (err == ESP_OK);
}

bool ewids_nvs_erase_profile(void) {
    nvs_handle_t h;
    if (nvs_open(EWIDS_NVS_NAMESPACE, NVS_READWRITE, &h) != ESP_OK) {
        return false;
    }
    esp_err_t err = nvs_erase_key(h, EWIDS_NVS_KEY);
    if (err == ESP_OK) {
        err = nvs_commit(h);
    }
    nvs_close(h);
    return err == ESP_OK || err == ESP_ERR_NVS_NOT_FOUND;
}
