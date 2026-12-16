#include "nvs_store.h"
#include "esp_log.h"
#include "nvs.h"
#include "nvs_flash.h"

#define EWIDS_NVS_NAMESPACE "ewids_cal"
/* Stable key for replacement in place. The blob header determines compatibility. */
#define EWIDS_NVS_KEY       "profile_fp32"

#define EWIDS_REJECT_KEY "last_reject_v1"
_Static_assert(sizeof(ewids_reject_info_t) == 20, "Update the diagnostic key if layout changes");

static ewids_nvs_cal_blob_t s_blob_buf;

static bool valid_reject(const ewids_reject_info_t* info) {
    const uint32_t limit = info->target / 10U;
    return info->target >= 8U && info->clean < info->target &&
           info->bad == (limit < 3U ? 3U : limit) &&
           info->channel >= 1U && info->channel <= 14U && info->restored <= 1U &&
           info->last_flags && info->seen_flags < EWIDS_UNCLEAN_NO_VALID_RX &&
           !(info->last_flags & ~info->seen_flags);
}

bool ewids_nvs_load_reject(ewids_reject_info_t* info) {
    nvs_handle_t h;
    if (!info || nvs_open(EWIDS_NVS_NAMESPACE, NVS_READONLY, &h) != ESP_OK) return false;
    ewids_reject_info_t tmp;
    size_t size = sizeof(tmp);
    esp_err_t err = nvs_get_blob(h, EWIDS_REJECT_KEY, &tmp, &size);
    nvs_close(h);
    if (err != ESP_OK || size != sizeof(tmp) || !valid_reject(&tmp)) return false;
    *info = tmp;
    return true;
}

bool ewids_nvs_save_reject(const ewids_reject_info_t* info) {
    nvs_handle_t h;
    if (!info || !valid_reject(info) ||
        nvs_open(EWIDS_NVS_NAMESPACE, NVS_READWRITE, &h) != ESP_OK) return false;
    esp_err_t err = nvs_set_blob(h, EWIDS_REJECT_KEY, info, sizeof(*info));
    if (err == ESP_OK) err = nvs_commit(h);
    nvs_close(h);
    return err == ESP_OK;
}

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
    esp_err_t profile = nvs_erase_key(h, EWIDS_NVS_KEY);
    esp_err_t reject = nvs_erase_key(h, EWIDS_REJECT_KEY);
    bool ok = (profile == ESP_OK || profile == ESP_ERR_NVS_NOT_FOUND) &&
              (reject == ESP_OK || reject == ESP_ERR_NVS_NOT_FOUND);
    if (ok) ok = nvs_commit(h) == ESP_OK;
    nvs_close(h);
    return ok;
}
