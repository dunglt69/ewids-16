/* The learned model in NVS, the small key-value store in flash. */
#include "site_store.h"
#include "nvs.h"

/* The key carries the layout version. Change it whenever ewids_site_t or a feature definition changes. */
#define KEY "site8"

bool ewids_site_load(ewids_site_t *site) {
    nvs_handle_t nvs;
    size_t size = sizeof(*site);
    if (nvs_open("ewids_site", NVS_READONLY, &nvs) != ESP_OK) {
        return false;
    }
    const bool ok = nvs_get_blob(nvs, KEY, site, &size) == ESP_OK && size == sizeof(*site);
    nvs_close(nvs);
    return ok;
}

bool ewids_site_save(const ewids_site_t *site) {
    nvs_handle_t nvs;
    if (nvs_open("ewids_site", NVS_READWRITE, &nvs) != ESP_OK) {
        return false;
    }
    const bool ok = nvs_set_blob(nvs, KEY, site, sizeof(*site)) == ESP_OK && nvs_commit(nvs) == ESP_OK;
    nvs_close(nvs);
    return ok;
}
