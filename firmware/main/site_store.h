/* What the board learned about its site, kept in NVS across restarts. */
#pragma once

#include "ewids_model.h"

typedef struct {
    ewids_model_t model;
    ewids_known_t known; /* access points that carry the name of the network */
    ewids_network_t network;
    char name[33]; /* of the protected network, for the display and for finding it again */
    uint8_t channel;
} ewids_site_t;

bool ewids_site_load(ewids_site_t *site);
bool ewids_site_save(const ewids_site_t *site);
