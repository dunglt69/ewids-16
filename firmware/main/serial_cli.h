#ifndef EWIDS_SERIAL_CLI_H
#define EWIDS_SERIAL_CLI_H

#include <stdbool.h>
#include <stdint.h>
#include "ewids_engine.h"

typedef enum {
    EWIDS_MODE_LIVE_RF     = 0,
    EWIDS_MODE_REPLAY_UART = 1
} ewids_run_mode_t;

typedef struct {
    void (*on_mode_live)(void);
    void (*on_mode_replay)(void);
    void (*on_replay_reset)(void);
    void (*on_replay_cal)(uint32_t target_wins);
    void (*on_replay_window)(const float x16[EWIDS_DIM], uint32_t win_id);
    void (*on_cal_request)(uint32_t target_wins);
    void (*on_nvs_erase)(void);
    void (*on_set_hop)(bool enabled);
    void (*on_set_channel)(uint8_t ch);
    void (*on_set_dwell)(uint8_t dwell_wins);
    void (*on_set_oled)(bool always_on);
    void (*on_set_telemetry)(bool enabled);
    void (*on_set_siren)(uint8_t style);
    void (*on_mute)(void);
    void (*on_buzz_test)(void);
    void (*on_wake)(void);
    void (*on_status)(void);
    void (*on_log)(uint64_t sequence, bool status);
} ewids_cli_callbacks_t;

void ewids_cli_poll(const ewids_cli_callbacks_t* cb);
void ewids_cli_dispatch_line(char* cmd, const ewids_cli_callbacks_t* cb);
bool ewids_console_tx_ready(void);

#endif /* EWIDS_SERIAL_CLI_H */
