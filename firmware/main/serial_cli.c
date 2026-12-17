#include "serial_cli.h"
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef ESP_PLATFORM
#include "hal/uart_ll.h"
#include "hal/usb_serial_jtag_ll.h"
#include "soc/uart_struct.h"
#endif

bool ewids_console_tx_ready(void) {
#if defined(CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG)
    return (usb_serial_jtag_ll_txfifo_writable() != 0);
#else
    return true;
#endif
}

static bool parse_uint_arg(const char* arg, uint32_t min, uint32_t max, uint32_t* out) {
    if (!isdigit((unsigned char)*arg)) return false;
    errno = 0;
    char* end;
    const uintmax_t value = strtoumax(arg, &end, 10);
    if (errno || *end || value < min || value > max) return false;
    *out = (uint32_t)value;
    return true;
}

static void arg_error(void) {
    puts("@EWIDS_EVT:{\"evt\":\"CLI_ARG_ERR\"}");
    fflush(stdout);
}

void ewids_cli_dispatch_line(char* cmd, const ewids_cli_callbacks_t* cb) {
    if (!cmd || !cb) return;
    for (char* p = cmd; *p; ++p) {
        *p = (char)toupper((unsigned char)*p);
    }

    if (strncmp(cmd, "RWIN,", 5) == 0) {
        char* p    = &cmd[5];
        char* endp = NULL;
        errno = 0;
        uintmax_t wid = strtoumax(p, &endp, 10);
        float x16[EWIDS_DIM];
        int parsed = 0;
        if (isdigit((unsigned char)*p) && errno == 0 && wid <= UINT32_MAX && *endp == ',') {
            p = endp + 1;
            for (int fi = 0; fi < EWIDS_DIM; ++fi) {
                float v = strtof(p, &endp);
                if (endp == p || !isfinite(v)) break;
                x16[fi] = v;
                parsed++;
                if (fi + 1 < EWIDS_DIM) {
                    if (*endp != ',') break;
                    p = endp + 1;
                }
            }
        }
        if (parsed == EWIDS_DIM && *endp == '\0' && cb->on_replay_window) {
            cb->on_replay_window(x16, (uint32_t)wid);
        } else {
            printf("@EWIDS_EVT:{\"evt\":\"RWIN_PARSE_ERR\",\"parsed\":%d}\n", parsed);
            fflush(stdout);
        }
    } else if (strcmp(cmd, "MODE:REPLAY") == 0) {
        if (cb->on_mode_replay) cb->on_mode_replay();
    } else if (strcmp(cmd, "MODE:LIVE") == 0) {
        if (cb->on_mode_live) cb->on_mode_live();
    } else if (strcmp(cmd, "RRESET") == 0) {
        if (cb->on_replay_reset) cb->on_replay_reset();
    } else if (strcmp(cmd, "RCAL") == 0 || strncmp(cmd, "RCAL:", 5) == 0) {
        uint32_t w = 40U;
        if (cmd[4] && !parse_uint_arg(cmd + 5, 8U, UINT16_MAX, &w)) arg_error();
        else if (cb->on_replay_cal) cb->on_replay_cal(w);
    } else if (strcmp(cmd, "CAL") == 0 || strncmp(cmd, "CAL:", 4) == 0) {
        uint32_t w = 40U;
        if (cmd[3] && !parse_uint_arg(cmd + 4, 8U, UINT16_MAX, &w)) arg_error();
        else if (cb->on_cal_request) cb->on_cal_request(w);
    } else if (strcmp(cmd, "NVS:ERASE") == 0) {
        if (cb->on_nvs_erase) cb->on_nvs_erase();
    } else if (strcmp(cmd, "HOP:1") == 0 || strcmp(cmd, "HOP:ON") == 0) {
        if (cb->on_set_hop) cb->on_set_hop(true);
    } else if (strcmp(cmd, "HOP:0") == 0 || strcmp(cmd, "HOP:OFF") == 0) {
        if (cb->on_set_hop) cb->on_set_hop(false);
    } else if (strncmp(cmd, "CH:", 3) == 0) {
        uint32_t ch;
        if (!parse_uint_arg(cmd + 3, 1U, 13U, &ch)) arg_error();
        else if (cb->on_set_channel) cb->on_set_channel((uint8_t)ch);
    } else if (strncmp(cmd, "DWELL:", 6) == 0) {
        uint32_t dwell;
        if (!parse_uint_arg(cmd + 6, 1U, 40U, &dwell)) arg_error();
        else if (cb->on_set_dwell) cb->on_set_dwell((uint8_t)dwell);
    } else if (strcmp(cmd, "OLED:WAKE") == 0) {
        if (cb->on_wake) cb->on_wake();
    } else if (strcmp(cmd, "OLED:ON") == 0) {
        if (cb->on_set_oled) cb->on_set_oled(true);
    } else if (strcmp(cmd, "OLED:SLEEP") == 0) {
        if (cb->on_set_oled) cb->on_set_oled(false);
    } else if (strcmp(cmd, "TELEM:1") == 0 || strcmp(cmd, "TELEM:0") == 0) {
        if (cb->on_set_telemetry) cb->on_set_telemetry(cmd[6] == '1');
    } else if (strncmp(cmd, "SIREN:", 6) == 0) {
        uint32_t style;
        if (!parse_uint_arg(cmd + 6, 1U, 3U, &style)) arg_error();
        else if (cb->on_set_siren) cb->on_set_siren((uint8_t)style);
    } else if (strcmp(cmd, "MUTE") == 0) {
        if (cb->on_mute) cb->on_mute();
    } else if (strcmp(cmd, "BUZZ:TEST") == 0) {
        if (cb->on_buzz_test) cb->on_buzz_test();
    } else if (strcmp(cmd, "LOG:STATUS") == 0 || strcmp(cmd, "LOG:READ") == 0) {
        if (cb->on_log) cb->on_log(0, strcmp(cmd, "LOG:STATUS") == 0);
    } else if (strncmp(cmd, "LOG:READ:", 9) == 0) {
        char* end;
        errno = 0;
        uintmax_t id = strtoumax(cmd + 9, &end, 10);
        if (!isdigit((unsigned char)cmd[9]) || errno || !id || *end || id > UINT64_MAX) arg_error();
        else if (cb->on_log) cb->on_log((uint64_t)id, false);
    } else if (strcmp(cmd, "STATUS") == 0) {
        if (cb->on_status) cb->on_status();
    } else if (strcmp(cmd, "HELP") == 0) {
        printf("@EWIDS_EVT:{\"evt\":\"HELP\",\"cmds\":[\"STATUS\",\"LOG:STATUS\",\"LOG:READ[:ID]\",\"CAL[:N]\",\"NVS:ERASE\","
               "\"HOP:0|1\",\"CH:1..13\",\"DWELL:1..40\",\"OLED:ON|SLEEP|WAKE\",\"TELEM:0|1\","
               "\"SIREN:1..3\",\"MUTE\",\"BUZZ:TEST\",\"MODE:LIVE|REPLAY\",\"RCAL[:N]\",\"RRESET\",\"RWIN,...\"]}\n");
        fflush(stdout);
    } else {
        puts("@EWIDS_EVT:{\"evt\":\"CLI_UNKNOWN_CMD\"}");
        fflush(stdout);
    }
}

#ifdef ESP_PLATFORM
void ewids_cli_poll(const ewids_cli_callbacks_t* cb) {
    if (!cb) return;
    static char   cmd_buf[384];
    static size_t cmd_len = 0U;
    static bool discard_line = false;
    uint8_t rx_bytes[64];

    for (unsigned block = 0; block < 8U; ++block) {
        uint32_t got = 0U;
        uint32_t uart_avail = uart_ll_get_rxfifo_len(&UART0);
        if (uart_avail > 0U) {
            uint32_t to_rd = (uart_avail > sizeof(rx_bytes)) ? (uint32_t)sizeof(rx_bytes) : uart_avail;
            uart_ll_read_rxfifo(&UART0, rx_bytes, to_rd);
            got = to_rd;
        } else if (usb_serial_jtag_ll_rxfifo_data_available()) {
            got = usb_serial_jtag_ll_read_rxfifo(rx_bytes, sizeof(rx_bytes));
        }
        if (got == 0U) break;

        for (uint32_t i = 0; i < got; ++i) {
            char c = (char)rx_bytes[i];
            if (c == '\r' || c == '\n') {
                if (discard_line) {
                    printf("@EWIDS_EVT:{\"evt\":\"CLI_INVALID_LINE\"}\n");
                    fflush(stdout);
                } else if (cmd_len > 0U) {
                    cmd_buf[cmd_len] = '\0';
                    ewids_cli_dispatch_line(cmd_buf, cb);
                }
                cmd_len = 0U;
                discard_line = false;
            } else if (!discard_line) {
                if (c != '\0' && cmd_len + 1U < sizeof(cmd_buf)) cmd_buf[cmd_len++] = c;
                else discard_line = true;
            }
        }
    }
}
#endif
