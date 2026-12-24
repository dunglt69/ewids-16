/* Measurement build that turns the board into a recorder.
 *
 * Every frame on one channel is reduced to the same 48-byte record that the monitor uses, addresses and
 * names already hashed, and is written to the serial port in Base64. `tools/record_frames.py` stores the
 * records, so that other windows, features and rules can be tried on the same evening of traffic. */
#include "capture.h"
#include "driver/uart.h"
#include "ewids_frame.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "wifi_sniffer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static ewids_queue_t queue;

/* One record as a line of text: "@F," and 64 Base64 characters. */
static void send_record(const ewids_frame_t *f) {
    static const char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const uint8_t *p = (const uint8_t *)f;
    char line[70] = "@F,";
    for (size_t i = 0, n = 3; i < sizeof(*f); i += 3, n += 4) {
        const uint32_t v = (uint32_t)p[i] << 16 | (uint32_t)p[i + 1] << 8 | p[i + 2];
        line[n] = digits[v >> 18];
        line[n + 1] = digits[v >> 12 & 63];
        line[n + 2] = digits[v >> 6 & 63];
        line[n + 3] = digits[v & 63];
    }
    line[67] = '\n';
    fwrite(line, 1, 68, stdout);
}

/* "CHANNEL:n" moves the receiver. Returns the new channel, or 0 when nothing complete has arrived. */
static uint8_t read_channel(void) {
    static char line[16];
    static size_t n;
    char c;
    while (uart_read_bytes(CONFIG_ESP_CONSOLE_UART_NUM, &c, 1, 0) == 1) {
        if (c != '\n' && c != '\r') {
            line[n < sizeof(line) - 1 ? n++ : n] = c;
            continue;
        }
        line[n] = 0;
        n = 0;
        const int channel = strncmp(line, "CHANNEL:", 8) ? 0 : atoi(line + 8);
        if (channel >= 1 && channel <= (int)EWIDS_CHANNELS) {
            return (uint8_t)channel;
        }
    }
    return 0;
}

void ewids_capture(void) {
    uint8_t channel = 1;
    ewids_sniffer_start(&queue);
    ewids_sniffer_listen_all(channel);
    for (TickType_t report = 0;;) {
        const uint8_t wanted = read_channel();
        if (wanted) {
            channel = wanted;
            ewids_sniffer_listen_all(channel);
        }
        const ewids_frame_t *f;
        while ((f = ewids_queue_peek(&queue))) {
            send_record(f);
            ewids_queue_pop(&queue);
        }
        if (xTaskGetTickCount() - report >= pdMS_TO_TICKS(1000)) {
            report = xTaskGetTickCount();
            printf("@C,%u,%u,%u\n", channel, (unsigned)ewids_sniffer_take_received(),
                   (unsigned)atomic_load(&queue.dropped));
        }
        fflush(stdout);
        vTaskDelay(1);
    }
}
