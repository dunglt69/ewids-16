/* Test build only. Consume local bytes through the production receive parser. */
#include "fixture.h"
#include "hal/uart_ll.h"
#include "soc/uart_struct.h"
extern const uint8_t frames_start[] asm("_binary_frames_bin_start");
static unsigned lab_case;
static void lab_select(void) {
    puts("@LAB_READY");
    fflush(stdout);
    for (;;) {
        if (uart_ll_get_rxfifo_len(&UART0)) {
            uint8_t c;
            uart_ll_read_rxfifo(&UART0, &c, 1);
            if (c >= '0' && c <= '2') {
                lab_case = c - '0';
                printf("@LAB_CASE:%u\n", lab_case);
                return;
            }
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }
}

static void lab_wait(uint64_t target) {
    while ((uint64_t)esp_timer_get_time() < target) vTaskDelay(1);
}

static void lab_source(void *arg) {
    (void)arg;
    const uint64_t epoch = g_live_epoch_us;
    unsigned late = 0, frames = 0;
    const unsigned total = 40 + 300;
    for (unsigned i = 0; i < total; ++i) {
        const unsigned j = i - 40U;
        const unsigned w = i < 40 ? i : lab_case == 0 ? j % 100 :
            lab_case == 1 ? j % 300 : stress[j % (sizeof stress / sizeof stress[0])];
        const uint64_t start = epoch + i * (uint64_t)EWIDS_WINDOW_US;
        for (unsigned p = offsets[w]; p < offsets[w+1]; ) {
            const uint8_t *f = frames_start+p;
            uint32_t delay;
            uint16_t length, n;
            memcpy(&delay, f, 4);
            memcpy(&length, f+9, 2);
            memcpy(&n, f+11, 2);
            lab_wait(start + delay);
            if ((uint64_t)esp_timer_get_time() >= start+EWIDS_WINDOW_US) late++;
            ewids_core0_parse_and_push_on_channel(&g_ringbuf, start+delay, (int8_t)f[4],
                (int8_t)f[5], f[6], f[7], f[8], length, f+13, n, 6);
            p += 13U+n;
            frames++;
        }
    }
    lab_wait(epoch + total*(uint64_t)EWIDS_WINDOW_US + 120000);
    printf("@LAB_END:%u,%u\n", frames, late);
    vTaskDelete(NULL);
}