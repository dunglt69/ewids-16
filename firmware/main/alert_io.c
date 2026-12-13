#include "alert_io.h"
#include "board_config.h"
#include <stddef.h>
#include "driver/gpio.h"
#include "driver/ledc.h"
#include "driver/rmt_encoder.h"
#include "driver/rmt_tx.h"
#include "driver/temperature_sensor.h"

static rmt_channel_handle_t        s_rmt_a           = NULL;
static rmt_channel_handle_t        s_rmt_b           = NULL;
static rmt_encoder_handle_t        s_enc_a           = NULL;
static rmt_encoder_handle_t        s_enc_b           = NULL;
static uint8_t                     s_grb[3];
static bool                        s_buzzer_ready    = false;
static bool                        s_buz_last_active = false;
static uint32_t                    s_buz_last_freq   = EWIDS_BUZZER_FREQ_HIGH_HZ;
static temperature_sensor_handle_t s_tsens           = NULL;

static void init_rmt_channel(int gpio_num, rmt_channel_handle_t* ch, rmt_encoder_handle_t* enc) {
    if (gpio_num < 0) return;
    rmt_bytes_encoder_config_t enc_cfg = {
        .bit0  = { .level0 = 1, .duration0 = 4, .level1 = 0, .duration1 = 9 },
        .bit1  = { .level0 = 1, .duration0 = 8, .level1 = 0, .duration1 = 5 },
        .flags = { .msb_first = 1 }
    };
    rmt_tx_channel_config_t tx_cfg = {
        .gpio_num          = gpio_num,
        .clk_src           = RMT_CLK_SRC_DEFAULT,
        .resolution_hz     = 10000000,
        .mem_block_symbols = 64,
        .trans_queue_depth = 2,
    };
    if (rmt_new_tx_channel(&tx_cfg, ch) == ESP_OK) {
        if (rmt_new_bytes_encoder(&enc_cfg, enc) == ESP_OK) {
            (void)rmt_enable(*ch);
        }
    }
}

void ewids_io_init(void) {
    gpio_config_t btn_cfg = {
        .pin_bit_mask = (1ULL << EWIDS_CFG_BTN_GPIO),
        .mode         = GPIO_MODE_INPUT,
        .pull_up_en   = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type    = GPIO_INTR_DISABLE
    };
    (void)gpio_config(&btn_cfg);

    init_rmt_channel(EWIDS_CFG_LED_GPIO_PRIMARY, &s_rmt_a, &s_enc_a);
    init_rmt_channel(EWIDS_CFG_LED_GPIO_MIRROR,  &s_rmt_b, &s_enc_b);

    if (EWIDS_CFG_BUZZER_GPIO >= 0) {
        gpio_config_t buz_gpio = {
            .pin_bit_mask = (1ULL << EWIDS_CFG_BUZZER_GPIO),
            .mode         = GPIO_MODE_OUTPUT,
            .pull_up_en   = GPIO_PULLUP_DISABLE,
            .pull_down_en = GPIO_PULLDOWN_DISABLE,
            .intr_type    = GPIO_INTR_DISABLE
        };
        (void)gpio_config(&buz_gpio);
        (void)gpio_set_level(EWIDS_CFG_BUZZER_GPIO, EWIDS_CFG_BUZZER_ACTIVE_LOW ? 1 : 0);

        ledc_timer_config_t tmr_cfg = {
            .speed_mode      = LEDC_LOW_SPEED_MODE,
            .duty_resolution = LEDC_TIMER_10_BIT,
            .timer_num       = LEDC_TIMER_0,
            .freq_hz         = EWIDS_BUZZER_FREQ_HIGH_HZ,
            .clk_cfg         = LEDC_AUTO_CLK,
            .deconfigure     = false
        };
        if (ledc_timer_config(&tmr_cfg) == ESP_OK) {
            ledc_channel_config_t ch_cfg = {
                .gpio_num   = EWIDS_CFG_BUZZER_GPIO,
                .speed_mode = LEDC_LOW_SPEED_MODE,
                .channel    = LEDC_CHANNEL_0,
                .intr_type  = LEDC_INTR_DISABLE,
                .timer_sel  = LEDC_TIMER_0,
                .duty       = 0,
                .hpoint     = 0,
                .sleep_mode = LEDC_SLEEP_MODE_NO_ALIVE_NO_PD,
                .flags      = { .output_invert = EWIDS_CFG_BUZZER_ACTIVE_LOW }
            };
            if (ledc_channel_config(&ch_cfg) == ESP_OK) {
                s_buzzer_ready    = true;
                s_buz_last_active = false;
                s_buz_last_freq   = EWIDS_BUZZER_FREQ_HIGH_HZ;
            }
        }
    }

    temperature_sensor_config_t tcfg = TEMPERATURE_SENSOR_CONFIG_DEFAULT(10, 80);
    if (temperature_sensor_install(&tcfg, &s_tsens) == ESP_OK &&
        temperature_sensor_enable(s_tsens) != ESP_OK) {
        (void)temperature_sensor_uninstall(s_tsens);
        s_tsens = NULL;
    }
}

bool ewids_io_buzzer_ready(void) { return s_buzzer_ready; }

int ewids_io_read_button(void) { return gpio_get_level(EWIDS_CFG_BTN_GPIO); }

void ewids_io_set_buzzer(bool active, uint32_t freq_hz) {
    if (!s_buzzer_ready) return;
    if (active && freq_hz >= 400U && freq_hz <= 6000U) {
        if (freq_hz != s_buz_last_freq) {
            (void)ledc_set_freq(LEDC_LOW_SPEED_MODE, LEDC_TIMER_0, freq_hz);
            s_buz_last_freq = freq_hz;
        }
        if (!s_buz_last_active) {
            (void)ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, 512U);
            (void)ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0);
            s_buz_last_active = true;
        }
    } else if (s_buz_last_active) {
        (void)ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, 0U);
        (void)ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0);
        s_buz_last_active = false;
    }
}

void ewids_io_set_rgb(uint8_t r, uint8_t g, uint8_t b) {
    s_grb[0] = g;
    s_grb[1] = r;
    s_grb[2] = b;
    rmt_transmit_config_t tx_cfg = {
        .loop_count = 0,
        .flags      = { .eot_level = 0, .queue_nonblocking = 1 }
    };
    if (s_rmt_a && s_enc_a) {
        if (rmt_transmit(s_rmt_a, s_enc_a, s_grb, sizeof(s_grb), &tx_cfg) == ESP_OK) {
            (void)rmt_tx_wait_all_done(s_rmt_a, 5);
        }
    }
    if (s_rmt_b && s_enc_b) {
        if (rmt_transmit(s_rmt_b, s_enc_b, s_grb, sizeof(s_grb), &tx_cfg) == ESP_OK) {
            (void)rmt_tx_wait_all_done(s_rmt_b, 5);
        }
    }
}

bool ewids_io_read_die_temp_c(float* out) {
    return s_tsens && out && temperature_sensor_get_celsius(s_tsens, out) == ESP_OK;
}
