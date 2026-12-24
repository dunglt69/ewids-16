/* Button, RGB LED, buzzer and thermometer, each on its own peripheral: GPIO, RMT, LEDC and the internal
 * sensor. */
#include "alert_io.h"
#include "board_config.h"
#include "driver/gpio.h"
#include "driver/ledc.h"
#include "driver/rmt_encoder.h"
#include "driver/rmt_tx.h"
#include "driver/temperature_sensor.h"
#include "esp_timer.h"

typedef struct {
    rmt_channel_handle_t channel;
    rmt_encoder_handle_t encoder;
} led_t;

/* The RGB LED sits on GPIO48 or GPIO38 depending on the board revision, so both pins are driven. */
static led_t leds[2];
static temperature_sensor_handle_t thermometer;
static esp_timer_handle_t siren;
static uint32_t siren_step;
static bool buzzer_ready, buzzer_on;

#define SIREN_PERIOD_US 20000 /* the pitch changes 50 times a second */
#define SIREN_STEPS 75U       /* 1.5 s up, 1.5 s down */

/* The LED expects a train of pulses of exact length. The RMT peripheral makes them from bytes. */
static void init_led(led_t *led, int gpio) {
    /* WS2812 timing in 100 ns ticks: 0 is 0.4 us high, 1 is 0.8 us high. */
    const rmt_bytes_encoder_config_t bits = {
        .bit0 = {.level0 = 1, .duration0 = 4, .level1 = 0, .duration1 = 9},
        .bit1 = {.level0 = 1, .duration0 = 8, .level1 = 0, .duration1 = 5},
        .flags = {.msb_first = 1}};
    const rmt_tx_channel_config_t config = {.gpio_num = gpio,
                                            .clk_src = RMT_CLK_SRC_DEFAULT,
                                            .resolution_hz = 10000000,
                                            .mem_block_symbols = 64,
                                            .trans_queue_depth = 2};
    if (gpio >= 0 && rmt_new_tx_channel(&config, &led->channel) == ESP_OK &&
        rmt_new_bytes_encoder(&bits, &led->encoder) == ESP_OK) {
        rmt_enable(led->channel);
    }
}

/* One step of the siren. The pitch climbs from low to high and falls again. */
static void sweep(void *unused) {
    (void)unused;
    siren_step = (siren_step + 1) % (2 * SIREN_STEPS);
    const uint32_t height = siren_step < SIREN_STEPS ? siren_step : 2 * SIREN_STEPS - siren_step;
    ledc_set_freq(LEDC_LOW_SPEED_MODE, LEDC_TIMER_0,
                  EWIDS_SIREN_LOW_HZ + (EWIDS_SIREN_HIGH_HZ - EWIDS_SIREN_LOW_HZ) * height / SIREN_STEPS);
}

/* The passive buzzer needs a square wave, made by the LEDC peripheral. */
static void init_buzzer(int gpio) {
    if (gpio < 0) {
        return;
    }
    const ledc_timer_config_t timer = {.speed_mode = LEDC_LOW_SPEED_MODE,
                                       .duty_resolution = LEDC_TIMER_10_BIT,
                                       .timer_num = LEDC_TIMER_0,
                                       .freq_hz = EWIDS_SIREN_LOW_HZ,
                                       .clk_cfg = LEDC_AUTO_CLK};
    const ledc_channel_config_t channel = {.gpio_num = gpio,
                                           .speed_mode = LEDC_LOW_SPEED_MODE,
                                           .channel = LEDC_CHANNEL_0,
                                           .timer_sel = LEDC_TIMER_0,
                                           .flags = {.output_invert = EWIDS_BUZZER_OFF_LEVEL}};
    gpio_set_level(gpio, EWIDS_BUZZER_OFF_LEVEL); /* silent before the PWM takes over */
    gpio_set_direction(gpio, GPIO_MODE_OUTPUT);
    const esp_timer_create_args_t steps = {.callback = sweep, .name = "siren"};
    buzzer_ready = ledc_timer_config(&timer) == ESP_OK && ledc_channel_config(&channel) == ESP_OK &&
                   esp_timer_create(&steps, &siren) == ESP_OK;
}

void ewids_io_init(void) {
    const gpio_config_t button = {.pin_bit_mask = 1ULL << CONFIG_EWIDS_BTN_GPIO,
                                  .mode = GPIO_MODE_INPUT,
                                  .pull_up_en = GPIO_PULLUP_ENABLE};
    gpio_config(&button);
    init_led(&leds[0], CONFIG_EWIDS_LED_GPIO_PRIMARY);
    init_led(&leds[1], CONFIG_EWIDS_LED_GPIO_MIRROR);
    init_buzzer(CONFIG_EWIDS_BUZZER_GPIO);

    const temperature_sensor_config_t range = TEMPERATURE_SENSOR_CONFIG_DEFAULT(10, 80);
    if (temperature_sensor_install(&range, &thermometer) == ESP_OK &&
        temperature_sensor_enable(thermometer) != ESP_OK) {
        temperature_sensor_uninstall(thermometer);
        thermometer = NULL;
    }
}

int ewids_io_read_button(void) { return gpio_get_level(CONFIG_EWIDS_BTN_GPIO); }

bool ewids_io_buzzer_ready(void) { return buzzer_ready; }

/* The siren sounds from the call with true until the call with false. */
void ewids_io_set_buzzer(bool on) {
    if (buzzer_ready && on != buzzer_on) {
        buzzer_on = on;
        if (on) {
            siren_step = 0;
            esp_timer_start_periodic(siren, SIREN_PERIOD_US);
        } else {
            esp_timer_stop(siren);
        }
        ledc_set_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0, on ? 512 : 0); /* 50% of 10 bits */
        ledc_update_duty(LEDC_LOW_SPEED_MODE, LEDC_CHANNEL_0);
    }
}

/* The colour bytes go out as green, red, blue. */
void ewids_io_set_rgb(uint8_t r, uint8_t g, uint8_t b) {
    const uint8_t grb[3] = {g, r, b};
    const rmt_transmit_config_t once = {.flags = {.queue_nonblocking = 1}};
    for (int i = 0; i < 2; ++i) {
        if (leds[i].encoder &&
            rmt_transmit(leds[i].channel, leds[i].encoder, grb, sizeof(grb), &once) == ESP_OK) {
            rmt_tx_wait_all_done(leds[i].channel, 5);
        }
    }
}

bool ewids_io_read_die_temp_c(float *out) {
    return thermometer && temperature_sensor_get_celsius(thermometer, out) == ESP_OK;
}
