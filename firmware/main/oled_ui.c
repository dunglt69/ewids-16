#include "oled_ui.h"
#include "board_config.h"
#include <inttypes.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#include "driver/i2c_master.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

static i2c_master_bus_handle_t s_i2c_bus  = NULL;
static i2c_master_dev_handle_t s_oled_dev = NULL;
static atomic_bool             s_ready    = false;
static atomic_bool             s_awake    = false;
static uint8_t                 s_fb[8 * 128];
static uint8_t                 s_uploaded[8 * 128];
static uint8_t                 s_valid_pages = 0U;

/* Printable ASCII in a 5x7 column-major bitmap. */
static const uint8_t FONT5X7[95][5] = {
    {0x00,0x00,0x00,0x00,0x00}, {0x00,0x00,0x5F,0x00,0x00},
    {0x00,0x07,0x00,0x07,0x00}, {0x14,0x7F,0x14,0x7F,0x14},
    {0x24,0x2A,0x7F,0x2A,0x12}, {0x23,0x13,0x08,0x64,0x62},
    {0x36,0x49,0x55,0x22,0x50}, {0x00,0x05,0x03,0x00,0x00},
    {0x00,0x1C,0x22,0x41,0x00}, {0x00,0x41,0x22,0x1C,0x00},
    {0x14,0x08,0x3E,0x08,0x14}, {0x08,0x08,0x3E,0x08,0x08},
    {0x00,0x50,0x30,0x00,0x00}, {0x08,0x08,0x08,0x08,0x08},
    {0x00,0x60,0x60,0x00,0x00}, {0x20,0x10,0x08,0x04,0x02},
    {0x3E,0x51,0x49,0x45,0x3E}, {0x00,0x42,0x7F,0x40,0x00},
    {0x42,0x61,0x51,0x49,0x46}, {0x21,0x41,0x45,0x4B,0x31},
    {0x18,0x14,0x12,0x7F,0x10}, {0x27,0x45,0x45,0x45,0x39},
    {0x3C,0x4A,0x49,0x49,0x30}, {0x01,0x71,0x09,0x05,0x03},
    {0x36,0x49,0x49,0x49,0x36}, {0x06,0x49,0x49,0x29,0x1E},
    {0x00,0x36,0x36,0x00,0x00}, {0x00,0x56,0x36,0x00,0x00},
    {0x08,0x14,0x22,0x41,0x00}, {0x14,0x14,0x14,0x14,0x14},
    {0x00,0x41,0x22,0x14,0x08}, {0x02,0x01,0x51,0x09,0x06},
    {0x32,0x49,0x79,0x41,0x3E}, {0x7E,0x11,0x11,0x11,0x7E},
    {0x7F,0x49,0x49,0x49,0x36}, {0x3E,0x41,0x41,0x41,0x22},
    {0x7F,0x41,0x41,0x22,0x1C}, {0x7F,0x49,0x49,0x49,0x41},
    {0x7F,0x09,0x09,0x09,0x01}, {0x3E,0x41,0x49,0x49,0x7A},
    {0x7F,0x08,0x08,0x08,0x7F}, {0x00,0x41,0x7F,0x41,0x00},
    {0x20,0x40,0x41,0x3F,0x01}, {0x7F,0x08,0x14,0x22,0x41},
    {0x7F,0x40,0x40,0x40,0x40}, {0x7F,0x02,0x0C,0x02,0x7F},
    {0x7F,0x04,0x08,0x10,0x7F}, {0x3E,0x41,0x41,0x41,0x3E},
    {0x7F,0x09,0x09,0x09,0x06}, {0x3E,0x41,0x51,0x21,0x5E},
    {0x7F,0x09,0x19,0x29,0x46}, {0x46,0x49,0x49,0x49,0x31},
    {0x01,0x01,0x7F,0x01,0x01}, {0x3F,0x40,0x40,0x40,0x3F},
    {0x1F,0x20,0x40,0x20,0x1F}, {0x3F,0x40,0x38,0x40,0x3F},
    {0x63,0x14,0x08,0x14,0x63}, {0x07,0x08,0x70,0x08,0x07},
    {0x61,0x51,0x49,0x45,0x43}, {0x00,0x7F,0x41,0x41,0x00},
    {0x02,0x04,0x08,0x10,0x20}, {0x00,0x41,0x41,0x7F,0x00},
    {0x04,0x02,0x01,0x02,0x04}, {0x40,0x40,0x40,0x40,0x40},
    {0x00,0x01,0x02,0x04,0x00}, {0x20,0x54,0x54,0x54,0x78},
    {0x7F,0x48,0x44,0x44,0x38}, {0x38,0x44,0x44,0x44,0x20},
    {0x38,0x44,0x44,0x48,0x7F}, {0x38,0x54,0x54,0x54,0x18},
    {0x08,0x7E,0x09,0x01,0x02}, {0x18,0xA4,0xA4,0xA4,0x7C},
    {0x7F,0x08,0x04,0x04,0x78}, {0x00,0x44,0x7D,0x40,0x00},
    {0x40,0x80,0x84,0x7D,0x00}, {0x7F,0x10,0x28,0x44,0x00},
    {0x00,0x41,0x7F,0x40,0x00}, {0x7C,0x04,0x18,0x04,0x78},
    {0x7C,0x08,0x04,0x04,0x78}, {0x38,0x44,0x44,0x44,0x38},
    {0xFC,0x24,0x24,0x24,0x18}, {0x18,0x24,0x24,0x28,0xFC},
    {0x7C,0x08,0x04,0x04,0x08}, {0x48,0x54,0x54,0x54,0x20},
    {0x04,0x3F,0x44,0x40,0x20}, {0x3C,0x40,0x40,0x20,0x7C},
    {0x1C,0x20,0x40,0x20,0x1C}, {0x3C,0x40,0x30,0x40,0x3C},
    {0x44,0x28,0x10,0x28,0x44}, {0x1C,0xA0,0xA0,0xA0,0x7C},
    {0x44,0x64,0x54,0x4C,0x44}, {0x00,0x08,0x36,0x41,0x00},
    {0x00,0x00,0x7F,0x00,0x00}, {0x00,0x41,0x36,0x08,0x00},
    {0x08,0x04,0x08,0x10,0x08}
};

static const uint8_t* font_glyph(unsigned char ch) {
    if (ch < 0x20U || ch > 0x7EU) ch = '?';
    return FONT5X7[ch - 0x20U];
}

static esp_err_t write_cmds(const uint8_t* cmds, size_t n_cmds) {
    if (!s_oled_dev || n_cmds == 0U || n_cmds > 28U) return ESP_ERR_INVALID_STATE;
    uint8_t buf[32];
    buf[0] = 0x00U;
    memcpy(&buf[1], cmds, n_cmds);
    return i2c_master_transmit(s_oled_dev, buf, n_cmds + 1U, 25);
}

static void fb_draw_str(uint8_t page, uint8_t col_px, const char* str, bool invert) {
    if (page >= 8U || !str) return;
    uint8_t* dst = &s_fb[(size_t)page * 128U];
    uint8_t fill = invert ? 0xFFU : 0x00U;
    if (invert) memset(dst, 0xFF, 128U);
    uint8_t x = col_px;
    while (*str && x + 6U <= 128U) {
        const uint8_t* glyph = font_glyph((unsigned char)*str++);
        for (int c = 0; c < 5; ++c) {
            dst[x + (uint8_t)c] = invert ? (uint8_t)(~glyph[c]) : glyph[c];
        }
        dst[x + 5U] = fill;
        x = (uint8_t)(x + 6U);
    }
}

/* Draws a string with every font pixel doubled (12 x 16 px cells) across pages page and page + 1. */
static void fb_draw_str_x2(uint8_t page, uint8_t col_px, const char* str) {
    if (page >= 7U || !str) return;
    uint8_t* top = &s_fb[(size_t)page * 128U];
    uint8_t* bot = &s_fb[(size_t)(page + 1U) * 128U];
    uint8_t x = col_px;
    while (*str && x + 12U <= 128U) {
        const uint8_t* glyph = font_glyph((unsigned char)*str++);
        for (int c = 0; c < 5; ++c) {
            uint16_t wide = 0U;
            for (int b = 0; b < 8; ++b) {
                if (glyph[c] & (1U << b)) wide |= (uint16_t)(3U << (2 * b));
            }
            for (int d = 0; d < 2; ++d) {
                top[x + (uint8_t)(2 * c + d)] = (uint8_t)(wide & 0xFFU);
                bot[x + (uint8_t)(2 * c + d)] = (uint8_t)(wide >> 8);
            }
        }
        x = (uint8_t)(x + 12U);
    }
}

static uint8_t centered_col(const char* str, uint8_t cell_px) {
    size_t width = strlen(str) * cell_px;
    return (width >= 128U) ? 0U : (uint8_t)((128U - width) / 2U);
}

/* Horizontal progress bar, 6 px tall, occupying one page between columns x0 and x0 + width - 1. */
static void fb_draw_progress(uint8_t page, uint8_t x0, uint8_t width, int pct) {
    if (page >= 8U || width < 4U || x0 + width > 128U) return;
    if (pct < 0) pct = 0;
    if (pct > 100) pct = 100;
    uint8_t* dst = &s_fb[(size_t)page * 128U];
    uint8_t inner  = (uint8_t)(width - 4U);
    uint8_t filled = (uint8_t)(((uint32_t)inner * (uint32_t)pct) / 100U);
    dst[x0] = 0x7EU;
    dst[x0 + width - 1U] = 0x7EU;
    for (uint8_t i = 1U; i + 1U < width; ++i) dst[x0 + i] = 0x42U;
    for (uint8_t i = 0U; i < filled; ++i) dst[x0 + 2U + i] = 0x5AU;
}

static bool flush_fb(void) {
    uint8_t page_buf[129];
    page_buf[0] = 0x40U;
    for (uint8_t page = 0; page < 8U; ++page) {
        const uint8_t bit = (uint8_t)(1U << page);
        const size_t offset = (size_t)page * 128U;
        if ((s_valid_pages & bit) && memcmp(s_fb + offset, s_uploaded + offset, 128U) == 0) continue;
        const uint8_t addr[] = { 0x21, 0x00, 0x7F, 0x22, page, page };
        memcpy(page_buf + 1, s_fb + offset, 128U);
        if (write_cmds(addr, sizeof(addr)) != ESP_OK ||
            i2c_master_transmit(s_oled_dev, page_buf, sizeof(page_buf), 30) != ESP_OK) {
            s_valid_pages = 0U;
            return false;
        }
        memcpy(s_uploaded + offset, s_fb + offset, 128U);
        s_valid_pages |= bit;
    }
    return true;
}

static bool try_probe_pins(int sda_gpio, int scl_gpio) {
    i2c_master_bus_config_t bus_cfg = {
        .i2c_port          = I2C_NUM_0,
        .sda_io_num        = sda_gpio,
        .scl_io_num        = scl_gpio,
        .clk_source        = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .intr_priority     = 0,
        .trans_queue_depth = 0,
        .flags             = { .enable_internal_pullup = 1 }
    };
    if (i2c_new_master_bus(&bus_cfg, &s_i2c_bus) != ESP_OK) {
        s_i2c_bus = NULL;
        return false;
    }

    uint16_t oled_addr = 0U;
    const uint16_t addrs[2] = { EWIDS_OLED_I2C_ADDR, 0x3DU };
    for (int attempt = 0; attempt < 2 && oled_addr == 0U; ++attempt) {
        for (int a = 0; a < 2; ++a) {
            if (i2c_master_probe(s_i2c_bus, addrs[a], 50) == ESP_OK) {
                oled_addr = addrs[a];
                break;
            }
        }
        if (oled_addr == 0U) vTaskDelay(pdMS_TO_TICKS(20));
    }
    if (oled_addr == 0U) {
        (void)i2c_del_master_bus(s_i2c_bus);
        s_i2c_bus = NULL;
        return false;
    }

    static const uint8_t init_seq[] = {
        0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40,
        0x8D, 0x14, 0x20, 0x00, 0xA1, 0xC8, 0xDA, 0x12,
        0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x30, 0xA4, 0xA6, 0xAE
    };
    static const uint32_t speeds[] = { EWIDS_OLED_SPEED_SAFE_HZ, 50000U };
    for (size_t s = 0; s < sizeof speeds / sizeof speeds[0]; ++s) {
        i2c_device_config_t dev_cfg = {
            .dev_addr_length = I2C_ADDR_BIT_LEN_7,
            .device_address  = oled_addr,
            .scl_speed_hz    = speeds[s],
            .scl_wait_us     = 0,
            .flags           = { .disable_ack_check = 0 }
        };
        if (i2c_master_bus_add_device(s_i2c_bus, &dev_cfg, &s_oled_dev) != ESP_OK) {
            s_oled_dev = NULL;
            continue;
        }
        if (write_cmds(init_seq, sizeof(init_seq)) == ESP_OK) {
            s_ready = true;
            s_valid_pages = 0U;
            s_awake   = false;
            printf("[OLED] Ready at 0x%02X @ %" PRIu32 " Hz (SDA=GPIO%d, SCL=GPIO%d)\n",
                   (unsigned)oled_addr, speeds[s], sda_gpio, scl_gpio);
            return true;
        }
        (void)i2c_master_bus_rm_device(s_oled_dev);
        s_oled_dev = NULL;
    }
    (void)i2c_del_master_bus(s_i2c_bus);
    s_i2c_bus = NULL;
    return false;
}

void ewids_oled_init(void) {
    if (EWIDS_CFG_OLED_SDA_GPIO < 0 || EWIDS_CFG_OLED_SCL_GPIO < 0) return;
    vTaskDelay(pdMS_TO_TICKS(150));
    if (try_probe_pins(EWIDS_CFG_OLED_SDA_GPIO, EWIDS_CFG_OLED_SCL_GPIO)) return;
    if (try_probe_pins(EWIDS_CFG_OLED_SCL_GPIO, EWIDS_CFG_OLED_SDA_GPIO)) {
        printf("[OLED] Detected swapped SDA/SCL pins (SDA=GPIO%d, SCL=GPIO%d)\n",
               EWIDS_CFG_OLED_SCL_GPIO, EWIDS_CFG_OLED_SDA_GPIO);
        return;
    }
    printf("[OLED] Not detected on GPIO%d/GPIO%d; running headless\n",
           EWIDS_CFG_OLED_SDA_GPIO, EWIDS_CFG_OLED_SCL_GPIO);
}

bool ewids_oled_is_awake(void) { return s_awake; }

void ewids_oled_refresh(void) {
    /* UI task only. Force a complete redraw and display-on command. */
    s_valid_pages = 0;
    s_awake = false;
}

bool ewids_oled_is_ready(void) { return s_ready; }

/* Called only by the UI task. Release stale handles before probing again. */
static void disconnect_panel(void) {
    s_ready = false;
    s_awake = false;
    s_valid_pages = 0;
    if (s_oled_dev && i2c_master_bus_rm_device(s_oled_dev) == ESP_OK) s_oled_dev = NULL;
    if (!s_oled_dev && s_i2c_bus && i2c_del_master_bus(s_i2c_bus) == ESP_OK) s_i2c_bus = NULL;
}

bool ewids_oled_reconnect(void) {
    if (s_ready) return true;
    disconnect_panel();
    if (!s_i2c_bus && !s_oled_dev) ewids_oled_init();
    return s_ready;
}

void ewids_oled_sleep(void) {
    if (!s_ready || !s_awake) return;
    const uint8_t cmd_off = 0xAEU;
    if (write_cmds(&cmd_off, 1U) == ESP_OK) s_awake = false;
    else disconnect_panel();
}

static void commit_fb(void) {
    if (!flush_fb()) { disconnect_panel(); return; }
    if (!s_awake) {
        const uint8_t cmd_on = 0xAFU;
        if (write_cmds(&cmd_on, 1U) == ESP_OK) s_awake = true;
        else disconnect_panel();
    }
}

void ewids_oled_render_rows(const char* const rows[8]) {
    if (!s_ready || !rows) return;
    memset(s_fb, 0, sizeof(s_fb));
    for (uint8_t page = 0; page < 8U; ++page) {
        if (rows[page]) fb_draw_str(page, 0U, rows[page], false);
    }
    commit_fb();
}

void ewids_oled_render_splash(const char* title, const char* line_a, int progress_pct,
                              const char* line_b, const char* footer) {
    if (!s_ready) return;
    memset(s_fb, 0, sizeof(s_fb));
    if (title)  fb_draw_str_x2(1U, centered_col(title, 12U), title);
    if (line_a) fb_draw_str(4U, centered_col(line_a, 6U), line_a, false);
    if (progress_pct >= 0) fb_draw_progress(5U, 14U, 100U, progress_pct);
    if (line_b) fb_draw_str(6U, centered_col(line_b, 6U), line_b, false);
    if (footer) fb_draw_str(7U, centered_col(footer, 6U), footer, false);
    commit_fb();
}
