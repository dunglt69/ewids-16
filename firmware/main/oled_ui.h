/* SSD1306 display, 128 x 64 pixels, on I2C. */
#pragma once

#include <stdbool.h>

/* Look for the display. Does nothing if it is already connected. */
void ewids_oled_connect(void);

/* Prepare a screen: large title, status, `line` (a bar instead if `percent` is not negative) and footer. */
void ewids_oled_show(const char *title, const char *status, int percent, const char *line,
                     const char *footer);
void ewids_oled_sleep(void);

/* Send at most one page to the display, about 13 ms. Returns true while there is more to send. Called from
 * the monitor loop, so that received frames never wait for a whole screen. */
bool ewids_oled_poll(void);

bool ewids_oled_is_awake(void);
bool ewids_oled_is_ready(void);
