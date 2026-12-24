/* Button, RGB LED, buzzer and chip temperature. */
#pragma once

#include <stdbool.h>
#include <stdint.h>

void ewids_io_init(void);
int ewids_io_read_button(void); /* 0 while pressed */
bool ewids_io_buzzer_ready(void);
void ewids_io_set_buzzer(bool on);
void ewids_io_set_rgb(uint8_t r, uint8_t g, uint8_t b);
bool ewids_io_read_die_temp_c(float *out);
