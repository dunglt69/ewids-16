#ifndef EWIDS_ALERT_IO_H
#define EWIDS_ALERT_IO_H

#include <stdbool.h>
#include <stdint.h>

typedef enum {
    EWIDS_CUE_NONE       = 0,
    EWIDS_CUE_MUTE       = 1,
    EWIDS_CUE_CAL_START  = 2,
    EWIDS_CUE_CAL_OK     = 3,
    EWIDS_CUE_CAL_REJECT = 4
} ewids_buzzer_cue_t;

void  ewids_io_init(void);
bool  ewids_io_buzzer_ready(void);
int   ewids_io_read_button(void);
void  ewids_io_set_buzzer(bool active, uint32_t freq_hz);
void  ewids_io_set_rgb(uint8_t r, uint8_t g, uint8_t b);
bool ewids_io_read_die_temp_c(float* out);

#endif /* EWIDS_ALERT_IO_H */
