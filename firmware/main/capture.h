/* Measurement build: the board as a recorder, see capture.c. */
#pragma once

/* Send every received frame record to the computer instead of monitoring. Never returns. */
void ewids_capture(void);
