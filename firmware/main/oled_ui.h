#ifndef EWIDS_OLED_UI_H
#define EWIDS_OLED_UI_H

#include <stdbool.h>

void ewids_oled_init(void);
bool ewids_oled_is_awake(void);
void ewids_oled_refresh(void);
bool ewids_oled_is_ready(void);
bool ewids_oled_reconnect(void);
void ewids_oled_sleep(void);

/* Draws up to 8 text rows (one per 8-pixel page, 21 characters each). NULL rows stay blank. */
void ewids_oled_render_rows(const char* const rows[8]);

/*
 * Centred status screen: title in double-size font on pages 1-2, line_a on page 4,
 * a progress bar on page 5 (omitted when progress_pct < 0), line_b on page 6 and
 * footer on page 7. NULL strings stay blank.
 */
void ewids_oled_render_splash(const char* title, const char* line_a, int progress_pct,
                              const char* line_b, const char* footer);

#endif /* EWIDS_OLED_UI_H */
