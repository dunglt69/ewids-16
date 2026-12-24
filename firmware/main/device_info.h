/* What the board tells about itself: chip, memory, load, temperature, tasks. */
#pragma once

/* One line of JSON. The load is the share of time each core was busy since the previous call. */
void ewids_print_device(float temperature);
/* One line per task: core, priority, share of the CPU time since start, smallest free stack. */
void ewids_print_tasks(void);
