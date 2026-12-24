/* Fixed electrical settings. The pins are chosen in menuconfig, menu "EWIDS-16". */
#pragma once

#include "sdkconfig.h"

#define EWIDS_OLED_HZ 100000U
#define EWIDS_SIREN_LOW_HZ 800U
#define EWIDS_SIREN_HIGH_HZ 2600U

#ifdef CONFIG_EWIDS_BUZZER_ACTIVE_LOW
#define EWIDS_BUZZER_OFF_LEVEL 1
#else
#define EWIDS_BUZZER_OFF_LEVEL 0
#endif
