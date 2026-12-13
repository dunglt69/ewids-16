/* Compare chronological UART input with the unmodified host engine. */
#include <stdio.h>
#include "ewids_engine.h"
#include "ewids_fp32.h"

int main(void) {
    float x[EWIDS_DIM], prev = 0;
    bool history = false;
    unsigned reset, id = 0;
    while (scanf("%u", &reset) == 1) {
        if (reset) history = false;
        for (int j = 0; j < EWIDS_DIM; ++j)
            if (scanf("%f", &x[j]) != 1) return 2;
        ewids_window_result_t result;
        ewids_eval_feature_vector(x, &prev, &history, id++, false, &result);
        printf("%.9g %.9g %d", result.raw_score, result.smooth_score,
               (int)result.is_alert);
#ifdef EWIDS_TRACE_SCALE
        float z[EWIDS_DIM];
        ewids_scale_raw16(x, FP32_MED, FP32_SCALE, z);
        for (int j = 0; j < EWIDS_DIM; ++j) printf(" %.9g", z[j]);
#endif
        putchar('\n');
    }
    return feof(stdin) ? 0 : 2;
}
