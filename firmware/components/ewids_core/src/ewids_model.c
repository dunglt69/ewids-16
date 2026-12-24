/* Inference: the score of one window with INT8 weights, and the alarm that follows from the scores. */
#include "ewids_model.h"
#include "ewids_dsp.h"
#include <math.h>

#define LEAK 0.02f /* evidence lost with every quiet window */
#define QUIET 8.0f /* quiet windows after which a steady attack is over, two seconds */
#define FADE 0.9f  /* an earlier pause counts less with every abnormal window */

float ewids_score(const ewids_model_t *m, const float x[EWIDS_DIM], int *cause) {
    /* Logarithm, distance from the centre in units of the spread. */
    float d[EWIDS_DIM], peak = 1e-12f;
    int farthest = 0;
    for (int i = 0; i < EWIDS_DIM; ++i) {
        d[i] = (copysignf(log1pf(fabsf(x[i])), x[i]) - m->median[i]) / m->scale[i];
        if (fabsf(d[i]) > peak) {
            peak = fabsf(d[i]);
            farthest = i;
        }
    }
    /* Remove the usual correlation with an INT8 matrix. The squared length of the result is the distance.
     */
    int8_t q[EWIDS_DIM] __attribute__((aligned(16)));
    int32_t y[EWIDS_DIM];
    const float step = peak / 127.0f;
    for (int i = 0; i < EWIDS_DIM; ++i) {
        q[i] = (int8_t)lrintf(d[i] / step);
    }
    ewids_matvec_s8(q, m->weights, y, true);
    float sum = 0;
    for (int j = 0; j < EWIDS_DIM; ++j) {
        const float u = (float)y[j] * step * m->step[j];
        sum += u * u;
    }
    if (cause) {
        *cause = farthest;
    }
    return log1pf(sum);
}

/* Is the event that this window belongs to over? */
static bool is_over(const ewids_watch_t *w) { return (float)w->quiet >= fmaxf(QUIET, 2.0f * w->pause); }

bool ewids_watch(ewids_watch_t *w, float excess) {
    const bool begins = excess > 0 && (w->level == 0 || is_over(w));
    if (excess > 0) {
        const float longest = FADE * w->longest, latest = (float)w->quiet;
        w->longest = fmaxf(longest, latest);
        w->pause = fmaxf(FADE * w->pause, fminf(longest, latest));
        w->quiet = 0;
        w->level = fminf(EWIDS_ALARM, w->level + fminf(excess, 1.0f));
        w->on = w->on || w->level >= EWIDS_ALARM;
    } else {
        ++w->quiet;
        w->level = w->on ? w->level : fmaxf(0.0f, w->level - LEAK);
    }
    if (w->on ? is_over(w) : w->level == 0) {
        *w = (ewids_watch_t){0};
    }
    return begins;
}
