/* The detector: learning on the chip, INT8 score, alarm. `python/ewids/model.py` is the reference. */
#pragma once

#include "ewids_features.h"

/* Everything learned about one network. */
typedef struct {
    ewids_usual_t usual;
    float median[EWIDS_DIM]; /* centre of every feature after the logarithm */
    float scale[EWIDS_DIM];  /* its spread */
    float step[EWIDS_DIM];   /* one quantization step of each row of `weights` */
    int8_t weights[EWIDS_DIM * EWIDS_DIM] __attribute__((aligned(16)));
    float threshold;
} ewids_model_t;

/* Score of one window, ln(1 + d^2). `cause` receives the feature farthest from its centre, or pass NULL. */
float ewids_score(const ewids_model_t *m, const float x[EWIDS_DIM], int *cause);

/* From scores to alarms. An abnormal window adds its excess (score minus threshold), at most one. A quiet
 * window takes 0.02 away. One odd second is forgiven, a lasting or often repeated event is not. The alarm
 * ends when it has been quiet for twice the usual pause of this attack, at least for two seconds. */
#define EWIDS_ALARM 5.0f /* five clearly abnormal windows, a little more than one second */
typedef struct {
    float level;    /* evidence, from zero to EWIDS_ALARM */
    float longest;  /* longest recent pause between two abnormal windows */
    float pause;    /* second longest one. A pause is usual for an attack only when it came twice */
    uint32_t quiet; /* windows since the latest abnormal one */
    bool on;        /* the alarm */
} ewids_watch_t;

/* Take one window. Returns true when a new event begins with it. */
bool ewids_watch(ewids_watch_t *w, float excess);

/* Reservoir sampling: the row that window number n (from zero) takes in a table of `rows`, or -1 to drop
 * it. With uniform random numbers every window of the learning time is kept with the same probability,
 * however long it is. */
int ewids_sample_row(uint32_t n, uint32_t rows, uint32_t random);

/* Bytes of scratch memory for ewids_learn. */
#define EWIDS_LEARN_BYTES(n)                                                                               \
    (3 * EWIDS_DIM * EWIDS_DIM * sizeof(double) +                                                          \
     (size_t)(n) * ((EWIDS_DIM + 1) * sizeof(float) + sizeof(bool)))

/* Learn one network from the sums of n windows, together with the factory knowledge in `ewids_factory.h`.
 * Windows that the factory calls impossible are left out. Returns the number of windows used, or 0 when
 * they cannot support a model. */
int ewids_learn(const ewids_sums_t *rows, int n, void *scratch, ewids_model_t *m);
