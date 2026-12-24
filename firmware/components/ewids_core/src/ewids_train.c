/* Learning on the chip. No computer and no labelled attack is needed. */
#include "ewids_factory.h"
#include "ewids_model.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define D EWIDS_DIM
#define TRUST 600.0    /* the factory spread weighs as much as this many learning windows */
#define QUANTILE 0.995 /* share of normal windows below the threshold */
#define ROUNDS 3       /* passes over the learning windows */
#define FEWEST 100     /* learning windows needed for a model */

int ewids_sample_row(uint32_t n, uint32_t rows, uint32_t random) {
    const uint32_t row = n < rows ? n : random % (n + 1);
    return row < rows ? (int)row : -1;
}

static int ascending(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* Linear interpolation between order statistics, as numpy.quantile. */
static float quantile(float *values, int n, double q) {
    qsort(values, (size_t)n, sizeof(float), ascending);
    const double position = q * (n - 1);
    const int i = (int)position;
    return i + 1 < n ? (float)(values[i] + (position - i) * (values[i + 1] - values[i])) : values[i];
}

/* Lower factor L with a = L * L^T. */
static bool cholesky(const double a[D][D], double l[D][D]) {
    memset(l, 0, sizeof(double[D][D]));
    for (int i = 0; i < D; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = a[i][j];
            for (int k = 0; k < j; ++k) {
                s -= l[i][k] * l[j][k];
            }
            if (i == j) {
                if (!(s > 0)) {
                    return false;
                }
                l[i][i] = sqrt(s);
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    return true;
}

/* Solve L * v = b in place. */
static void solve_lower(const double l[D][D], double v[D]) {
    for (int i = 0; i < D; ++i) {
        for (int k = 0; k < i; ++k) {
            v[i] -= l[i][k] * v[k];
        }
        v[i] /= l[i][i];
    }
}

/* The factory stores the lower half of its symmetric spread, row by row. */
static double factory_spread(int i, int j) {
    return i >= j ? EWIDS_FACTORY_SPREAD[i * (i + 1) / 2 + j] : EWIDS_FACTORY_SPREAD[j * (j + 1) / 2 + i];
}

/* Features after the logarithm for every row, and the median of each over the rows in use. */
static void centre(const ewids_sums_t *rows, const bool *used, int n, float (*y)[D], float *column,
                   ewids_model_t *m) {
    ewids_learn_usual(rows, used, n, &m->usual);
    for (int i = 0; i < n; ++i) {
        ewids_features(&rows[i], &m->usual, y[i]);
        for (int k = 0; k < D; ++k) {
            y[i][k] = copysignf(log1pf(fabsf(y[i][k])), y[i][k]);
        }
    }
    for (int k = 0; k < D; ++k) {
        int count = 0;
        for (int i = 0; i < n; ++i) {
            if (used[i]) {
                column[count++] = y[i][k];
            }
        }
        m->median[k] = quantile(column, count, 0.5);
    }
}

/* Keep the rows that the factory calls possible. Returns their number, or -1 when nothing changed. */
static int select_rows(const double factory[D][D], float (*y)[D], int n, const float *median, bool *used) {
    int count = 0;
    bool changed = false;
    for (int i = 0; i < n; ++i) {
        double v[D], sum = 0;
        for (int k = 0; k < D; ++k) {
            v[k] = (double)y[i][k] - (double)median[k];
        }
        solve_lower(factory, v);
        for (int k = 0; k < D; ++k) {
            sum += v[k] * v[k];
        }
        const bool keep = log1p(sum) <= (double)EWIDS_FACTORY_LIMIT;
        changed |= keep != used[i];
        used[i] = keep;
        count += keep;
    }
    return changed ? count : -1;
}

/* Spread of the rows in use around the median, blended with the factory. Scales it to a unit diagonal. */
static void blend_spread(float (*y)[D], const bool *used, int n, ewids_model_t *m, double spread[D][D]) {
    int count = 0;
    memset(spread, 0, sizeof(double[D][D]));
    for (int i = 0; i < n; ++i) {
        if (!used[i]) {
            continue;
        }
        ++count;
        for (int a = 0; a < D; ++a) {
            const double r = (double)y[i][a] - (double)m->median[a];
            for (int b = 0; b <= a; ++b) {
                spread[a][b] += r * ((double)y[i][b] - (double)m->median[b]);
            }
        }
    }
    for (int a = 0; a < D; ++a) {
        for (int b = 0; b <= a; ++b) {
            spread[a][b] = (spread[a][b] + TRUST * factory_spread(a, b)) / (count + TRUST);
        }
        m->scale[a] = (float)sqrt(spread[a][a]);
    }
    for (int a = 0; a < D; ++a) {
        for (int b = 0; b <= a; ++b) {
            spread[a][b] = spread[b][a] = spread[a][b] / ((double)m->scale[a] * (double)m->scale[b]);
        }
    }
}

/* Inverse of L * L^T, one unit vector at a time. */
static void invert(const double l[D][D], double inverse[D][D]) {
    for (int c = 0; c < D; ++c) {
        double v[D] = {0};
        v[c] = 1;
        solve_lower(l, v);
        for (int i = D - 1; i >= 0; --i) {
            for (int k = i + 1; k < D; ++k) {
                v[i] -= l[k][i] * v[k];
            }
            v[i] /= l[i][i];
            inverse[i][c] = v[i];
        }
    }
}

/* Column j of the whitening matrix becomes row j of the INT8 weights. */
static void quantize(const double whitening[D][D], ewids_model_t *m) {
    for (int j = 0; j < D; ++j) {
        float peak = 0;
        for (int i = 0; i < D; ++i) {
            peak = fmaxf(peak, fabsf((float)whitening[i][j]));
        }
        m->step[j] = peak / 127.0f;
        for (int i = 0; i < D; ++i) {
            m->weights[D * j + i] = (int8_t)lrintf((float)whitening[i][j] / m->step[j]);
        }
    }
}

int ewids_learn(const ewids_sums_t *rows, int n, void *scratch, ewids_model_t *m) {
    double (*work)[D][D] = scratch;
    float (*y)[D] = (float (*)[D])(work + 3);
    float *column = (float *)(y + n);
    bool *used = (bool *)(column + n);
    memset(m, 0, sizeof(*m));
    if (n < FEWEST) {
        return 0;
    }
    for (int a = 0; a < D; ++a) {
        for (int b = 0; b < D; ++b) {
            work[0][a][b] = factory_spread(a, b);
        }
    }
    if (!cholesky(work[0], work[1])) {
        return 0;
    }
    memset(used, true, (size_t)n);
    int count = n;
    centre(rows, used, n, y, column, m);
    for (int round = 0; round < ROUNDS; ++round) {
        const int left = select_rows(work[1], y, n, m->median, used);
        if (left < 0) {
            break;
        }
        if (left < FEWEST) {
            return 0;
        }
        count = left;
        centre(rows, used, n, y, column, m);
    }

    blend_spread(y, used, n, m, work[0]);
    if (!cholesky(work[0], work[1])) {
        return 0;
    }
    invert(work[1], work[2]);
    if (!cholesky(work[2], work[0])) {
        return 0;
    }
    quantize(work[0], m);

    count = 0;
    for (int i = 0; i < n; ++i) {
        if (used[i]) {
            float x[D];
            ewids_features(&rows[i], &m->usual, x);
            column[count++] = ewids_score(m, x, NULL);
        }
    }
    m->threshold = fmaxf(EWIDS_FACTORY_LIMIT, quantile(column, count, QUANTILE));
    return isfinite(m->threshold) ? count : 0;
}
