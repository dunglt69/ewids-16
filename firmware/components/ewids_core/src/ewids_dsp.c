#include "ewids_dsp.h"

/* Precomputed 32-entry twiddle factor LUT for 64-point Radix-2 DIT FFT:
 * W_64^k = cos(-2*pi*k/64) + j*sin(-2*pi*k/64), k = 0..31 (256 B in Flash .rodata).
 * Eliminates all runtime cosf()/sinf() calls and cumulative phase drift. */
static const float EWIDS_FFT64_TW_RE[32] = {
     1.00000000f,  0.99518473f,  0.98078528f,  0.95694034f,
     0.92387953f,  0.88192126f,  0.83146961f,  0.77301045f,
     0.70710678f,  0.63439328f,  0.55557023f,  0.47139674f,
     0.38268343f,  0.29028468f,  0.19509032f,  0.09801714f,
     0.00000000f, -0.09801714f, -0.19509032f, -0.29028468f,
    -0.38268343f, -0.47139674f, -0.55557023f, -0.63439328f,
    -0.70710678f, -0.77301045f, -0.83146961f, -0.88192126f,
    -0.92387953f, -0.95694034f, -0.98078528f, -0.99518473f
};

static const float EWIDS_FFT64_TW_IM[32] = {
     0.00000000f, -0.09801714f, -0.19509032f, -0.29028468f,
    -0.38268343f, -0.47139674f, -0.55557023f, -0.63439328f,
    -0.70710678f, -0.77301045f, -0.83146961f, -0.88192126f,
    -0.92387953f, -0.95694034f, -0.98078528f, -0.99518473f,
    -1.00000000f, -0.99518473f, -0.98078528f, -0.95694034f,
    -0.92387953f, -0.88192126f, -0.83146961f, -0.77301045f,
    -0.70710678f, -0.63439328f, -0.55557023f, -0.47139674f,
    -0.38268343f, -0.29028468f, -0.19509032f, -0.09801714f
};

/* Precomputed 6-bit bit-reversal table for N = 64 (64 B in .rodata) */
static const uint8_t EWIDS_BITREV64[64] = {
     0, 32, 16, 48,  8, 40, 24, 56,  4, 36, 20, 52, 12, 44, 28, 60,
     2, 34, 18, 50, 10, 42, 26, 58,  6, 38, 22, 54, 14, 46, 30, 62,
     1, 33, 17, 49,  9, 41, 25, 57,  5, 37, 21, 53, 13, 45, 29, 61,
     3, 35, 19, 51, 11, 43, 27, 59,  7, 39, 23, 55, 15, 47, 31, 63
};

void ewids_fft64_radix2(float re[EWIDS_FFT_N], float im[EWIDS_FFT_N]) {
    for (int i = 0; i < EWIDS_FFT_N; ++i) {
        int j = (int)EWIDS_BITREV64[i];
        if (i < j) {
            float tr = re[i];
            re[i]    = re[j];
            re[j]    = tr;
            float ti = im[i];
            im[i]    = im[j];
            im[j]    = ti;
        }
    }

    int step = 32;
    for (int len = 2; len <= EWIDS_FFT_N; len <<= 1, step >>= 1) {
        int half = len >> 1;
        for (int i = 0; i < EWIDS_FFT_N; i += len) {
            int tw_idx = 0;
            for (int k = 0; k < half; ++k, tw_idx += step) {
                float wr = EWIDS_FFT64_TW_RE[tw_idx];
                float wi = EWIDS_FFT64_TW_IM[tw_idx];
                float ur = re[i + k];
                float ui = im[i + k];
                float vr = re[i + k + half] * wr - im[i + k + half] * wi;
                float vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k]        = ur + vr;
                im[i + k]        = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
            }
        }
    }
}

float ewids_median3f(float a, float b, float c) {
    if (a > b) { float t = a; a = b; b = t; }
    if (b > c) { float t = b; b = c; c = t; }
    if (a > b) { float t = a; a = b; b = t; }
    return b;
}

float ewids_haar_dwt_burst_ratio(const float ring64[EWIDS_FFT_N], float mean_val) {
    float xw[EWIDS_FFT_N];
    float a1[EWIDS_FFT_N / 2];
    float etot = 0.0f;
    float ed   = 0.0f;

    for (int i = 0; i < EWIDS_FFT_N; ++i) {
        float d = ring64[i] - mean_val;
        xw[i] = d;
        etot += d * d;
    }
    if (etot <= 1e-9f) {
        return 0.0f;
    }

    const float inv_sqrt2 = 0.70710678f;
    for (int i = 0; i < 32; ++i) {
        a1[i]    = (xw[2 * i] + xw[2 * i + 1]) * inv_sqrt2;
        float d1 = (xw[2 * i] - xw[2 * i + 1]) * inv_sqrt2;
        ed += d1 * d1;
    }
    for (int i = 0; i < 16; ++i) {
        float d2 = (a1[2 * i] - a1[2 * i + 1]) * inv_sqrt2;
        ed += d2 * d2;
    }

    float ratio = ed / etot;
    return (ratio > 1.0f) ? 1.0f : ratio;
}
