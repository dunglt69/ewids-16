/* Signal processing for features F9 to F12: Fourier transform, Haar transform and median, all on 64
 * numbers. */
#include "ewids_dsp.h"
#include <math.h>

/* Constants for N = 64: Hann window, twiddle factors exp(-2j*pi*k/64) and bit reversal. */
static const float HANN[64] = {
    0.00000000f, 0.00248461f, 0.00991376f, 0.02221360f, 0.03926189f, 0.06088921f, 0.08688061f, 0.11697778f,
    0.15088159f, 0.18825510f, 0.22872686f, 0.27189466f, 0.31732950f, 0.36457977f, 0.41317591f, 0.46263495f,
    0.51246536f, 0.56217188f, 0.61126047f, 0.65924335f, 0.70564353f, 0.75000000f, 0.79187185f, 0.83084291f,
    0.86652595f, 0.89856625f, 0.92664546f, 0.95048445f, 0.96984631f, 0.98453861f, 0.99441540f, 0.99937844f,
    0.99937844f, 0.99441540f, 0.98453861f, 0.96984631f, 0.95048445f, 0.92664546f, 0.89856625f, 0.86652595f,
    0.83084291f, 0.79187185f, 0.75000000f, 0.70564353f, 0.65924335f, 0.61126047f, 0.56217188f, 0.51246536f,
    0.46263495f, 0.41317591f, 0.36457977f, 0.31732950f, 0.27189466f, 0.22872686f, 0.18825510f, 0.15088159f,
    0.11697778f, 0.08688061f, 0.06088921f, 0.03926189f, 0.02221360f, 0.00991376f, 0.00248461f, 0.00000000f};
static const float COS[32] = {
    1.00000000f,  0.99518472f,  0.98078525f,  0.95694035f,  0.92387950f,  0.88192129f,  0.83146960f,
    0.77301043f,  0.70710677f,  0.63439327f,  0.55557024f,  0.47139674f,  0.38268343f,  0.29028466f,
    0.19509032f,  0.09801714f,  0.00000000f,  -0.09801714f, -0.19509032f, -0.29028466f, -0.38268343f,
    -0.47139674f, -0.55557024f, -0.63439327f, -0.70710677f, -0.77301043f, -0.83146960f, -0.88192129f,
    -0.92387950f, -0.95694035f, -0.98078525f, -0.99518472f};
static const float SIN[32] = {
    -0.00000000f, -0.09801714f, -0.19509032f, -0.29028466f, -0.38268343f, -0.47139674f, -0.55557024f,
    -0.63439327f, -0.70710677f, -0.77301043f, -0.83146960f, -0.88192129f, -0.92387950f, -0.95694035f,
    -0.98078525f, -0.99518472f, -1.00000000f, -0.99518472f, -0.98078525f, -0.95694035f, -0.92387950f,
    -0.88192129f, -0.83146960f, -0.77301043f, -0.70710677f, -0.63439327f, -0.55557024f, -0.47139674f,
    -0.38268343f, -0.29028466f, -0.19509032f, -0.09801714f};
static const uint8_t REVERSED[64] = {0, 32, 16, 48, 8,  40, 24, 56, 4, 36, 20, 52, 12, 44, 28, 60,
                                     2, 34, 18, 50, 10, 42, 26, 58, 6, 38, 22, 54, 14, 46, 30, 62,
                                     1, 33, 17, 49, 9,  41, 25, 57, 5, 37, 21, 53, 13, 45, 29, 61,
                                     3, 35, 19, 51, 11, 43, 27, 59, 7, 39, 23, 55, 15, 47, 31, 63};

/* Fast Fourier transform: reorder the input, then combine it in six rounds of butterflies. */
void ewids_fft64(float re[EWIDS_FFT_N], float im[EWIDS_FFT_N]) {
    for (int i = 0; i < EWIDS_FFT_N; ++i) {
        const int j = REVERSED[i];
        if (i < j) {
            const float r = re[i], m = im[i];
            re[i] = re[j], im[i] = im[j];
            re[j] = r, im[j] = m;
        }
    }
    for (int half = 1, stride = 32; half < EWIDS_FFT_N; half *= 2, stride /= 2) {
        for (int start = 0; start < EWIDS_FFT_N; start += 2 * half) {
            for (int k = 0; k < half; ++k) {
                const int a = start + k, b = a + half;
                const float c = COS[k * stride], s = SIN[k * stride];
                const float r = re[b] * c - im[b] * s, m = re[b] * s + im[b] * c;
                re[b] = re[a] - r, im[b] = im[a] - m;
                re[a] += r, im[a] += m;
            }
        }
    }
}

static float mean(const float x[EWIDS_FFT_N]) {
    float sum = 0;
    for (int i = 0; i < EWIDS_FFT_N; ++i) {
        sum += x[i];
    }
    return sum / EWIDS_FFT_N;
}

/* How strong every rhythm is: remove the mean, fade the ends out with the Hann window, transform, take the
 * squares. */
void ewids_power_spectrum(const float x[EWIDS_FFT_N], float power[EWIDS_FFT_N / 2]) {
    float re[EWIDS_FFT_N], im[EWIDS_FFT_N];
    const float centre = mean(x);
    for (int i = 0; i < EWIDS_FFT_N; ++i) {
        re[i] = (x[i] - centre) * HANN[i];
        im[i] = 0;
    }
    ewids_fft64(re, im);
    for (int k = 0; k < EWIDS_FFT_N / 2; ++k) {
        power[k] = re[k + 1] * re[k + 1] + im[k + 1] * im[k + 1];
    }
}

/* Differences of neighbours (first level) and of neighbouring pairs (second level), compared with the whole
 * energy. Large when frames come in short bursts. */
float ewids_haar_ratio(const float x[EWIDS_FFT_N]) {
    float approximation[EWIDS_FFT_N / 2], energy = 0, detail = 0;
    const float centre = mean(x);
    for (int i = 0; i < EWIDS_FFT_N; i += 2) {
        const float a = x[i] - centre, b = x[i + 1] - centre;
        energy += a * a + b * b;
        detail += 0.5f * (a - b) * (a - b);
        approximation[i / 2] = a + b; /* scaled by sqrt(2) */
    }
    for (int i = 0; i < EWIDS_FFT_N / 2; i += 2) {
        const float d = approximation[i] - approximation[i + 1];
        detail += 0.25f * d * d;
    }
    return energy > 1e-9f ? fminf(1.0f, detail / energy) : 0.0f;
}

float ewids_median3(float a, float b, float c) { return fmaxf(fminf(a, b), fminf(fmaxf(a, b), c)); }
