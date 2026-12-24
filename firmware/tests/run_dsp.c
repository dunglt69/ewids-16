/* Read signals of 64 numbers. For each, print the FFT after mean removal and a Hann window, then the Haar
 * ratio. `tools/verify_dsp.py` compares the output with NumPy and MATLAB. */
#include "ewids_dsp.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    float x[EWIDS_FFT_N];
    int n = 0;
    while (scanf("%f", &x[n]) == 1) {
        if (++n < EWIDS_FFT_N) {
            continue;
        }
        n = 0;
        float re[EWIDS_FFT_N], im[EWIDS_FFT_N] = {0}, mean = 0;
        for (int i = 0; i < EWIDS_FFT_N; ++i) {
            mean += x[i] / EWIDS_FFT_N;
        }
        for (int i = 0; i < EWIDS_FFT_N; ++i) {
            const float angle = 6.28318530718f * (float)i / (EWIDS_FFT_N - 1);
            re[i] = (x[i] - mean) * 0.5f * (1 - cosf(angle));
        }
        ewids_fft64(re, im);
        for (int i = 0; i < EWIDS_FFT_N; ++i) {
            printf("%.9g ", (double)re[i]);
        }
        for (int i = 0; i < EWIDS_FFT_N; ++i) {
            printf("%.9g ", (double)im[i]);
        }
        printf("%.9g\n", (double)ewids_haar_ratio(x));
    }
    return n != 0;
}
