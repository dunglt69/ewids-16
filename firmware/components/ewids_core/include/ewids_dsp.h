/* Signal processing on the 64 most recent 10 ms bins, and the integer matrix kernels. */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#define EWIDS_FFT_N 64

/* In-place radix-2 FFT. */
void ewids_fft64(float re[EWIDS_FFT_N], float im[EWIDS_FFT_N]);
/* Power of bins 1 to 32 after mean removal and a Hann window. */
void ewids_power_spectrum(const float x[EWIDS_FFT_N], float power[EWIDS_FFT_N / 2]);
/* Share of the energy in the first two levels of Haar detail. */
float ewids_haar_ratio(const float x[EWIDS_FFT_N]);
float ewids_median3(float a, float b, float c);

/* out[j] = sum over i of x[i] * w[16 * j + i]. Both inputs are 16-byte aligned. With `simd` the ESP32-S3
 * vector unit is used, otherwise and on other targets plain C. */
void ewids_matvec_s16(const int16_t x[16], const int16_t w[256], int64_t out[16], bool simd);
void ewids_matvec_s8(const int8_t x[16], const int8_t w[256], int32_t out[16], bool simd);
