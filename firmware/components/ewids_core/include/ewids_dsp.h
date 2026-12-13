#ifndef EWIDS_DSP_H
#define EWIDS_DSP_H

#include <stddef.h>
#include <stdint.h>

#if defined(ESP_PLATFORM)
#include "sdkconfig.h"
#endif

#include "ewids_attr.h"

#if defined(__XTENSA__) && defined(CONFIG_IDF_TARGET_ESP32S3)
#define EWIDS_PIE_SIMD_ENABLED 1
#else
#define EWIDS_PIE_SIMD_ENABLED 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define EWIDS_FFT_N 64

/* Exact 64-point Radix-2 DIT FFT using precomputed 32-entry twiddle LUT in .rodata (0 trig calls at runtime) */
void ewids_fft64_radix2(float re[EWIDS_FFT_N], float im[EWIDS_FFT_N]);

/* Branch-minimal 3-point median filter */
float ewids_median3f(float a, float b, float c);

/* 2-level 1D Haar Discrete Wavelet Transform detail-to-total energy ratio over 64 bins */
float ewids_haar_dwt_burst_ratio(const float ring64[EWIDS_FFT_N], float mean_val);

#ifdef EWIDS_REFERENCE_KERNELS
/* Xtensa LX7 PIE 128-bit SIMD and scalar dot-product kernels (offline/QEMU reference only) */
int64_t ewids_dotprod_s16_scalar(const int16_t* a, const int16_t* b, size_t len);
int64_t ewids_dotprod_s16_pie_simd(const int16_t* a16, const int16_t* b16, size_t len_mult8);
int32_t ewids_dotprod_s8_scalar(const int8_t* a, const int8_t* b, size_t len);
int32_t ewids_dotprod_s8_pie_simd(const int8_t* a16, const int8_t* b16, size_t len_mult16);

/* Matrix-vector primitives used by reference quantized inference kernels (16-byte aligned) */
void ewids_matvec_s16_w16(const int16_t* x16, const int16_t* w_mat, int n_rows, int64_t* out_acc, int use_simd);
void ewids_matvec_s16_w8(const int16_t* x8, const int16_t* w_mat, int n_rows, int64_t* out_acc, int use_simd);
void ewids_matvec_s8_w16(const int8_t* x16, const int8_t* w_mat, int n_rows, int32_t* out_acc, int use_simd);
#endif

#ifdef __cplusplus
}
#endif

#endif /* EWIDS_DSP_H */
