#include "ewids_dsp.h"

#ifdef EWIDS_REFERENCE_KERNELS

EWIDS_HOT_FN int64_t ewids_dotprod_s16_scalar(const int16_t* a, const int16_t* b, size_t len) {
    int64_t acc = 0;
    for (size_t i = 0; i < len; ++i) {
        acc += (int64_t)a[i] * (int64_t)b[i];
    }
    return acc;
}

int64_t ewids_dotprod_s16_pie_simd(const int16_t* a16, const int16_t* b16, size_t len_mult8) {
#if defined(__XTENSA__) && defined(CONFIG_IDF_TARGET_ESP32S3)
    const int16_t* pa = a16;
    const int16_t* pb = b16;
    uint32_t acc_lo = 0, acc_hi = 0;
    if (len_mult8 == 16U) {
        __asm__ volatile (
            "ee.zero.accx\n"
            "ee.vld.128.ip q0, %[pa], 16\n"
            "ee.vld.128.ip q1, %[pb], 16\n"
            "ee.vld.128.ip q2, %[pa], 16\n"
            "ee.vmulas.s16.accx.ld.ip q3, %[pb], 16, q0, q1\n"
            "ee.vmulas.s16.accx q2, q3\n"
            "rur.accx_0 %[lo]\n"
            "rur.accx_1 %[hi]\n"
            : [pa] "+r" (pa), [pb] "+r" (pb), [lo] "=&r" (acc_lo), [hi] "=&r" (acc_hi)
            :
            : "memory"
        );
        return (int64_t)(int8_t)(acc_hi & 0xFFu) * 4294967296LL + (int64_t)acc_lo;
    }
    if (len_mult8 == 8U) {
        __asm__ volatile (
            "ee.zero.accx\n"
            "ee.vld.128.ip q0, %[pa], 16\n"
            "ee.vld.128.ip q1, %[pb], 16\n"
            "ee.vmulas.s16.accx q0, q1\n"
            "rur.accx_0 %[lo]\n"
            "rur.accx_1 %[hi]\n"
            : [pa] "+r" (pa), [pb] "+r" (pb), [lo] "=&r" (acc_lo), [hi] "=&r" (acc_hi)
            :
            : "memory"
        );
        return (int64_t)(int8_t)(acc_hi & 0xFFu) * 4294967296LL + (int64_t)acc_lo;
    }
    return ewids_dotprod_s16_scalar(a16, b16, len_mult8);
#else
    return ewids_dotprod_s16_scalar(a16, b16, len_mult8);
#endif
}

int32_t ewids_dotprod_s8_scalar(const int8_t* a, const int8_t* b, size_t len) {
    int32_t acc = 0;
    for (size_t i = 0; i < len; ++i) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}

int32_t ewids_dotprod_s8_pie_simd(const int8_t* a16, const int8_t* b16, size_t len_mult16) {
#if defined(__XTENSA__) && defined(CONFIG_IDF_TARGET_ESP32S3)
    const int8_t* pa = a16;
    const int8_t* pb = b16;
    int32_t result = 0;
    if (len_mult16 == 16U) {
        __asm__ volatile (
            "ee.zero.accx\n"
            "ee.vld.128.ip q0, %[pa], 16\n"
            "ee.vld.128.ip q1, %[pb], 16\n"
            "ee.vmulas.s8.accx q0, q1\n"
            "rur.accx_0 %[res]\n"
            : [pa] "+r" (pa), [pb] "+r" (pb), [res] "=&r" (result)
            :
            : "memory"
        );
        return result;
    }
    return ewids_dotprod_s8_scalar(a16, b16, len_mult16);
#else
    return ewids_dotprod_s8_scalar(a16, b16, len_mult16);
#endif
}

EWIDS_HOT_FN void ewids_matvec_s16_w16(const int16_t* x16, const int16_t* w_mat, int n_rows, int64_t* out_acc, int use_simd) {
#if defined(__XTENSA__) && defined(CONFIG_IDF_TARGET_ESP32S3)
    if (use_simd && n_rows > 0) {
        /* Software-pipelined Xtensa LX7 PIE 128-bit matvec:
         * Overlaps next weight vector load with current 8-lane S16 MAC via ee.vmulas.s16.accx.ld.ip. */
        const int16_t* px = x16;
        const int16_t* pw = w_mat;
        int64_t* po       = out_acc;
        int cnt           = n_rows;
        uint32_t acc_lo = 0, acc_hi = 0;
        __asm__ volatile (
            "ee.vld.128.ip q0, %[px], 16\n"
            "ee.vld.128.ip q1, %[px], 16\n"
            "1:\n"
            "ee.zero.accx\n"
            "ee.vld.128.ip q2, %[pw], 16\n"
            "ee.vmulas.s16.accx.ld.ip q3, %[pw], 16, q0, q2\n"
            "ee.vmulas.s16.accx q1, q3\n"
            "rur.accx_0 %[lo]\n"
            "rur.accx_1 %[hi]\n"
            "sext %[hi], %[hi], 7\n"
            "s32i %[lo], %[po], 0\n"
            "s32i %[hi], %[po], 4\n"
            "addi %[po], %[po], 8\n"
            "addi %[cnt], %[cnt], -1\n"
            "bnez %[cnt], 1b\n"
            : [px] "+r" (px), [pw] "+r" (pw), [po] "+r" (po),
              [cnt] "+r" (cnt), [lo] "=&r" (acc_lo), [hi] "=&r" (acc_hi)
            :
            : "memory"
        );
        return;
    }
#else
    (void)use_simd;
#endif
    for (int j = 0; j < n_rows; ++j) {
        out_acc[j] = ewids_dotprod_s16_scalar(x16, &w_mat[j * 16], 16U);
    }
}

EWIDS_HOT_FN void ewids_matvec_s16_w8(const int16_t* x8, const int16_t* w_mat, int n_rows, int64_t* out_acc, int use_simd) {
#if defined(__XTENSA__) && defined(CONFIG_IDF_TARGET_ESP32S3)
    if (use_simd && n_rows > 0) {
        const int16_t* px = x8;
        const int16_t* pw = w_mat;
        int64_t* po       = out_acc;
        int cnt           = n_rows;
        uint32_t acc_lo = 0, acc_hi = 0;
        __asm__ volatile (
            "ee.vld.128.ip q0, %[px], 16\n"
            "1:\n"
            "ee.zero.accx\n"
            "ee.vld.128.ip q2, %[pw], 16\n"
            "ee.vmulas.s16.accx q0, q2\n"
            "rur.accx_0 %[lo]\n"
            "rur.accx_1 %[hi]\n"
            "sext %[hi], %[hi], 7\n"
            "s32i %[lo], %[po], 0\n"
            "s32i %[hi], %[po], 4\n"
            "addi %[po], %[po], 8\n"
            "addi %[cnt], %[cnt], -1\n"
            "bnez %[cnt], 1b\n"
            : [px] "+r" (px), [pw] "+r" (pw), [po] "+r" (po),
              [cnt] "+r" (cnt), [lo] "=&r" (acc_lo), [hi] "=&r" (acc_hi)
            :
            : "memory"
        );
        return;
    }
#else
    (void)use_simd;
#endif
    for (int j = 0; j < n_rows; ++j) {
        out_acc[j] = ewids_dotprod_s16_scalar(x8, &w_mat[j * 8], 8U);
    }
}

void ewids_matvec_s8_w16(const int8_t* x16, const int8_t* w_mat, int n_rows, int32_t* out_acc, int use_simd) {
#if defined(__XTENSA__) && defined(CONFIG_IDF_TARGET_ESP32S3)
    if (use_simd && n_rows > 0) {
        const int8_t* px = x16;
        const int8_t* pw = w_mat;
        int32_t* po      = out_acc;
        int cnt          = n_rows;
        int32_t acc      = 0;
        __asm__ volatile (
            "ee.vld.128.ip q0, %[px], 16\n"
            "1:\n"
            "ee.zero.accx\n"
            "ee.vld.128.ip q2, %[pw], 16\n"
            "ee.vmulas.s8.accx q0, q2\n"
            "rur.accx_0 %[acc]\n"
            "s32i %[acc], %[po], 0\n"
            "addi %[po], %[po], 4\n"
            "addi %[cnt], %[cnt], -1\n"
            "bnez %[cnt], 1b\n"
            : [px] "+r" (px), [pw] "+r" (pw), [po] "+r" (po),
              [cnt] "+r" (cnt), [acc] "=&r" (acc)
            :
            : "memory"
        );
        return;
    }
#else
    (void)use_simd;
#endif
    for (int j = 0; j < n_rows; ++j) {
        out_acc[j] = ewids_dotprod_s8_scalar(x16, &w_mat[j * 16], 16U);
    }
}

#else
typedef int ewids_simd_reference_only_t;
#endif
