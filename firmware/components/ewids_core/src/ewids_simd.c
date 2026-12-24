/* The matrix product of the model, in plain C and with the vector instructions of the ESP32-S3 (PIE). One
 * instruction multiplies and adds 16 pairs of INT8 numbers, or 8 pairs of INT16 numbers. */
#include "ewids_dsp.h"

#if defined(__XTENSA__)
#include "sdkconfig.h"
#endif

/* The loops load one row while multiplying the previous one. ACCX is a 40-bit accumulator, wide enough for
 * 16 products of 16-bit numbers. Its low word already holds any sum of 16 products of 8-bit numbers. */
void ewids_matvec_s16(const int16_t x[16], const int16_t w[256], int64_t out[16], bool simd) {
#if CONFIG_IDF_TARGET_ESP32S3
    if (simd) {
        int rows = 16;
        uint32_t lo, hi;
        __asm__ volatile(
            "ee.vld.128.ip q0, %[x], 16\n"
            "ee.vld.128.ip q1, %[x], 16\n"
            "1:\n"
            "ee.zero.accx\n"
            "ee.vld.128.ip q2, %[w], 16\n"
            "ee.vmulas.s16.accx.ld.ip q3, %[w], 16, q0, q2\n"
            "ee.vmulas.s16.accx q1, q3\n"
            "rur.accx_0 %[lo]\n"
            "rur.accx_1 %[hi]\n"
            "sext %[hi], %[hi], 7\n"
            "s32i %[lo], %[out], 0\n"
            "s32i %[hi], %[out], 4\n"
            "addi %[out], %[out], 8\n"
            "addi %[rows], %[rows], -1\n"
            "bnez %[rows], 1b\n"
            : [x] "+r"(x), [w] "+r"(w), [out] "+r"(out), [rows] "+r"(rows), [lo] "=&r"(lo), [hi] "=&r"(hi)
            :
            : "memory");
        return;
    }
#else
    (void)simd;
#endif
    for (int j = 0; j < 16; ++j) {
        int64_t sum = 0;
        for (int i = 0; i < 16; ++i) {
            sum += (int64_t)x[i] * w[16 * j + i];
        }
        out[j] = sum;
    }
}

void ewids_matvec_s8(const int8_t x[16], const int8_t w[256], int32_t out[16], bool simd) {
#if CONFIG_IDF_TARGET_ESP32S3
    if (simd) {
        int rows = 16;
        uint32_t sum;
        __asm__ volatile("ee.vld.128.ip q0, %[x], 16\n"
                         "1:\n"
                         "ee.zero.accx\n"
                         "ee.vld.128.ip q1, %[w], 16\n"
                         "ee.vmulas.s8.accx q0, q1\n"
                         "rur.accx_0 %[sum]\n"
                         "s32i %[sum], %[out], 0\n"
                         "addi %[out], %[out], 4\n"
                         "addi %[rows], %[rows], -1\n"
                         "bnez %[rows], 1b\n"
                         : [x] "+r"(x), [w] "+r"(w), [out] "+r"(out), [rows] "+r"(rows), [sum] "=&r"(sum)
                         :
                         : "memory");
        return;
    }
#else
    (void)simd;
#endif
    for (int j = 0; j < 16; ++j) {
        int32_t sum = 0; /* `out` may overlap the inputs, so a sum in memory would be slow */
        for (int i = 0; i < 16; ++i) {
            sum += x[i] * w[16 * j + i];
        }
        out[j] = sum;
    }
}
