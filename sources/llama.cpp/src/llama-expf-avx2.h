#pragma once

// exp() for 4 floats at once, bit for bit what the C library's expf() returns (glibc on x86-64 with FMA).
//
// glibc's expf is a fixed recipe (Szabolcs Nagy's "exp2f" algorithm): the value goes to double, k = round(x*32/ln2),
// r = x*32/ln2 - k, the result is tab[k mod 32] * 2^(k div 32) * (C0*r^3 + C1*r^2 + C2*r + 1), rounded to float once.
// On processors with FMA glibc runs it with five fused multiply-adds. The code below does the same double operations
// in the same order with 4 values per vector, so every lane gets the same bits as a call of expf().
// It is only valid for |x| < 88 (the range expf handles without its special cases); callers check that and use expf()
// itself otherwise. tests/bench-sampler-vocab.cpp compares it with expf() for EVERY float in that range, and the
// sampler compares about two million values once at the first use and stays on expf() if any differs.

// The functions carry their own target attribute, so the file they are used in does not have to be built for AVX2;
// llama_expf4_cpu_ok() says whether this processor can run them.

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define LLAMA_HAVE_EXPF4 1
#define LLAMA_EXPF4_TARGET __attribute__((target("avx2,fma")))

#include <immintrin.h>
#include <cstdint>

alignas(32) static const uint64_t llama_expf4_tab[32] = {   // 2^(i/32) with the exponent field reduced by i (glibc's __exp2f_data.tab)
    0x3ff0000000000000, 0x3fefd9b0d3158574, 0x3fefb5586cf9890f, 0x3fef9301d0125b51,
    0x3fef72b83c7d517b, 0x3fef54873168b9aa, 0x3fef387a6e756238, 0x3fef1e9df51fdee1,
    0x3fef06fe0a31b715, 0x3feef1a7373aa9cb, 0x3feedea64c123422, 0x3feece086061892d,
    0x3feebfdad5362a27, 0x3feeb42b569d4f82, 0x3feeab07dd485429, 0x3feea47eb03a5585,
    0x3feea09e667f3bcd, 0x3fee9f75e8ec5f74, 0x3feea11473eb0187, 0x3feea589994cce13,
    0x3feeace5422aa0db, 0x3feeb737b0cdc5e5, 0x3feec49182a3f090, 0x3feed503b23e255d,
    0x3feee89f995ad3ad, 0x3feeff76f2fb5e47, 0x3fef199bdd85529c, 0x3fef3720dcef9069,
    0x3fef5818dcfba487, 0x3fef7c97337b9b5f, 0x3fefa4afa2a490da, 0x3fefd0765b6e4540,
};

static inline bool llama_expf4_cpu_ok() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}

// true when all 8 floats have |x| < 88 (no infinity, no NaN): the range llama_expf4 is valid for
LLAMA_EXPF4_TARGET static inline bool llama_expf4_in_range(__m256 x) {
    const __m256i ax = _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7fffffff));
    return _mm256_movemask_epi8(_mm256_cmpgt_epi32(_mm256_set1_epi32(0x42b00000), ax)) == -1;
}

LLAMA_EXPF4_TARGET static inline __m128 llama_expf4(__m128 x) {
    const __m256d inv_ln2_n = _mm256_set1_pd(0x1.71547652b82fep+5);     // 32/ln 2
    const __m256d shift     = _mm256_set1_pd(0x1.8p+52);
    const __m256d c0        = _mm256_set1_pd(0x1.c6af84b912394p-20);
    const __m256d c1        = _mm256_set1_pd(0x1.ebfce50fac4f3p-13);
    const __m256d c2        = _mm256_set1_pd(0x1.62e42ff0c52d6p-6);

    const __m256d xd = _mm256_cvtps_pd(x);
    const __m256d ks = _mm256_fmadd_pd(inv_ln2_n, xd, shift);           // k + shift: the low bits of the double are k
    const __m256i ki = _mm256_castpd_si256(ks);
    const __m256d kd = _mm256_sub_pd(ks, shift);
    const __m256d r  = _mm256_fmsub_pd(inv_ln2_n, xd, kd);              // x*32/ln2 - k, fused as in glibc
    alignas(32) uint64_t k4[4];                                          // table look-ups with plain loads (gather instructions are slow)
    _mm256_store_si256((__m256i *) k4, ki);
    __m256i t = _mm256_set_epi64x((long long) llama_expf4_tab[k4[3] & 31], (long long) llama_expf4_tab[k4[2] & 31],
                                  (long long) llama_expf4_tab[k4[1] & 31], (long long) llama_expf4_tab[k4[0] & 31]);
    t = _mm256_add_epi64(t, _mm256_slli_epi64(ki, 47));                 // + (k div 32) in the exponent field
    const __m256d z  = _mm256_fmadd_pd(c0, r, c1);
    const __m256d r2 = _mm256_mul_pd(r, r);
    __m256d y = _mm256_fmadd_pd(c2, r, _mm256_set1_pd(1.0));
    y = _mm256_fmadd_pd(z, r2, y);
    y = _mm256_mul_pd(y, _mm256_castsi256_pd(t));
    return _mm256_cvtpd_ps(y);
}

#endif
