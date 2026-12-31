/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once


#ifdef __AVX2__

#include <immintrin.h>

namespace faiss {

inline void transpose_8x2(
        const __m256 i0,
        const __m256 i1,
        __m256& o0,
        __m256& o1) {

    const __m256 r0 = _mm256_permute2f128_ps(i0, i1, _MM_SHUFFLE(0, 2, 0, 0));
    const __m256 r1 = _mm256_permute2f128_ps(i0, i1, _MM_SHUFFLE(0, 3, 0, 1));

    o0 = _mm256_shuffle_ps(r0, r1, _MM_SHUFFLE(2, 0, 2, 0));
    o1 = _mm256_shuffle_ps(r0, r1, _MM_SHUFFLE(3, 1, 3, 1));
}

inline void transpose_8x4(
        const __m256 i0,
        const __m256 i1,
        const __m256 i2,
        const __m256 i3,
        __m256& o0,
        __m256& o1,
        __m256& o2,
        __m256& o3) {

    const __m256 r0 = _mm256_permute2f128_ps(i0, i2, _MM_SHUFFLE(0, 2, 0, 0));
    const __m256 r1 = _mm256_permute2f128_ps(i1, i3, _MM_SHUFFLE(0, 2, 0, 0));
    const __m256 r2 = _mm256_permute2f128_ps(i0, i2, _MM_SHUFFLE(0, 3, 0, 1));
    const __m256 r3 = _mm256_permute2f128_ps(i1, i3, _MM_SHUFFLE(0, 3, 0, 1));

    const __m256 t0 = _mm256_shuffle_ps(r0, r2, _MM_SHUFFLE(2, 0, 2, 0));
    const __m256 t1 = _mm256_shuffle_ps(r0, r2, _MM_SHUFFLE(3, 1, 3, 1));
    const __m256 t2 = _mm256_shuffle_ps(r1, r3, _MM_SHUFFLE(2, 0, 2, 0));
    const __m256 t3 = _mm256_shuffle_ps(r1, r3, _MM_SHUFFLE(3, 1, 3, 1));

    o0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(2, 0, 2, 0));
    o1 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(2, 0, 2, 0));
    o2 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 1, 3, 1));
    o3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 1, 3, 1));
}

inline void transpose_8x8(
        const __m256 i0,
        const __m256 i1,
        const __m256 i2,
        const __m256 i3,
        const __m256 i4,
        const __m256 i5,
        const __m256 i6,
        const __m256 i7,
        __m256& o0,
        __m256& o1,
        __m256& o2,
        __m256& o3,
        __m256& o4,
        __m256& o5,
        __m256& o6,
        __m256& o7) {

    const __m256 r0 = _mm256_unpacklo_ps(i0, i1);
    const __m256 r1 = _mm256_unpackhi_ps(i0, i1);
    const __m256 r2 = _mm256_unpacklo_ps(i2, i3);
    const __m256 r3 = _mm256_unpackhi_ps(i2, i3);
    const __m256 r4 = _mm256_unpacklo_ps(i4, i5);
    const __m256 r5 = _mm256_unpackhi_ps(i4, i5);
    const __m256 r6 = _mm256_unpacklo_ps(i6, i7);
    const __m256 r7 = _mm256_unpackhi_ps(i6, i7);

    const __m256 rr0 = _mm256_shuffle_ps(r0, r2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 rr1 = _mm256_shuffle_ps(r0, r2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 rr2 = _mm256_shuffle_ps(r1, r3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 rr3 = _mm256_shuffle_ps(r1, r3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 rr4 = _mm256_shuffle_ps(r4, r6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 rr5 = _mm256_shuffle_ps(r4, r6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m256 rr6 = _mm256_shuffle_ps(r5, r7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m256 rr7 = _mm256_shuffle_ps(r5, r7, _MM_SHUFFLE(3, 2, 3, 2));

    o0 = _mm256_permute2f128_ps(rr0, rr4, 0x20);
    o1 = _mm256_permute2f128_ps(rr1, rr5, 0x20);
    o2 = _mm256_permute2f128_ps(rr2, rr6, 0x20);
    o3 = _mm256_permute2f128_ps(rr3, rr7, 0x20);
    o4 = _mm256_permute2f128_ps(rr0, rr4, 0x31);
    o5 = _mm256_permute2f128_ps(rr1, rr5, 0x31);
    o6 = _mm256_permute2f128_ps(rr2, rr6, 0x31);
    o7 = _mm256_permute2f128_ps(rr3, rr7, 0x31);
}

}

#endif
