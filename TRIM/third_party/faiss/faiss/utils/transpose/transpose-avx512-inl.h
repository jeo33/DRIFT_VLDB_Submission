/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once


#ifdef __AVX512F__

#include <immintrin.h>

namespace faiss {

inline void transpose_16x2(
        const __m512 i0,
        const __m512 i1,
        __m512& o0,
        __m512& o1) {

    const __m512 r0 = _mm512_shuffle_f32x4(i0, i1, _MM_SHUFFLE(2, 0, 2, 0));
    const __m512 r1 = _mm512_shuffle_f32x4(i0, i1, _MM_SHUFFLE(3, 1, 3, 1));

    o0 = _mm512_shuffle_ps(r0, r1, _MM_SHUFFLE(2, 0, 2, 0));
    o1 = _mm512_shuffle_ps(r0, r1, _MM_SHUFFLE(3, 1, 3, 1));
}

inline void transpose_16x4(
        const __m512 i0,
        const __m512 i1,
        const __m512 i2,
        const __m512 i3,
        __m512& o0,
        __m512& o1,
        __m512& o2,
        __m512& o3) {

    const __m512 r0 = _mm512_shuffle_f32x4(i0, i1, _MM_SHUFFLE(2, 0, 2, 0));
    const __m512 r1 = _mm512_shuffle_f32x4(i0, i1, _MM_SHUFFLE(3, 1, 3, 1));
    const __m512 r2 = _mm512_shuffle_f32x4(i2, i3, _MM_SHUFFLE(2, 0, 2, 0));
    const __m512 r3 = _mm512_shuffle_f32x4(i2, i3, _MM_SHUFFLE(3, 1, 3, 1));

    const __m512 t0 = _mm512_shuffle_ps(r0, r1, _MM_SHUFFLE(2, 0, 2, 0));
    const __m512 t1 = _mm512_shuffle_ps(r0, r1, _MM_SHUFFLE(3, 1, 3, 1));
    const __m512 t2 = _mm512_shuffle_ps(r2, r3, _MM_SHUFFLE(2, 0, 2, 0));
    const __m512 t3 = _mm512_shuffle_ps(r2, r3, _MM_SHUFFLE(3, 1, 3, 1));

    const __m512i idx0 = _mm512_set_epi32(
            30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0);
    const __m512i idx1 = _mm512_set_epi32(
            31, 29, 27, 25, 23, 21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1);

    o0 = _mm512_permutex2var_ps(t0, idx0, t2);
    o1 = _mm512_permutex2var_ps(t1, idx0, t3);
    o2 = _mm512_permutex2var_ps(t0, idx1, t2);
    o3 = _mm512_permutex2var_ps(t1, idx1, t3);
}

inline void transpose_16x8(
        const __m512 i0,
        const __m512 i1,
        const __m512 i2,
        const __m512 i3,
        const __m512 i4,
        const __m512 i5,
        const __m512 i6,
        const __m512 i7,
        __m512& o0,
        __m512& o1,
        __m512& o2,
        __m512& o3,
        __m512& o4,
        __m512& o5,
        __m512& o6,
        __m512& o7) {

    const __m512 r0 = _mm512_unpacklo_ps(i0, i1);
    const __m512 r1 = _mm512_unpackhi_ps(i0, i1);
    const __m512 r2 = _mm512_unpacklo_ps(i2, i3);
    const __m512 r3 = _mm512_unpackhi_ps(i2, i3);
    const __m512 r4 = _mm512_unpacklo_ps(i4, i5);
    const __m512 r5 = _mm512_unpackhi_ps(i4, i5);
    const __m512 r6 = _mm512_unpacklo_ps(i6, i7);
    const __m512 r7 = _mm512_unpackhi_ps(i6, i7);

    const __m512 t0 = _mm512_shuffle_ps(r0, r2, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 t1 = _mm512_shuffle_ps(r0, r2, _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 t2 = _mm512_shuffle_ps(r1, r3, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 t3 = _mm512_shuffle_ps(r1, r3, _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 t4 = _mm512_shuffle_ps(r4, r6, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 t5 = _mm512_shuffle_ps(r4, r6, _MM_SHUFFLE(3, 2, 3, 2));
    const __m512 t6 = _mm512_shuffle_ps(r5, r7, _MM_SHUFFLE(1, 0, 1, 0));
    const __m512 t7 = _mm512_shuffle_ps(r5, r7, _MM_SHUFFLE(3, 2, 3, 2));

    const __m512i idx0 = _mm512_set_epi32(
            27, 19, 26, 18, 25, 17, 24, 16, 11, 3, 10, 2, 9, 1, 8, 0);
    const __m512i idx1 = _mm512_set_epi32(
            31, 23, 30, 22, 29, 21, 28, 20, 15, 7, 14, 6, 13, 5, 12, 4);

    o0 = _mm512_permutex2var_ps(t0, idx0, t4);
    o1 = _mm512_permutex2var_ps(t1, idx0, t5);
    o2 = _mm512_permutex2var_ps(t2, idx0, t6);
    o3 = _mm512_permutex2var_ps(t3, idx0, t7);
    o4 = _mm512_permutex2var_ps(t0, idx1, t4);
    o5 = _mm512_permutex2var_ps(t1, idx1, t5);
    o6 = _mm512_permutex2var_ps(t2, idx1, t6);
    o7 = _mm512_permutex2var_ps(t3, idx1, t7);
}

}

#endif
