/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#ifdef __AVX2__

#include <immintrin.h>

#include <type_traits>

#include <faiss/impl/code_distance/code_distance-generic.h>

namespace {

inline float horizontal_sum(const __m256 reg) {
    const __m256 h0 = _mm256_hadd_ps(reg, reg);
    const __m256 h1 = _mm256_hadd_ps(h0, h0);

    const __m128 h2 = _mm256_extractf128_ps(h1, 1);
    const __m128 h3 = _mm256_castps256_ps128(h1);

    const __m128 h4 = _mm_add_ss(h2, h3);

    const float hsum = _mm_cvtss_f32(h4);
    return hsum;
}

}

namespace faiss {

template <typename PQDecoderT>
typename std::enable_if<!std::is_same<PQDecoderT, PQDecoder8>::value, float>::
        type inline distance_single_code_avx2(
                const ProductQuantizer& pq,
                const float* sim_table,
                const uint8_t* code) {
    return distance_single_code_generic<PQDecoderT>(pq, sim_table, code);
}

template <typename PQDecoderT>
typename std::enable_if<std::is_same<PQDecoderT, PQDecoder8>::value, float>::
        type inline distance_single_code_avx2(
                const ProductQuantizer& pq,
                const float* sim_table,
                const uint8_t* code) {
    float result = 0;

    size_t m = 0;
    const size_t pqM16 = pq.M / 16;

    const float* tab = sim_table;

    if (pqM16 > 0) {

        const __m256i ksub = _mm256_set1_epi32(pq.ksub);
        __m256i offsets_0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        offsets_0 = _mm256_mullo_epi32(offsets_0, ksub);

        __m256 partialSum = _mm256_setzero_ps();

        for (m = 0; m < pqM16 * 16; m += 16) {
            const __m128i mm1 = _mm_loadu_si128((const __m128i_u*)(code + m));
            {
                const __m256i idx1 = _mm256_cvtepu8_epi32(mm1);

                const __m256i indices_to_read_from =
                        _mm256_add_epi32(idx1, offsets_0);

                __m256 collected = _mm256_i32gather_ps(
                        tab, indices_to_read_from, sizeof(float));
                tab += pq.ksub * 8;

                partialSum = _mm256_add_ps(partialSum, collected);
            }

            const __m128i mm2 = _mm_unpackhi_epi64(mm1, _mm_setzero_si128());
            {
                const __m256i idx1 = _mm256_cvtepu8_epi32(mm2);

                const __m256i indices_to_read_from =
                        _mm256_add_epi32(idx1, offsets_0);

                __m256 collected = _mm256_i32gather_ps(
                        tab, indices_to_read_from, sizeof(float));
                tab += pq.ksub * 8;

                partialSum = _mm256_add_ps(partialSum, collected);
            }
        }

        result += horizontal_sum(partialSum);
    }

    if (m < pq.M) {
        PQDecoder8 decoder(code + m, pq.nbits);

        for (; m < pq.M; m++) {
            result += tab[decoder.decode()];
            tab += pq.ksub;
        }
    }

    return result;
}

template <typename PQDecoderT>
typename std::enable_if<!std::is_same<PQDecoderT, PQDecoder8>::value, void>::
        type
        distance_four_codes_avx2(
                const ProductQuantizer& pq,
                const float* sim_table,
                const uint8_t* __restrict code0,
                const uint8_t* __restrict code1,
                const uint8_t* __restrict code2,
                const uint8_t* __restrict code3,
                float& result0,
                float& result1,
                float& result2,
                float& result3) {
    distance_four_codes_generic<PQDecoderT>(
            pq,
            sim_table,
            code0,
            code1,
            code2,
            code3,
            result0,
            result1,
            result2,
            result3);
}

template <typename PQDecoderT>
typename std::enable_if<std::is_same<PQDecoderT, PQDecoder8>::value, void>::type
distance_four_codes_avx2(
        const ProductQuantizer& pq,
        const float* sim_table,
        const uint8_t* __restrict code0,
        const uint8_t* __restrict code1,
        const uint8_t* __restrict code2,
        const uint8_t* __restrict code3,
        float& result0,
        float& result1,
        float& result2,
        float& result3) {
    result0 = 0;
    result1 = 0;
    result2 = 0;
    result3 = 0;

    size_t m = 0;
    const size_t pqM16 = pq.M / 16;

    constexpr intptr_t N = 4;

    const float* tab = sim_table;

    if (pqM16 > 0) {
        const __m256i ksub = _mm256_set1_epi32(pq.ksub);
        __m256i offsets_0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        offsets_0 = _mm256_mullo_epi32(offsets_0, ksub);

        __m256 partialSums[N];
        for (intptr_t j = 0; j < N; j++) {
            partialSums[j] = _mm256_setzero_ps();
        }

        for (m = 0; m < pqM16 * 16; m += 16) {
            __m128i mm1[N];
            mm1[0] = _mm_loadu_si128((const __m128i_u*)(code0 + m));
            mm1[1] = _mm_loadu_si128((const __m128i_u*)(code1 + m));
            mm1[2] = _mm_loadu_si128((const __m128i_u*)(code2 + m));
            mm1[3] = _mm_loadu_si128((const __m128i_u*)(code3 + m));

            for (intptr_t j = 0; j < N; j++) {
                const __m256i idx1 = _mm256_cvtepu8_epi32(mm1[j]);

                const __m256i indices_to_read_from =
                        _mm256_add_epi32(idx1, offsets_0);

                __m256 collected = _mm256_i32gather_ps(
                        tab, indices_to_read_from, sizeof(float));

                partialSums[j] = _mm256_add_ps(partialSums[j], collected);
            }
            tab += pq.ksub * 8;

            for (intptr_t j = 0; j < N; j++) {
                const __m128i mm2 =
                        _mm_unpackhi_epi64(mm1[j], _mm_setzero_si128());

                const __m256i idx1 = _mm256_cvtepu8_epi32(mm2);

                const __m256i indices_to_read_from =
                        _mm256_add_epi32(idx1, offsets_0);

                __m256 collected = _mm256_i32gather_ps(
                        tab, indices_to_read_from, sizeof(float));

                partialSums[j] = _mm256_add_ps(partialSums[j], collected);
            }

            tab += pq.ksub * 8;
        }

        result0 += horizontal_sum(partialSums[0]);
        result1 += horizontal_sum(partialSums[1]);
        result2 += horizontal_sum(partialSums[2]);
        result3 += horizontal_sum(partialSums[3]);
    }

    if (m < pq.M) {
        PQDecoder8 decoder0(code0 + m, pq.nbits);
        PQDecoder8 decoder1(code1 + m, pq.nbits);
        PQDecoder8 decoder2(code2 + m, pq.nbits);
        PQDecoder8 decoder3(code3 + m, pq.nbits);
        for (; m < pq.M; m++) {
            result0 += tab[decoder0.decode()];
            result1 += tab[decoder1.decode()];
            result2 += tab[decoder2.decode()];
            result3 += tab[decoder3.decode()];
            tab += pq.ksub;
        }
    }
}

}

#endif
