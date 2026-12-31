/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <limits>
#include <utility>

#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/Heap.h>

namespace faiss {


template <typename C, uint32_t NBUCKETS, uint32_t N>
struct HeapWithBuckets {
};

template <uint32_t NBUCKETS, uint32_t N>
struct HeapWithBuckets<CMax<float, int>, NBUCKETS, N> {
    static void addn(
            const uint32_t n,
            const float* const __restrict distances,
            const uint32_t k,
            float* const __restrict bh_val,
            int32_t* const __restrict bh_ids) {
        bs_addn(1, n, distances, k, bh_val, bh_ids);
    }

    static void bs_addn(
            const uint32_t beam_size,
            const uint32_t n_per_beam,
            const float* const __restrict distances,
            const uint32_t k,
            float* const __restrict bh_val,
            int32_t* const __restrict bh_ids) {

        using C = CMax<float, int>;

        for (uint32_t beam_index = 0; beam_index < beam_size; beam_index++) {
            float min_distances_i[N][NBUCKETS];
            int min_indices_i[N][NBUCKETS];

            for (uint32_t p = 0; p < N; p++) {
                for (uint32_t j = 0; j < NBUCKETS; j++) {
                    min_distances_i[p][j] = std::numeric_limits<float>::max();
                    min_indices_i[p][j] = 0;
                }
            }

            const uint32_t nb = (n_per_beam / NBUCKETS) * NBUCKETS;

            for (uint32_t ip = 0; ip < nb; ip += NBUCKETS) {
                for (uint32_t j = 0; j < NBUCKETS; j++) {
                    const int index = j + ip + n_per_beam * beam_index;
                    const float distance = distances[index];

                    int index_candidate = index;
                    float distance_candidate = distance;

                    for (uint32_t p = 0; p < N; p++) {
                        if (distance_candidate < min_distances_i[p][j]) {
                            std::swap(
                                    distance_candidate, min_distances_i[p][j]);
                            std::swap(index_candidate, min_indices_i[p][j]);
                        }
                    }
                }
            }

            for (uint32_t p = 0; p < N; p++) {
                for (uint32_t j = 0; j < NBUCKETS; j++) {

                    if (C::cmp2(bh_val[0],
                                min_distances_i[p][j],
                                bh_ids[0],
                                min_indices_i[p][j])) {
                        heap_replace_top<C>(
                                k,
                                bh_val,
                                bh_ids,
                                min_distances_i[p][j],
                                min_indices_i[p][j]);
                    }
                }
            }

            for (uint32_t ip = nb; ip < n_per_beam; ip++) {
                const int32_t index = ip + n_per_beam * beam_index;
                const float value = distances[index];

                if (C::cmp(bh_val[0], value)) {
                    heap_replace_top<C>(k, bh_val, bh_ids, value, index);
                }
            }
        }
    }
};

}
