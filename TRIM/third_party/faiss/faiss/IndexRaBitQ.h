/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/IndexFlatCodes.h>
#include <faiss/impl/RaBitQuantizer.h>

namespace faiss {

struct RaBitQSearchParameters : SearchParameters {
    uint8_t qb = 0;
};

struct IndexRaBitQ : IndexFlatCodes {
    RaBitQuantizer rabitq;

    std::vector<float> center;

    uint8_t qb = 0;

    IndexRaBitQ();

    IndexRaBitQ(idx_t d, MetricType metric = METRIC_L2);

    void train(idx_t n, const float* x) override;

    void sa_encode(idx_t n, const float* x, uint8_t* bytes) const override;
    void sa_decode(idx_t n, const uint8_t* bytes, float* x) const override;

    FlatCodesDistanceComputer* get_FlatCodesDistanceComputer() const override;

    FlatCodesDistanceComputer* get_quantized_distance_computer(
            const uint8_t qb_in) const;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void range_search(
            idx_t n,
            const float* x,
            float radius,
            RangeSearchResult* result,
            const SearchParameters* params = nullptr) const override;
};

}
