/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <faiss/MetricType.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/Quantizer.h>

namespace faiss {

struct RaBitQuantizer : Quantizer {
    float* centroid = nullptr;

    MetricType metric_type = MetricType::METRIC_L2;

    RaBitQuantizer(size_t d = 0, MetricType metric = MetricType::METRIC_L2);

    void train(size_t n, const float* x) override;

    void compute_codes(const float* x, uint8_t* codes, size_t n) const override;

    void compute_codes_core(
            const float* x,
            uint8_t* codes,
            size_t n,
            const float* centroid_in) const;

    void decode(const uint8_t* codes, float* x, size_t n) const override;

    void decode_core(
            const uint8_t* codes,
            float* x,
            size_t n,
            const float* centroid_in) const;

    FlatCodesDistanceComputer* get_distance_computer(
            uint8_t qb,
            const float* centroid_in = nullptr) const;
};

}
