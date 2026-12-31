/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <vector>

#include <faiss/Clustering.h>
#include <faiss/impl/AdditiveQuantizer.h>

#include <faiss/utils/approx_topk/mode.h>

namespace faiss {


struct ResidualQuantizer : AdditiveQuantizer {

    using train_type_t = int;

    train_type_t train_type = Train_progressive_dim;

    static const int Train_default = 0;

    static const int Train_progressive_dim = 1;

    static const int Train_refine_codebook = 2;

    int niter_codebook_refine = 5;

    static const int Train_top_beam = 1024;

    static const int Skip_codebook_tables = 2048;

    int max_beam_size = 5;

    int use_beam_LUT = 0;

    ApproxTopK_mode_t approx_topk_mode = ApproxTopK_mode_t::EXACT_TOPK;

    ProgressiveDimClusteringParameters cp;

    ProgressiveDimIndexFactory* assign_index_factory = nullptr;

    ResidualQuantizer(
            size_t d,
            const std::vector<size_t>& nbits,
            Search_type_t search_type = ST_decompress);

    ResidualQuantizer(
            size_t d,
            size_t M,
            size_t nbits,
            Search_type_t search_type = ST_decompress);

    ResidualQuantizer();

    void train(size_t n, const float* x) override;

    void initialize_from(const ResidualQuantizer& other, int skip_M = 0);

    float retrain_AQ_codebook(size_t n, const float* x);

    void compute_codes_add_centroids(
            const float* x,
            uint8_t* codes,
            size_t n,
            const float* centroids = nullptr) const override;

    void refine_beam(
            size_t n,
            size_t beam_size,
            const float* residuals,
            int new_beam_size,
            int32_t* new_codes,
            float* new_residuals = nullptr,
            float* new_distances = nullptr) const;

    void refine_beam_LUT(
            size_t n,
            const float* query_norms,
            const float* query_cp,
            int new_beam_size,
            int32_t* new_codes,
            float* new_distances = nullptr) const;

    size_t memory_per_point(int beam_size = -1) const;
};

}
