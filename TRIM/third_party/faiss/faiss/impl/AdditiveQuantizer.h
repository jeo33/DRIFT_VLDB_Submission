/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <vector>

#include <faiss/Index.h>
#include <faiss/IndexFlat.h>
#include <faiss/impl/Quantizer.h>

namespace faiss {

struct AdditiveQuantizer : Quantizer {
    size_t M;
    std::vector<size_t> nbits;
    std::vector<float> codebooks;

    std::vector<uint64_t> codebook_offsets;
    size_t tot_bits = 0;
    size_t norm_bits = 0;
    size_t total_codebook_size = 0;
    bool only_8bit = false;

    bool verbose = false;
    bool is_trained = false;

    std::vector<float> norm_tabs;
    IndexFlat1D qnorm;

    void compute_codebook_tables();

    std::vector<float> centroid_norms;

    std::vector<float> codebook_cross_products;

    size_t max_mem_distances = 5 * (size_t(1) << 30);

    uint64_t encode_norm(float norm) const;

    uint32_t encode_qcint(float x) const;

    float decode_qcint(uint32_t c) const;

    enum Search_type_t {
        ST_decompress,
        ST_LUT_nonorm,
        ST_norm_from_LUT,
        ST_norm_float,
        ST_norm_qint8,
        ST_norm_qint4,
        ST_norm_cqint8,
        ST_norm_cqint4,

        ST_norm_lsq2x4,
        ST_norm_rq2x4,
    };

    AdditiveQuantizer(
            size_t d,
            const std::vector<size_t>& nbits,
            Search_type_t search_type = ST_decompress);

    AdditiveQuantizer();

    void set_derived_values();

    void train_norm(size_t n, const float* norms);

    void compute_codes(const float* x, uint8_t* codes, size_t n)
            const override {
        compute_codes_add_centroids(x, codes, n);
    }

    virtual void compute_codes_add_centroids(
            const float* x,
            uint8_t* codes,
            size_t n,
            const float* centroids = nullptr) const = 0;

    void pack_codes(
            size_t n,
            const int32_t* codes,
            uint8_t* packed_codes,
            int64_t ld_codes = -1,
            const float* norms = nullptr,
            const float* centroids = nullptr) const;

    void decode(const uint8_t* codes, float* x, size_t n) const override;

    virtual void decode_unpacked(
            const int32_t* codes,
            float* x,
            size_t n,
            int64_t ld_codes = -1) const;


    Search_type_t search_type;

    float norm_min = NAN, norm_max = NAN;

    template <bool is_IP, Search_type_t effective_search_type>
    float compute_1_distance_LUT(const uint8_t* codes, const float* LUT) const;


    void decode_64bit(idx_t n, float* x) const;

    virtual void compute_LUT(
            size_t n,
            const float* xq,
            float* LUT,
            float alpha = 1.0f,
            long ld_lut = -1) const;

    void knn_centroids_inner_product(
            idx_t n,
            const float* xq,
            idx_t k,
            float* distances,
            idx_t* labels) const;

    void compute_centroid_norms(float* norms) const;

    void knn_centroids_L2(
            idx_t n,
            const float* xq,
            idx_t k,
            float* distances,
            idx_t* labels,
            const float* centroid_norms) const;

    virtual ~AdditiveQuantizer();
};

}
