/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef FAISS_PRODUCT_QUANTIZER_H
#define FAISS_PRODUCT_QUANTIZER_H

#include <stdint.h>

#include <vector>

#include <faiss/Clustering.h>
#include <faiss/impl/Quantizer.h>
#include <faiss/impl/platform_macros.h>
#include <faiss/utils/Heap.h>

namespace faiss {

struct ProductQuantizer : Quantizer {
    size_t M;
    size_t nbits;

    size_t dsub;
    size_t ksub;
    bool verbose;

    enum train_type_t {
        Train_default,
        Train_hot_start,
        Train_shared,
        Train_hypercube,
        Train_hypercube_pca,
    };
    train_type_t train_type;

    ClusteringParameters cp;

    Index* assign_index;

    std::vector<float> centroids;

    std::vector<float> transposed_centroids;

    std::vector<float> centroids_sq_lengths;

    float* get_centroids(size_t m, size_t i) {
        return &centroids[(m * ksub + i) * dsub];
    }
    const float* get_centroids(size_t m, size_t i) const {
        return &centroids[(m * ksub + i) * dsub];
    }

    void train(size_t n, const float* x) override;

    ProductQuantizer(
            size_t d,
            size_t M,
            size_t nbits);

    ProductQuantizer();

    void set_derived_values();

    void set_params(const float* centroids, int m);

    void compute_code(const float* x, uint8_t* code) const;

    void compute_codes(const float* x, uint8_t* codes, size_t n) const override;

    void compute_codes_with_assign_index(
            const float* x,
            uint8_t* codes,
            size_t n);

    void decode(const uint8_t* code, float* x) const;
    void decode(const uint8_t* code, float* x, size_t n) const override;

    void compute_code_from_distance_table(const float* tab, uint8_t* code)
            const;

    void compute_distance_table(const float* x, float* dis_table) const;

    void compute_inner_prod_table(const float* x, float* dis_table) const;

    void compute_distance_tables(size_t nx, const float* x, float* dis_tables)
            const;

    void compute_inner_prod_tables(size_t nx, const float* x, float* dis_tables)
            const;

    void search(
            const float* x,
            size_t nx,
            const uint8_t* codes,
            const size_t ncodes,
            float_maxheap_array_t* res,
            bool init_finalize_heap = true) const;

    void search_ip(
            const float* x,
            size_t nx,
            const uint8_t* codes,
            const size_t ncodes,
            float_minheap_array_t* res,
            bool init_finalize_heap = true) const;

    std::vector<float> sdc_table;

    void compute_sdc_table();

    void search_sdc(
            const uint8_t* qcodes,
            size_t nq,
            const uint8_t* bcodes,
            const size_t ncodes,
            float_maxheap_array_t* res,
            bool init_finalize_heap = true) const;

    void sync_transposed_centroids();

    void clear_transposed_centroids();
};

FAISS_API extern int product_quantizer_compute_codes_bs;


struct PQEncoderGeneric {
    uint8_t* code;
    uint8_t offset;
    const int nbits;

    uint8_t reg;

    PQEncoderGeneric(uint8_t* code, int nbits, uint8_t offset = 0);

    void encode(uint64_t x);

    ~PQEncoderGeneric();
};

struct PQEncoder8 {
    uint8_t* code;
    PQEncoder8(uint8_t* code, int nbits);
    void encode(uint64_t x);
};

struct PQEncoder16 {
    uint16_t* code;
    PQEncoder16(uint8_t* code, int nbits);
    void encode(uint64_t x);
};

struct PQDecoderGeneric {
    const uint8_t* code;
    uint8_t offset;
    const int nbits;
    const uint64_t mask;
    uint8_t reg;
    PQDecoderGeneric(const uint8_t* code, int nbits);
    uint64_t decode();
};

struct PQDecoder8 {
    static const int nbits = 8;
    const uint8_t* code;
    PQDecoder8(const uint8_t* code, int nbits);
    uint64_t decode();
};

struct PQDecoder16 {
    static const int nbits = 16;
    const uint16_t* code;
    PQDecoder16(const uint8_t* code, int nbits);
    uint64_t decode();
};

}

#include <faiss/impl/ProductQuantizer-inl.h>

#endif
