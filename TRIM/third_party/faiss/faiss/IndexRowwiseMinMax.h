/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <vector>

#include <faiss/Index.h>
#include <faiss/impl/platform_macros.h>

namespace faiss {


struct IndexRowwiseMinMaxBase : Index {
    Index* index;

    bool own_fields;

    explicit IndexRowwiseMinMaxBase(Index* index);

    IndexRowwiseMinMaxBase();
    ~IndexRowwiseMinMaxBase() override;

    void add(idx_t n, const float* x) override;
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void reset() override;

    virtual void train_inplace(idx_t n, float* x) = 0;
};

struct IndexRowwiseMinMaxFP16 : IndexRowwiseMinMaxBase {
    explicit IndexRowwiseMinMaxFP16(Index* index);

    IndexRowwiseMinMaxFP16();

    void train(idx_t n, const float* x) override;
    void train_inplace(idx_t n, float* x) override;

    size_t sa_code_size() const override;
    void sa_encode(idx_t n, const float* x, uint8_t* bytes) const override;
    void sa_decode(idx_t n, const uint8_t* bytes, float* x) const override;
};

struct IndexRowwiseMinMax : IndexRowwiseMinMaxBase {
    explicit IndexRowwiseMinMax(Index* index);

    IndexRowwiseMinMax();

    void train(idx_t n, const float* x) override;
    void train_inplace(idx_t n, float* x) override;

    size_t sa_code_size() const override;
    void sa_encode(idx_t n, const float* x, uint8_t* bytes) const override;
    void sa_decode(idx_t n, const uint8_t* bytes, float* x) const override;
};

FAISS_API extern int rowwise_minmax_sa_encode_bs;
FAISS_API extern int rowwise_minmax_sa_decode_bs;

}
