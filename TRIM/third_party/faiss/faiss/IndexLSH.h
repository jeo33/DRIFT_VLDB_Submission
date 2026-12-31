/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef INDEX_LSH_H
#define INDEX_LSH_H

#include <vector>

#include <faiss/IndexFlatCodes.h>
#include <faiss/VectorTransform.h>

namespace faiss {

struct IndexLSH : IndexFlatCodes {
    int nbits;
    bool rotate_data;
    bool train_thresholds;

    RandomRotationMatrix rrot;

    std::vector<float> thresholds;

    IndexLSH(
            idx_t d,
            int nbits,
            bool rotate_data = true,
            bool train_thresholds = false);

    const float* apply_preprocess(idx_t n, const float* x) const;

    void train(idx_t n, const float* x) override;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void transfer_thresholds(LinearTransform* vt);

    ~IndexLSH() override {}

    IndexLSH();

    void sa_encode(idx_t n, const float* x, uint8_t* bytes) const override;

    void sa_decode(idx_t n, const uint8_t* bytes, float* x) const override;
};

}

#endif
