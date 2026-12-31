/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/IndexIVF.h>
#include <faiss/VectorTransform.h>

namespace faiss {

struct IndexIVFIndependentQuantizer : Index {
    Index* quantizer = nullptr;

    VectorTransform* vt = nullptr;

    IndexIVF* index_ivf = nullptr;

    bool own_fields = false;

    IndexIVFIndependentQuantizer(
            Index* quantizer,
            IndexIVF* index_ivf,
            VectorTransform* vt = nullptr);

    IndexIVFIndependentQuantizer() {}

    void train(idx_t n, const float* x) override;

    void add(idx_t n, const float* x) override;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void reset() override;

    ~IndexIVFIndependentQuantizer() override;
};

}
