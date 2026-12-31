/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef FAISS_INDEX_BINARY_FROM_FLOAT_H
#define FAISS_INDEX_BINARY_FROM_FLOAT_H

#include <faiss/IndexBinary.h>

namespace faiss {

struct Index;

struct IndexBinaryFromFloat : IndexBinary {
    Index* index = nullptr;

    bool own_fields = false;

    IndexBinaryFromFloat();

    explicit IndexBinaryFromFloat(Index* index);

    ~IndexBinaryFromFloat();

    void add(idx_t n, const uint8_t* x) override;

    void reset() override;

    void search(
            idx_t n,
            const uint8_t* x,
            idx_t k,
            int32_t* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void train(idx_t n, const uint8_t* x) override;
};

}

#endif
