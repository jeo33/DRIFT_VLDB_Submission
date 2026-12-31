/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/IndexBinary.h>
#include <faiss/impl/ThreadedIndex.h>

namespace faiss {

template <typename IndexT>
struct IndexShardsTemplate : public ThreadedIndex<IndexT> {
    using component_t = typename IndexT::component_t;
    using distance_t = typename IndexT::distance_t;

    explicit IndexShardsTemplate(
            bool threaded = false,
            bool successive_ids = true);

    explicit IndexShardsTemplate(
            idx_t d,
            bool threaded = false,
            bool successive_ids = true);

    explicit IndexShardsTemplate(
            int d,
            bool threaded = false,
            bool successive_ids = true);

    void add_shard(IndexT* index) {
        this->addIndex(index);
    }

    void remove_shard(IndexT* index) {
        this->removeIndex(index);
    }

    void add(idx_t n, const component_t* x) override;

    void add_with_ids(idx_t n, const component_t* x, const idx_t* xids)
            override;

    void search(
            idx_t n,
            const component_t* x,
            idx_t k,
            distance_t* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void train(idx_t n, const component_t* x) override;

    bool successive_ids;

    virtual void syncWithSubIndexes();

   protected:
    void onAfterAddIndex(IndexT* index) override;

    void onAfterRemoveIndex(IndexT* index) override;
};

using IndexShards = IndexShardsTemplate<Index>;
using IndexBinaryShards = IndexShardsTemplate<IndexBinary>;

}
