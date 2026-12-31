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
class IndexReplicasTemplate : public ThreadedIndex<IndexT> {
   public:
    using component_t = typename IndexT::component_t;
    using distance_t = typename IndexT::distance_t;

    explicit IndexReplicasTemplate(bool threaded = true);

    explicit IndexReplicasTemplate(idx_t d, bool threaded = true);

    explicit IndexReplicasTemplate(int d, bool threaded = true);

    void add_replica(IndexT* index) {
        this->addIndex(index);
    }

    void remove_replica(IndexT* index) {
        this->removeIndex(index);
    }

    void train(idx_t n, const component_t* x) override;

    void add(idx_t n, const component_t* x) override;

    void search(
            idx_t n,
            const component_t* x,
            idx_t k,
            distance_t* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void reconstruct(idx_t, component_t* v) const override;

    void syncWithSubIndexes();

   protected:
    void onAfterAddIndex(IndexT* index) override;

    void onAfterRemoveIndex(IndexT* index) override;
};

using IndexReplicas = IndexReplicasTemplate<Index>;
using IndexBinaryReplicas = IndexReplicasTemplate<IndexBinary>;

}
