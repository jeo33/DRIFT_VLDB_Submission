/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/IndexBinary.h>
#include <faiss/utils/WorkerThread.h>
#include <memory>
#include <vector>

namespace faiss {

template <typename IndexT>
class ThreadedIndex : public IndexT {
   public:
    explicit ThreadedIndex(bool threaded);
    explicit ThreadedIndex(int d, bool threaded);

    ~ThreadedIndex() override;

    virtual void addIndex(IndexT* index);

    void removeIndex(IndexT* index);

    void runOnIndex(std::function<void(int, IndexT*)> f);
    void runOnIndex(std::function<void(int, const IndexT*)> f) const;

    void reset() override;

    int count() const {
        return indices_.size();
    }

    IndexT* at(size_t i) {
        return indices_[i].first;
    }

    const IndexT* at(size_t i) const {
        return indices_[i].first;
    }

    bool own_indices = false;

   protected:
    virtual void onAfterAddIndex(IndexT* index);

    virtual void onAfterRemoveIndex(IndexT* index);

   protected:
    static void waitAndHandleFutures(std::vector<std::future<bool>>& v);

    std::vector<std::pair<IndexT*, std::unique_ptr<WorkerThread>>> indices_;

    bool isThreaded_;
};

}

#include <faiss/impl/ThreadedIndex-inl.h>
