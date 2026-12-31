/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_INDEX_BINARY_H
#define FAISS_INDEX_BINARY_H

#include <cstdio>
#include <sstream>
#include <string>
#include <typeinfo>

#include <faiss/Index.h>

namespace faiss {

struct IDSelector;
struct RangeSearchResult;

struct IndexBinary {
    using component_t = uint8_t;
    using distance_t = int32_t;

    int d = 0;
    int code_size = 0;
    idx_t ntotal = 0;
    bool verbose = false;

    bool is_trained = true;

    MetricType metric_type = METRIC_L2;

    explicit IndexBinary(idx_t d = 0, MetricType metric = METRIC_L2);

    virtual ~IndexBinary();

    virtual void train(idx_t n, const uint8_t* x);

    virtual void add(idx_t n, const uint8_t* x) = 0;

    virtual void add_with_ids(idx_t n, const uint8_t* x, const idx_t* xids);

    virtual void search(
            idx_t n,
            const uint8_t* x,
            idx_t k,
            int32_t* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const = 0;

    virtual void range_search(
            idx_t n,
            const uint8_t* x,
            int radius,
            RangeSearchResult* result,
            const SearchParameters* params = nullptr) const;

    void assign(idx_t n, const uint8_t* x, idx_t* labels, idx_t k = 1) const;

    virtual void reset() = 0;

    virtual size_t remove_ids(const IDSelector& sel);

    virtual void reconstruct(idx_t key, uint8_t* recons) const;

    virtual void reconstruct_n(idx_t i0, idx_t ni, uint8_t* recons) const;

    virtual void search_and_reconstruct(
            idx_t n,
            const uint8_t* x,
            idx_t k,
            int32_t* distances,
            idx_t* labels,
            uint8_t* recons,
            const SearchParameters* params = nullptr) const;

    void display() const;

    virtual void merge_from(IndexBinary& otherIndex, idx_t add_id = 0);

    virtual void check_compatible_for_merge(
            const IndexBinary& otherIndex) const;

    virtual size_t sa_code_size() const;

    virtual void add_sa_codes(idx_t n, const uint8_t* codes, const idx_t* xids);
};

}

#endif
