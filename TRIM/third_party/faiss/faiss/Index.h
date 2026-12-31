/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef FAISS_INDEX_H
#define FAISS_INDEX_H

#include <faiss/MetricType.h>
#include <cstdio>
#include <sstream>
#include <string>
#include <typeinfo>

#define FAISS_VERSION_MAJOR 1
#define FAISS_VERSION_MINOR 11
#define FAISS_VERSION_PATCH 0

#ifndef FAISS_STRINGIFY
#define FAISS_STRINGIFY(ARG) #ARG
#endif
#ifndef FAISS_TOSTRING
#define FAISS_TOSTRING(ARG) FAISS_STRINGIFY(ARG)
#endif
#define VERSION_STRING                                          \
    FAISS_TOSTRING(FAISS_VERSION_MAJOR)                         \
    "." FAISS_TOSTRING(FAISS_VERSION_MINOR) "." FAISS_TOSTRING( \
            FAISS_VERSION_PATCH)


namespace faiss {

struct IDSelector;
struct RangeSearchResult;
struct DistanceComputer;

struct SearchParameters {
    IDSelector* sel = nullptr;
    virtual ~SearchParameters() {}
};

struct Index {
    using component_t = float;
    using distance_t = float;

    int d;
    idx_t ntotal;
    bool verbose;

    bool is_trained;

    MetricType metric_type;
    float metric_arg;

    explicit Index(idx_t d = 0, MetricType metric = METRIC_L2)
            : d(d),
              ntotal(0),
              verbose(false),
              is_trained(true),
              metric_type(metric),
              metric_arg(0) {}

    virtual ~Index();

    virtual void train(idx_t n, const float* x);

    virtual void add(idx_t n, const float* x) = 0;

    virtual void add_with_ids(idx_t n, const float* x, const idx_t* xids);

    virtual void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const = 0;

    virtual void range_search(
            idx_t n,
            const float* x,
            float radius,
            RangeSearchResult* result,
            const SearchParameters* params = nullptr) const;

    virtual void assign(idx_t n, const float* x, idx_t* labels, idx_t k = 1)
            const;

    virtual void reset() = 0;

    virtual size_t remove_ids(const IDSelector& sel);

    virtual void reconstruct(idx_t key, float* recons) const;

    virtual void reconstruct_batch(idx_t n, const idx_t* keys, float* recons)
            const;

    virtual void reconstruct_n(idx_t i0, idx_t ni, float* recons) const;

    virtual void search_and_reconstruct(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            float* recons,
            const SearchParameters* params = nullptr) const;

    virtual void compute_residual(const float* x, float* residual, idx_t key)
            const;

    virtual void compute_residual_n(
            idx_t n,
            const float* xs,
            float* residuals,
            const idx_t* keys) const;

    virtual DistanceComputer* get_distance_computer() const;


    virtual size_t sa_code_size() const;

    virtual void sa_encode(idx_t n, const float* x, uint8_t* bytes) const;

    virtual void sa_decode(idx_t n, const uint8_t* bytes, float* x) const;

    virtual void merge_from(Index& otherIndex, idx_t add_id = 0);

    virtual void check_compatible_for_merge(const Index& otherIndex) const;

    virtual void add_sa_codes(idx_t n, const uint8_t* codes, const idx_t* xids);
};

}

#endif
