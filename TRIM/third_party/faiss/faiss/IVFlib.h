/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IVFLIB_H
#define FAISS_IVFLIB_H


#include <faiss/IndexBinaryIVF.h>
#include <faiss/IndexIVF.h>
#include <vector>

namespace faiss {

struct IndexIVFResidualQuantizer;
struct IndexResidualQuantizer;
struct ResidualQuantizer;

namespace ivflib {

void check_compatible_for_merge(const Index* index1, const Index* index2);

const IndexIVF* extract_index_ivf(const Index* index);
IndexIVF* extract_index_ivf(Index* index);

const IndexIVF* try_extract_index_ivf(const Index* index);
IndexIVF* try_extract_index_ivf(Index* index);

void merge_into(Index* index0, Index* index1, bool shift_ids);

void search_centroid(Index* index, const float* x, int n, idx_t* centroid_ids);

void search_and_return_centroids(
        Index* index,
        size_t n,
        const float* xin,
        long k,
        float* distances,
        idx_t* labels,
        idx_t* query_centroid_ids,
        idx_t* result_centroid_ids);

struct SlidingIndexWindow {
    Index* index;

    ArrayInvertedLists* ils;

    int n_slice;

    size_t nlist;

    std::vector<std::vector<size_t>> sizes;

    SlidingIndexWindow(Index* index);

    void step(const Index* sub_index, bool remove_oldest);
};

ArrayInvertedLists* get_invlist_range(const Index* index, long i0, long i1);

void set_invlist_range(Index* index, long i0, long i1, ArrayInvertedLists* src);

void search_with_parameters(
        const Index* index,
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const IVFSearchParameters* params,
        size_t* nb_dis = nullptr,
        double* ms_per_stage = nullptr);

void range_search_with_parameters(
        const Index* index,
        idx_t n,
        const float* x,
        float radius,
        RangeSearchResult* result,
        const IVFSearchParameters* params,
        size_t* nb_dis = nullptr,
        double* ms_per_stage = nullptr);

IndexIVFResidualQuantizer* ivf_residual_from_quantizer(
        const ResidualQuantizer&,
        int nlevel);

void ivf_residual_add_from_flat_codes(
        IndexIVFResidualQuantizer* ivfrq,
        size_t ncode,
        const uint8_t* codes,
        int64_t code_size = -1);

struct ShardingFunction {
    virtual int64_t operator()(int64_t i, int64_t shard_count) = 0;
    virtual ~ShardingFunction() = default;
    ShardingFunction() {}
    ShardingFunction(const ShardingFunction&) = default;
    ShardingFunction(ShardingFunction&&) = default;
    ShardingFunction& operator=(const ShardingFunction&) = default;
    ShardingFunction& operator=(ShardingFunction&&) = default;
};
struct DefaultShardingFunction : ShardingFunction {
    int64_t operator()(int64_t i, int64_t shard_count) override;
};

void shard_ivf_index_centroids(
        IndexIVF* index,
        int64_t shard_count = 20,
        const std::string& filename_template = "shard.%d.index",
        ShardingFunction* sharding_function = nullptr,
        bool generate_ids = false);

void shard_binary_ivf_index_centroids(
        faiss::IndexBinaryIVF* index,
        int64_t shard_count = 20,
        const std::string& filename_template = "shard.%d.index",
        ShardingFunction* sharding_function = nullptr,
        bool generate_ids = false);

}
}

#endif
