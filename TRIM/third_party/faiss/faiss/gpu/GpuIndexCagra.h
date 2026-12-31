// @lint-ignore-every LICENSELINT
/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */
/*
 * Copyright (c) 2024, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <faiss/IndexIVF.h>
#include <faiss/gpu/GpuIndex.h>
#include <faiss/gpu/GpuIndexIVFPQ.h>

namespace faiss {
struct IndexHNSWCagra;
}

namespace faiss {
namespace gpu {

class CuvsCagra;

enum class graph_build_algo {
    IVF_PQ,
    NN_DESCENT
};

enum class codebook_gen {
    PER_SUBSPACE = 0,
    PER_CLUSTER = 1,
};

struct IVFPQBuildCagraConfig {

    uint32_t n_lists = 1024;
    uint32_t kmeans_n_iters = 20;
    double kmeans_trainset_fraction = 0.5;

    uint32_t pq_bits = 8;

    uint32_t pq_dim = 0;
    codebook_gen codebook_kind = codebook_gen::PER_SUBSPACE;

    bool force_random_rotation = false;

    bool conservative_memory_allocation = false;
};

struct IVFPQSearchCagraConfig {
    uint32_t n_probes = 20;

    cudaDataType_t lut_dtype = CUDA_R_32F;

    cudaDataType_t internal_distance_dtype = CUDA_R_32F;

    double preferred_shmem_carveout = 1.0;
};

struct GpuIndexCagraConfig : public GpuIndexConfig {
    size_t intermediate_graph_degree = 128;
    size_t graph_degree = 64;
    graph_build_algo build_algo = graph_build_algo::IVF_PQ;
    size_t nn_descent_niter = 20;

    std::shared_ptr<IVFPQBuildCagraConfig> ivf_pq_params{nullptr};
    std::shared_ptr<IVFPQSearchCagraConfig> ivf_pq_search_params{nullptr};
    float refine_rate = 2.0f;
    bool store_dataset = true;
};

enum class search_algo {
    SINGLE_CTA,
    MULTI_CTA,
    MULTI_KERNEL,
    AUTO
};

enum class hash_mode { HASH, SMALL, AUTO };

struct SearchParametersCagra : SearchParameters {
    size_t max_queries = 0;


    size_t itopk_size = 64;

    size_t max_iterations = 0;


    search_algo algo = search_algo::AUTO;


    size_t team_size = 0;

    size_t search_width = 1;
    size_t min_iterations = 0;

    size_t thread_block_size = 0;
    hash_mode hashmap_mode = hash_mode::AUTO;
    size_t hashmap_min_bitlen = 0;
    float hashmap_max_fill_rate = 0.5;


    uint32_t num_random_samplings = 1;
    uint64_t seed = 0x128394;
};

struct GpuIndexCagra : public GpuIndex {
   public:
    GpuIndexCagra(
            GpuResourcesProvider* provider,
            int dims,
            faiss::MetricType metric = faiss::METRIC_L2,
            GpuIndexCagraConfig config = GpuIndexCagraConfig());

    void add(idx_t n, const float* x) override;

    void train(idx_t n, const float* x) override;

    void copyFrom(const faiss::IndexHNSWCagra* index);

    void copyTo(faiss::IndexHNSWCagra* index) const;

    void reset() override;

    std::vector<idx_t> get_knngraph() const;

   protected:
    bool addImplRequiresIDs_() const override;

    void addImpl_(idx_t n, const float* x, const idx_t* ids) override;

    void searchImpl_(
            idx_t n,
            const float* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* search_params) const override;

    const GpuIndexCagraConfig cagraConfig_;

    std::shared_ptr<CuvsCagra> index_;
};

}
}
