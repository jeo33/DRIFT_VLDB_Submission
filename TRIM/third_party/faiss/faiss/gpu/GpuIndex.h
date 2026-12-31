// @lint-ignore-every LICENSELINT
/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */
/*
 * Copyright (c) 2023-2024, NVIDIA CORPORATION.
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

#include <faiss/Index.h>
#include <faiss/gpu/GpuResources.h>

namespace faiss {
namespace gpu {

struct GpuIndexConfig {
    int device = 0;

    MemorySpace memorySpace = MemorySpace::Device;

#if defined USE_NVIDIA_CUVS
    bool use_cuvs = true;
#else
    bool use_cuvs = false;
#endif
};

bool should_use_cuvs(GpuIndexConfig config_);

class GpuIndex : public faiss::Index {
   public:
    GpuIndex(
            std::shared_ptr<GpuResources> resources,
            int dims,
            faiss::MetricType metric,
            float metricArg,
            GpuIndexConfig config);

    int getDevice() const;

    std::shared_ptr<GpuResources> getResources();

    void setMinPagingSize(size_t size);

    size_t getMinPagingSize() const;

    void add(idx_t, const float* x) override;

    void add_with_ids(idx_t n, const float* x, const idx_t* ids) override;

    void assign(idx_t n, const float* x, idx_t* labels, idx_t k = 1)
            const override;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void search_and_reconstruct(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            float* recons,
            const SearchParameters* params = nullptr) const override;

    void compute_residual(const float* x, float* residual, idx_t key)
            const override;

    void compute_residual_n(
            idx_t n,
            const float* xs,
            float* residuals,
            const idx_t* keys) const override;

   protected:
    void copyFrom(const faiss::Index* index);

    void copyTo(faiss::Index* index) const;

    virtual bool addImplRequiresIDs_() const = 0;

    virtual void addImpl_(idx_t n, const float* x, const idx_t* ids) = 0;

    virtual void searchImpl_(
            idx_t n,
            const float* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params) const = 0;

   private:
    void addPaged_(idx_t n, const float* x, const idx_t* ids);

    void addPage_(idx_t n, const float* x, const idx_t* ids);

    void searchNonPaged_(
            idx_t n,
            const float* x,
            int k,
            float* outDistancesData,
            idx_t* outIndicesData,
            const SearchParameters* params) const;

    void searchFromCpuPaged_(
            idx_t n,
            const float* x,
            int k,
            float* outDistancesData,
            idx_t* outIndicesData,
            const SearchParameters* params) const;

   protected:
    std::shared_ptr<GpuResources> resources_;

    const GpuIndexConfig config_;

    size_t minPagedSize_;
};

GpuIndex* tryCastGpuIndex(faiss::Index* index);

bool isGpuIndex(faiss::Index* index);

bool isGpuIndexImplemented(faiss::Index* index);

}
}
