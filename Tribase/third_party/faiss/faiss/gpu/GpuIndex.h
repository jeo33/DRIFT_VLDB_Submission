/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/gpu/GpuResources.h>

namespace faiss {
namespace gpu {

struct GpuIndexConfig {
    inline GpuIndexConfig() : device(0), memorySpace(MemorySpace::Device) {}

    int device;

    MemorySpace memorySpace;
};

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

    void assign(
            idx_t n,
            const float* x,
            idx_t* labels,
            idx_t k = 1) const override;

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
