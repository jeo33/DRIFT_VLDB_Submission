/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Clustering.h>
#include <faiss/IndexIVF.h>
#include <faiss/gpu/GpuIndex.h>
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/GpuIndicesOptions.h>
#include <memory>

namespace faiss {
namespace gpu {

class GpuIndexFlat;
class IVFBase;

struct GpuIndexIVFConfig : public GpuIndexConfig {
    IndicesOptions indicesOptions = INDICES_64_BIT;

    GpuIndexFlatConfig flatConfig;

    bool allowCpuCoarseQuantizer = false;
};

class GpuIndexIVF : public GpuIndex, public IndexIVFInterface {
   public:
    GpuIndexIVF(
            GpuResourcesProvider* provider,
            int dims,
            faiss::MetricType metric,
            float metricArg,
            idx_t nlist,
            GpuIndexIVFConfig config = GpuIndexIVFConfig());

    GpuIndexIVF(
            GpuResourcesProvider* provider,
            Index* coarseQuantizer,
            int dims,
            faiss::MetricType metric,
            float metricArg,
            idx_t nlist,
            GpuIndexIVFConfig config = GpuIndexIVFConfig());

    ~GpuIndexIVF() override;

   private:
    void init_();

   public:
    void copyFrom(const faiss::IndexIVF* index);

    void copyTo(faiss::IndexIVF* index) const;

    virtual void updateQuantizer() = 0;

    virtual idx_t getNumLists() const;

    virtual idx_t getListLength(idx_t listId) const;

    virtual std::vector<uint8_t> getListVectorData(
            idx_t listId,
            bool gpuFormat = false) const;

    virtual std::vector<idx_t> getListIndices(idx_t listId) const;

    void search_preassigned(
            idx_t n,
            const float* x,
            idx_t k,
            const idx_t* assign,
            const float* centroid_dis,
            float* distances,
            idx_t* labels,
            bool store_pairs,
            const SearchParametersIVF* params = nullptr,
            IndexIVFStats* stats = nullptr) const override;

    void range_search_preassigned(
            idx_t nx,
            const float* x,
            float radius,
            const idx_t* keys,
            const float* coarse_dis,
            RangeSearchResult* result,
            bool store_pairs = false,
            const IVFSearchParameters* params = nullptr,
            IndexIVFStats* stats = nullptr) const override;

   protected:
    int getCurrentNProbe_(const SearchParameters* params) const;
    void verifyIVFSettings_() const;
    bool addImplRequiresIDs_() const override;
    virtual void trainQuantizer_(idx_t n, const float* x);

    void addImpl_(idx_t n, const float* x, const idx_t* ids) override;

    void searchImpl_(
            idx_t n,
            const float* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params) const override;

   protected:
    const GpuIndexIVFConfig ivfConfig_;

    std::shared_ptr<IVFBase> baseIndex_;
};

}
}
