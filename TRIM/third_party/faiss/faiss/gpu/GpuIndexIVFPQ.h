/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/gpu/GpuIndexIVF.h>
#include <faiss/impl/ProductQuantizer.h>
#include <memory>
#include <vector>

namespace faiss {
struct IndexIVFPQ;
}

namespace faiss {
namespace gpu {

class GpuIndexFlat;
class IVFPQ;

struct GpuIndexIVFPQConfig : public GpuIndexIVFConfig {
    bool useFloat16LookupTables = false;

    bool usePrecomputedTables = false;

    bool interleavedLayout = false;

    bool useMMCodeDistance = false;
};

class GpuIndexIVFPQ : public GpuIndexIVF {
   public:
    GpuIndexIVFPQ(
            GpuResourcesProvider* provider,
            const faiss::IndexIVFPQ* index,
            GpuIndexIVFPQConfig config = GpuIndexIVFPQConfig());

    GpuIndexIVFPQ(
            GpuResourcesProvider* provider,
            int dims,
            idx_t nlist,
            idx_t subQuantizers,
            idx_t bitsPerCode,
            faiss::MetricType metric = faiss::METRIC_L2,
            GpuIndexIVFPQConfig config = GpuIndexIVFPQConfig());

    GpuIndexIVFPQ(
            GpuResourcesProvider* provider,
            Index* coarseQuantizer,
            int dims,
            idx_t nlist,
            idx_t subQuantizers,
            idx_t bitsPerCode,
            faiss::MetricType metric = faiss::METRIC_L2,
            GpuIndexIVFPQConfig config = GpuIndexIVFPQConfig());

    ~GpuIndexIVFPQ() override;


    void copyFrom(const faiss::IndexIVFPQ* index);

    void copyTo(faiss::IndexIVFPQ* index) const;

    void reserveMemory(size_t numVecs);

    void setPrecomputedCodes(bool enable);

    bool getPrecomputedCodes() const;

    int getNumSubQuantizers() const;

    int getBitsPerCode() const;

    int getCentroidsPerSubQuantizer() const;

    size_t reclaimMemory();

    void reset() override;

    void updateQuantizer() override;

    void train(idx_t n, const float* x) override;

   public:
    ProductQuantizer pq;

   protected:
    void setIndex_(
            GpuResources* resources,
            int dim,
            idx_t nlist,
            faiss::MetricType metric,
            float metricArg,
            int numSubQuantizers,
            int bitsPerSubQuantizer,
            bool useFloat16LookupTables,
            bool useMMCodeDistance,
            bool interleavedLayout,
            float* pqCentroidData,
            IndicesOptions indicesOptions,
            MemorySpace space);

    void verifyPQSettings_() const;

    void trainResidualQuantizer_(idx_t n, const float* x);

   protected:
    const GpuIndexIVFPQConfig ivfpqConfig_;

    bool usePrecomputedTables_;

    int subQuantizers_;

    int bitsPerCode_;

    size_t reserveMemoryVecs_;

    std::shared_ptr<IVFPQ> index_;
};

}
}
