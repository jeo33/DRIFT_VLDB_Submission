/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/IndexScalarQuantizer.h>
#include <faiss/gpu/GpuIndexIVF.h>
#include <memory>

namespace faiss {
namespace gpu {

class IVFFlat;
class GpuIndexFlat;

struct GpuIndexIVFScalarQuantizerConfig : public GpuIndexIVFConfig {
    inline GpuIndexIVFScalarQuantizerConfig() : interleavedLayout(true) {}

    bool interleavedLayout;
};

class GpuIndexIVFScalarQuantizer : public GpuIndexIVF {
   public:
    GpuIndexIVFScalarQuantizer(
            GpuResourcesProvider* provider,
            const faiss::IndexIVFScalarQuantizer* index,
            GpuIndexIVFScalarQuantizerConfig config =
                    GpuIndexIVFScalarQuantizerConfig());

    GpuIndexIVFScalarQuantizer(
            GpuResourcesProvider* provider,
            int dims,
            idx_t nlist,
            faiss::ScalarQuantizer::QuantizerType qtype,
            faiss::MetricType metric = MetricType::METRIC_L2,
            bool encodeResidual = true,
            GpuIndexIVFScalarQuantizerConfig config =
                    GpuIndexIVFScalarQuantizerConfig());

    GpuIndexIVFScalarQuantizer(
            GpuResourcesProvider* provider,
            Index* coarseQuantizer,
            int dims,
            idx_t nlist,
            faiss::ScalarQuantizer::QuantizerType qtype,
            faiss::MetricType metric = MetricType::METRIC_L2,
            bool encodeResidual = true,
            GpuIndexIVFScalarQuantizerConfig config =
                    GpuIndexIVFScalarQuantizerConfig());

    ~GpuIndexIVFScalarQuantizer() override;

    void reserveMemory(size_t numVecs);

    void copyFrom(const faiss::IndexIVFScalarQuantizer* index);

    void copyTo(faiss::IndexIVFScalarQuantizer* index) const;

    size_t reclaimMemory();

    void reset() override;

    void updateQuantizer() override;

    void train(idx_t n, const float* x) override;

   protected:
    void verifySQSettings_() const;

    void trainResiduals_(idx_t n, const float* x);

   public:
    faiss::ScalarQuantizer sq;

    bool by_residual;

   protected:
    const GpuIndexIVFScalarQuantizerConfig ivfSQConfig_;

    size_t reserveMemoryVecs_;

    std::shared_ptr<IVFFlat> index_;
};

}
}
