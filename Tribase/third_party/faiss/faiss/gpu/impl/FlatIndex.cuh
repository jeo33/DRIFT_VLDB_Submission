/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/MetricType.h>
#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/utils/DeviceTensor.cuh>
#include <faiss/gpu/utils/DeviceVector.cuh>

namespace faiss {
namespace gpu {

class GpuResources;

class FlatIndex {
   public:
    FlatIndex(GpuResources* res, int dim, bool useFloat16, MemorySpace space);

    bool getUseFloat16() const;

    idx_t getSize() const;

    int getDim() const;

    void reserve(size_t numVecs, cudaStream_t stream);

    Tensor<float, 2, true>& getVectorsFloat32Ref();

    Tensor<half, 2, true>& getVectorsFloat16Ref();

    void query(
            Tensor<float, 2, true>& vecs,
            int k,
            faiss::MetricType metric,
            float metricArg,
            Tensor<float, 2, true>& outDistances,
            Tensor<idx_t, 2, true>& outIndices,
            bool exactDistance);

    void query(
            Tensor<half, 2, true>& vecs,
            int k,
            faiss::MetricType metric,
            float metricArg,
            Tensor<float, 2, true>& outDistances,
            Tensor<idx_t, 2, true>& outIndices,
            bool exactDistance);

    void computeResidual(
            Tensor<float, 2, true>& vecs,
            Tensor<idx_t, 1, true>& ids,
            Tensor<float, 2, true>& residuals);

    void reconstruct(Tensor<idx_t, 1, true>& ids, Tensor<float, 2, true>& vecs);

    void reconstruct(idx_t start, idx_t num, Tensor<float, 2, true>& vecs);

    void add(const float* data, idx_t numVecs, cudaStream_t stream);

    void reset();

   private:
    GpuResources* resources_;

    const int dim_;

    const bool useFloat16_;

    MemorySpace space_;

    idx_t num_;

    DeviceVector<char> rawData32_;

    DeviceVector<char> rawData16_;

    DeviceTensor<float, 2, true> vectors_;

    DeviceTensor<half, 2, true> vectorsHalf_;

    DeviceTensor<float, 1, true> norms_;
};

}
}
