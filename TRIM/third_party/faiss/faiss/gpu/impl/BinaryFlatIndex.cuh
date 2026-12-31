/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/gpu/utils/DeviceTensor.cuh>
#include <faiss/gpu/utils/DeviceVector.cuh>

namespace faiss {
namespace gpu {

class GpuResources;

class BinaryFlatIndex {
   public:
    BinaryFlatIndex(GpuResources* res, int dim, MemorySpace space);

    idx_t getSize() const;

    idx_t getDim() const;

    void reserve(size_t numVecs, cudaStream_t stream);

    Tensor<unsigned char, 2, true>& getVectorsRef();

    void query(
            Tensor<unsigned char, 2, true>& vecs,
            int k,
            Tensor<int, 2, true>& outDistances,
            Tensor<idx_t, 2, true>& outIndices);

    void add(const unsigned char* data, idx_t numVecs, cudaStream_t stream);

    void reset();

   private:
    GpuResources* resources_;

    const int dim_;

    idx_t num_;

    DeviceVector<char> rawData_;

    DeviceTensor<unsigned char, 2, true> vectors_;
};

}
}
