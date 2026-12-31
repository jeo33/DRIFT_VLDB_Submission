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

#include <faiss/gpu/impl/GpuScalarQuantizer.cuh>
#include <faiss/gpu/impl/IVFPQ.cuh>

#include <cuvs/neighbors/ivf_pq.hpp>

#include <memory>
#include <optional>

#pragma GCC visibility push(default)
namespace faiss {
namespace gpu {
class CuvsIVFPQ : public IVFPQ {
   public:
    CuvsIVFPQ(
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

    ~CuvsIVFPQ() override;

    void reserveMemory(idx_t numVecs) override;

    void reset() override;

    size_t reclaimMemory() override;

    void setPrecomputedCodes(Index* coarseQuantizer, bool enable) override;

    void search(
            Index* coarseQuantizer,
            Tensor<float, 2, true>& queries,
            int nprobe,
            int k,
            Tensor<float, 2, true>& outDistances,
            Tensor<idx_t, 2, true>& outIndices) override;

    void searchPreassigned(
            Index* coarseQuantizer,
            Tensor<float, 2, true>& vecs,
            Tensor<float, 2, true>& ivfDistances,
            Tensor<idx_t, 2, true>& ivfAssignments,
            int k,
            Tensor<float, 2, true>& outDistances,
            Tensor<idx_t, 2, true>& outIndices,
            bool storePairs) override;

    std::vector<uint8_t> getListVectorData(idx_t listId, bool gpuFormat)
            const override;

    void updateQuantizer(Index* quantizer) override;

    void copyInvertedListsFrom(const InvertedLists* ivf) override;

    void setCuvsIndex(cuvs::neighbors::ivf_pq::index<idx_t>&& idx);

    idx_t addVectors(
            Index* coarseQuantizer,
            Tensor<float, 2, true>& vecs,
            Tensor<idx_t, 1, true>& indices) override;

    idx_t getListLength(idx_t listId) const override;

    std::vector<idx_t> getListIndices(idx_t listId) const override;

   private:
    void addEncodedVectorsToList_(
            idx_t listId,
            const void* codes,
            const idx_t* indices,
            idx_t numVecs) override;

    size_t getGpuListEncodingSize_(idx_t listId);

    void setPQCentroids_();

    void setBasePQCentroids_();

    std::shared_ptr<cuvs::neighbors::ivf_pq::index<idx_t>> cuvs_index{nullptr};
};

}
}
#pragma GCC visibility pop
