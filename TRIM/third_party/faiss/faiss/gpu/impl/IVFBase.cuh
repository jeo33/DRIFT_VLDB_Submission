/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/MetricType.h>
#include <faiss/gpu/GpuIndicesOptions.h>
#include <faiss/gpu/utils/DeviceTensor.cuh>
#include <faiss/gpu/utils/DeviceVector.cuh>
#include <memory>
#include <vector>

namespace faiss {
struct InvertedLists;
}

namespace faiss {
namespace gpu {

class GpuResources;
class FlatIndex;

class IVFBase {
   public:
    IVFBase(GpuResources* resources,
            int dim,
            idx_t nlist,
            faiss::MetricType metric,
            float metricArg,
            bool interleavedLayout,
            bool useResidual,
            IndicesOptions indicesOptions,
            MemorySpace space);

    virtual ~IVFBase();

    virtual void reserveMemory(idx_t numVecs);

    virtual void reset();

    idx_t getDim() const;

    virtual size_t reclaimMemory();

    idx_t getNumLists() const;

    virtual idx_t getListLength(idx_t listId) const;

    virtual std::vector<idx_t> getListIndices(idx_t listId) const;

    virtual std::vector<uint8_t> getListVectorData(idx_t listId, bool gpuFormat)
            const;

    virtual void copyInvertedListsFrom(const InvertedLists* ivf);

    virtual void copyInvertedListsTo(InvertedLists* ivf);

    virtual void updateQuantizer(Index* quantizer);

    virtual idx_t addVectors(
            Index* coarseQuantizer,
            Tensor<float, 2, true>& vecs,
            Tensor<idx_t, 1, true>& indices);

    virtual void search(
            Index* coarseQuantizer,
            Tensor<float, 2, true>& queries,
            int nprobe,
            int k,
            Tensor<float, 2, true>& outDistances,
            Tensor<idx_t, 2, true>& outIndices) = 0;

    virtual void searchPreassigned(
            Index* coarseQuantizer,
            Tensor<float, 2, true>& vecs,
            Tensor<float, 2, true>& ivfDistances,
            Tensor<idx_t, 2, true>& ivfAssignments,
            int k,
            Tensor<float, 2, true>& outDistances,
            Tensor<idx_t, 2, true>& outIndices,
            bool storePairs) = 0;

    virtual void reconstruct_n(idx_t i0, idx_t n, float* out);

   protected:
    virtual void addEncodedVectorsToList_(
            idx_t listId,
            const void* codes,
            const idx_t* indices,
            idx_t numVecs);

    void searchCoarseQuantizer_(
            Index* coarseQuantizer,
            int nprobe,
            Tensor<float, 2, true>& vecs,
            Tensor<float, 2, true>& distances,
            Tensor<idx_t, 2, true>& indices,
            Tensor<float, 3, true>* residuals,
            Tensor<float, 3, true>* centroids);

    virtual size_t getGpuVectorsEncodingSize_(idx_t numVecs) const = 0;
    virtual size_t getCpuVectorsEncodingSize_(idx_t numVecs) const = 0;

    virtual std::vector<uint8_t> translateCodesToGpu_(
            std::vector<uint8_t> codes,
            idx_t numVecs) const = 0;

    virtual std::vector<uint8_t> translateCodesFromGpu_(
            std::vector<uint8_t> codes,
            idx_t numVecs) const = 0;

    virtual void appendVectors_(
            Tensor<float, 2, true>& vecs,
            Tensor<float, 2, true>& ivfCentroidResiduals,
            Tensor<idx_t, 1, true>& indices,
            Tensor<idx_t, 1, true>& uniqueLists,
            Tensor<idx_t, 1, true>& vectorsByUniqueList,
            Tensor<idx_t, 1, true>& uniqueListVectorStart,
            Tensor<idx_t, 1, true>& uniqueListStartOffset,
            Tensor<idx_t, 1, true>& listIds,
            Tensor<idx_t, 1, true>& listOffset,
            cudaStream_t stream) = 0;

    size_t reclaimMemory_(bool exact);

    void updateDeviceListInfo_(cudaStream_t stream);

    void updateDeviceListInfo_(
            const std::vector<idx_t>& listIds,
            cudaStream_t stream);

    void addIndicesFromCpu_(idx_t listId, const idx_t* indices, idx_t numVecs);

   protected:
    GpuResources* resources_;

    faiss::MetricType metric_;

    float metricArg_;

    const int dim_;

    const idx_t numLists_;

    bool useResidual_;

    DeviceTensor<float, 2, true> ivfCentroids_;

    bool interleavedLayout_;

    const IndicesOptions indicesOptions_;

    const MemorySpace space_;

    DeviceVector<void*> deviceListDataPointers_;

    DeviceVector<void*> deviceListIndexPointers_;

    DeviceVector<idx_t> deviceListLengths_;

    idx_t maxListLength_;

    struct DeviceIVFList {
        DeviceIVFList(GpuResources* res, const AllocInfo& info);

        DeviceVector<uint8_t> data;

        idx_t numVecs;
    };

    std::vector<std::unique_ptr<DeviceIVFList>> deviceListData_;
    std::vector<std::unique_ptr<DeviceIVFList>> deviceListIndices_;

    std::vector<std::vector<idx_t>> listOffsetToUserIndex_;
};

}
}
