/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/gpu/utils/StaticUtils.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <faiss/gpu/impl/IVFUtils.cuh>
#include <faiss/gpu/utils/Tensor.cuh>
#include <faiss/gpu/utils/ThrustUtils.cuh>

#include <algorithm>

namespace faiss {
namespace gpu {

size_t getIVFKSelectionPass2Chunks(size_t nprobe) {
    constexpr size_t kNProbeSplit = 8;
    return std::min(nprobe, kNProbeSplit);
}

size_t getIVFPerQueryTempMemory(size_t k, size_t nprobe, size_t maxListLength) {
    size_t pass2Chunks = getIVFKSelectionPass2Chunks(nprobe);

    size_t sizeForFirstSelectPass =
            pass2Chunks * k * (sizeof(float) + sizeof(idx_t));

    size_t prefixSumOffsets = nprobe * sizeof(idx_t) + sizeof(idx_t);

    size_t allDistances = nprobe * maxListLength * sizeof(float);

    return 2 * (prefixSumOffsets + allDistances + sizeForFirstSelectPass);
}

size_t getIVFPQPerQueryTempMemory(
        size_t k,
        size_t nprobe,
        size_t maxListLength,
        bool usePrecomputedCodes,
        size_t numSubQuantizers,
        size_t numSubQuantizerCodes) {
    size_t residualDistances = usePrecomputedCodes
            ? 0
            : (nprobe * numSubQuantizers * numSubQuantizerCodes *
               sizeof(float));

    return (2 * residualDistances) +
            getIVFPerQueryTempMemory(k, nprobe, maxListLength);
}

size_t getIVFQueryTileSize(
        size_t numQueries,
        size_t tempMemoryAvailable,
        size_t sizePerQuery) {
    constexpr size_t kMinQueryTileSize = 8;

    constexpr size_t kMaxQueryTileSize = 65536;

    size_t withinTempMemoryNumQueries =
            std::min(tempMemoryAvailable / sizePerQuery, numQueries);

    withinTempMemoryNumQueries =
            std::min(withinTempMemoryNumQueries, kMaxQueryTileSize);

    if (withinTempMemoryNumQueries < numQueries &&
        withinTempMemoryNumQueries < kMinQueryTileSize) {
        constexpr size_t kMinMemoryAllocation = 512 * 1024 * 1024;

        size_t withinMemoryNumQueries =
                std::min(kMinMemoryAllocation / sizePerQuery, numQueries);

        return std::max(withinMemoryNumQueries, size_t(1));
    } else {
        return withinTempMemoryNumQueries;
    }
}

__global__ void getResultLengths(
        Tensor<idx_t, 2, true> ivfListIds,
        idx_t* listLengths,
        idx_t totalSize,
        Tensor<idx_t, 2, true> length) {
    idx_t linearThreadId = idx_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linearThreadId >= totalSize) {
        return;
    }

    auto nprobe = ivfListIds.getSize(1);
    auto queryId = linearThreadId / nprobe;
    auto listId = linearThreadId % nprobe;

    idx_t centroidId = ivfListIds[queryId][listId];

    length[queryId][listId] = (centroidId != -1) ? listLengths[centroidId] : 0;
}

void runCalcListOffsets(
        GpuResources* res,
        Tensor<idx_t, 2, true>& ivfListIds,
        DeviceVector<idx_t>& listLengths,
        Tensor<idx_t, 2, true>& prefixSumOffsets,
        Tensor<char, 1, true>& thrustMem,
        cudaStream_t stream) {
    FAISS_ASSERT(ivfListIds.getSize(0) == prefixSumOffsets.getSize(0));
    FAISS_ASSERT(ivfListIds.getSize(1) == prefixSumOffsets.getSize(1));

    idx_t totalSize = ivfListIds.numElements();

    idx_t numThreads = std::min(totalSize, (idx_t)getMaxThreadsCurrentDevice());
    idx_t numBlocks = utils::divUp(totalSize, numThreads);

    auto grid = dim3(numBlocks);
    auto block = dim3(numThreads);

    getResultLengths<<<grid, block, 0, stream>>>(
            ivfListIds, listLengths.data(), totalSize, prefixSumOffsets);
    CUDA_TEST_ERROR();

    ThrustAllocator alloc(
            res, stream, thrustMem.data(), thrustMem.getSizeInBytes());

    thrust::inclusive_scan(
            thrust::cuda::par(alloc).on(stream),
            prefixSumOffsets.data(),
            prefixSumOffsets.data() + totalSize,
            prefixSumOffsets.data());
    CUDA_TEST_ERROR();
}

}
}
