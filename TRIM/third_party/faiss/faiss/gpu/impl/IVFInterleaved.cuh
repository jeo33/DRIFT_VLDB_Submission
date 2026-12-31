/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/MetricType.h>
#include <faiss/gpu/GpuIndicesOptions.h>
#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/gpu/utils/StaticUtils.h>
#include <faiss/gpu/impl/DistanceUtils.cuh>
#include <faiss/gpu/impl/GpuScalarQuantizer.cuh>
#include <faiss/gpu/utils/Comparators.cuh>
#include <faiss/gpu/utils/ConversionOperators.cuh>
#include <faiss/gpu/utils/DeviceDefs.cuh>
#include <faiss/gpu/utils/DeviceTensor.cuh>
#include <faiss/gpu/utils/DeviceVector.cuh>
#include <faiss/gpu/utils/Float16.cuh>
#include <faiss/gpu/utils/MathOperators.cuh>
#include <faiss/gpu/utils/PtxUtils.cuh>
#include <faiss/gpu/utils/Select.cuh>
#include <faiss/gpu/utils/WarpPackedBits.cuh>

namespace faiss {
namespace gpu {

template <
        typename Codec,
        typename Metric,
        int ThreadsPerBlock,
        int NumWarpQ,
        int NumThreadQ>
__global__ void ivfInterleavedScan(
        Tensor<float, 2, true> queries,
        Tensor<float, 3, true> residualBase,
        Tensor<idx_t, 2, true> listIds,
        void** allListData,
        idx_t* listLengths,
        Codec codec,
        Metric metric,
        int k,
        Tensor<float, 3, true> distanceOut,
        Tensor<idx_t, 3, true> indicesOut,
        const bool Residual) {
    if constexpr ((NumWarpQ == 1 && NumThreadQ == 1) || NumWarpQ >= kWarpSize) {
        extern __shared__ float smem[];

        constexpr int kNumWarps = ThreadsPerBlock / kWarpSize;

        for (idx_t queryId = blockIdx.y; queryId < queries.getSize(0);
             queryId += gridDim.y) {
            auto probeId = blockIdx.x;
            idx_t listId = listIds[queryId][probeId];

            if (listId == -1) {
                return;
            }

            int dim = queries.getSize(1);

            auto laneId = threadIdx.x % kWarpSize;
            auto warpId = threadIdx.x / kWarpSize;

            using EncodeT = typename Codec::EncodeT;

            auto query = queries[queryId].data();
            auto vecsBase = (EncodeT*)allListData[listId];
            int numVecs = listLengths[listId];
            auto residualBaseSlice = residualBase[queryId][probeId].data();

            constexpr auto kInit = Metric::kDirection ? kFloatMin : kFloatMax;

            __shared__ float smemK[kNumWarps * NumWarpQ];
            __shared__ idx_t smemV[kNumWarps * NumWarpQ];

            BlockSelect<
                    float,
                    idx_t,
                    Metric::kDirection,
                    Comparator<float>,
                    NumWarpQ,
                    NumThreadQ,
                    ThreadsPerBlock>
                    heap(kInit, -1, smemK, smemV, k);

            codec.initKernel(smem, dim);
            __syncthreads();

            idx_t numBlocks = utils::divUp(numVecs, (idx_t)kWarpSize);

            constexpr int bytesPerVectorBlockDim =
                    Codec::kEncodeBits * kWarpSize / 8;
            constexpr int wordsPerVectorBlockDim =
                    bytesPerVectorBlockDim / sizeof(EncodeT);
            int wordsPerVectorBlock = wordsPerVectorBlockDim * dim;

            int dimBlocks = utils::roundDown(dim, kWarpSize);

            for (idx_t block = warpId; block < numBlocks; block += kNumWarps) {
                Metric dist = metric.zero();

                idx_t vec = block * kWarpSize + laneId;
                bool valid = vec < numVecs;

                EncodeT* data = vecsBase + block * wordsPerVectorBlock;

                for (int dBase = 0; dBase < dimBlocks; dBase += kWarpSize) {
                    const int loadDim = dBase + laneId;
                    const float queryReg = query[loadDim];
                    const float residualReg =
                            Residual ? residualBaseSlice[loadDim] : 0;

                    constexpr int kUnroll = 4;

#pragma unroll
                    for (int i = 0; i < kWarpSize / kUnroll;
                         ++i, data += kUnroll * wordsPerVectorBlockDim) {
                        EncodeT encV[kUnroll];
#pragma unroll
                        for (int j = 0; j < kUnroll; ++j) {
                            encV[j] = WarpPackedBits<
                                    EncodeT,
                                    Codec::kEncodeBits>::
                                    read(laneId,
                                         data + j * wordsPerVectorBlockDim);
                        }

#pragma unroll
                        for (int j = 0; j < kUnroll; ++j) {
                            encV[j] = WarpPackedBits<
                                    EncodeT,
                                    Codec::kEncodeBits>::
                                    postRead(laneId, encV[j]);
                        }

                        float decV[kUnroll];
#pragma unroll
                        for (int j = 0; j < kUnroll; ++j) {
                            int d = i * kUnroll + j;
                            decV[j] = codec.decodeNew(dBase + d, encV[j]);
                        }

                        if (Residual) {
#pragma unroll
                            for (int j = 0; j < kUnroll; ++j) {
                                int d = i * kUnroll + j;
                                decV[j] += SHFL_SYNC(residualReg, d, kWarpSize);
                            }
                        }

#pragma unroll
                        for (int j = 0; j < kUnroll; ++j) {
                            int d = i * kUnroll + j;
                            float q = SHFL_SYNC(queryReg, d, kWarpSize);
                            dist.handle(q, decV[j]);
                        }
                    }
                }

                const int loadDim = dimBlocks + laneId;
                const bool loadDimInBounds = loadDim < dim;

                const float queryReg = loadDimInBounds ? query[loadDim] : 0;
                const float residualReg = Residual && loadDimInBounds
                        ? residualBaseSlice[loadDim]
                        : 0;

                for (int d = 0; d < dim - dimBlocks;
                     ++d, data += wordsPerVectorBlockDim) {
                    float q = SHFL_SYNC(queryReg, d, kWarpSize);

                    EncodeT enc =
                            WarpPackedBits<EncodeT, Codec::kEncodeBits>::read(
                                    laneId, data);
                    enc = WarpPackedBits<EncodeT, Codec::kEncodeBits>::postRead(
                            laneId, enc);
                    float dec = codec.decodeNew(dimBlocks + d, enc);
                    if (Residual) {
                        dec += SHFL_SYNC(residualReg, d, kWarpSize);
                    }

                    dist.handle(q, dec);
                }

                if (valid) {
                    heap.addThreadQ(dist.reduce(), vec);
                }

                heap.checkThreadQ();
            }

            heap.reduce();

            auto distanceOutBase = distanceOut[queryId][probeId].data();
            auto indicesOutBase = indicesOut[queryId][probeId].data();

            for (auto i = threadIdx.x; i < k; i += blockDim.x) {
                distanceOutBase[i] = smemK[i];
                indicesOutBase[i] = smemV[i];
            }
        }
    }
}


void runIVFInterleavedScan(
        Tensor<float, 2, true>& queries,
        Tensor<idx_t, 2, true>& listIds,
        DeviceVector<void*>& listData,
        DeviceVector<void*>& listIndices,
        IndicesOptions indicesOptions,
        DeviceVector<idx_t>& listLengths,
        int k,
        faiss::MetricType metric,
        bool useResidual,
        Tensor<float, 3, true>& residualBase,
        GpuScalarQuantizer* scalarQ,
        Tensor<float, 2, true>& outDistances,
        Tensor<idx_t, 2, true>& outIndices,
        GpuResources* res);

void runIVFInterleavedScan2(
        Tensor<float, 3, true>& distanceIn,
        Tensor<idx_t, 3, true>& indicesIn,
        Tensor<idx_t, 2, true>& listIds,
        int k,
        DeviceVector<void*>& listIndices,
        IndicesOptions indicesOptions,
        bool dir,
        Tensor<float, 2, true>& distanceOut,
        Tensor<idx_t, 2, true>& indicesOut,
        cudaStream_t stream);

}
}
