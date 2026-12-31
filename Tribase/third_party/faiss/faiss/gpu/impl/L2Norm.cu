/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/gpu/utils/StaticUtils.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/gpu/impl/L2Norm.cuh>
#include <faiss/gpu/utils/ConversionOperators.cuh>
#include <faiss/gpu/utils/DeviceDefs.cuh>
#include <faiss/gpu/utils/Float16.cuh>
#include <faiss/gpu/utils/MathOperators.cuh>
#include <faiss/gpu/utils/PtxUtils.cuh>
#include <faiss/gpu/utils/Reductions.cuh>

#include <algorithm>

namespace faiss {
namespace gpu {

template <
        typename T,
        typename TVec,
        int RowTileSize,
        bool NormLoop,
        bool NormSquared>
__global__ void l2NormRowMajor(
        Tensor<TVec, 2, true> input,
        Tensor<float, 1, true> output) {
    extern __shared__ char smemByte[];
    float* smem = (float*)smemByte;

    int numWarps = utils::divUp(blockDim.x, kWarpSize);
    int laneId = getLaneId();
    int warpId = threadIdx.x / kWarpSize;

    bool lastRowTile = (blockIdx.x == (gridDim.x - 1));
    idx_t rowStart = idx_t(blockIdx.x) * RowTileSize;
    float rowNorm[RowTileSize];

    if (lastRowTile) {
        for (idx_t row = 0; row < input.getSize(0) - rowStart; ++row) {
            if (NormLoop) {
                rowNorm[0] = 0;

                for (idx_t col = threadIdx.x; col < input.getSize(1);
                     col += blockDim.x) {
                    TVec val = input[rowStart + row][col];
                    val = Math<TVec>::mul(val, val);
                    rowNorm[0] = rowNorm[0] + Math<TVec>::reduceAdd(val);
                }
            } else {
                TVec val = input[rowStart + row][threadIdx.x];
                val = Math<TVec>::mul(val, val);
                rowNorm[0] = Math<TVec>::reduceAdd(val);
            }

            rowNorm[0] = warpReduceAllSum(rowNorm[0]);
            if (laneId == 0) {
                smem[row * numWarps + warpId] = rowNorm[0];
            }
        }
    } else {

        if (NormLoop) {
            TVec tmp[RowTileSize];

#pragma unroll
            for (int row = 0; row < RowTileSize; ++row) {
                rowNorm[row] = 0;
            }

            for (idx_t col = threadIdx.x; col < input.getSize(1);
                 col += blockDim.x) {
#pragma unroll
                for (int row = 0; row < RowTileSize; ++row) {
                    tmp[row] = input[rowStart + row][col];
                }

#pragma unroll
                for (int row = 0; row < RowTileSize; ++row) {
                    tmp[row] = Math<TVec>::mul(tmp[row], tmp[row]);
                }

#pragma unroll
                for (int row = 0; row < RowTileSize; ++row) {
                    rowNorm[row] =
                            rowNorm[row] + Math<TVec>::reduceAdd(tmp[row]);
                }
            }
        } else {
            TVec tmp[RowTileSize];

#pragma unroll
            for (int row = 0; row < RowTileSize; ++row) {
                tmp[row] = input[rowStart + row][threadIdx.x];
            }

#pragma unroll
            for (int row = 0; row < RowTileSize; ++row) {
                tmp[row] = Math<TVec>::mul(tmp[row], tmp[row]);
            }

#pragma unroll
            for (int row = 0; row < RowTileSize; ++row) {
                rowNorm[row] = Math<TVec>::reduceAdd(tmp[row]);
            }
        }

#pragma unroll
        for (int row = 0; row < RowTileSize; ++row) {
            rowNorm[row] = warpReduceAllSum(rowNorm[row]);
        }

        if (laneId == 0) {
#pragma unroll
            for (int row = 0; row < RowTileSize; ++row) {
                smem[row * numWarps + warpId] = rowNorm[row];
            }
        }
    }

    __syncthreads();

    if (warpId == 0) {
#pragma unroll
        for (int row = 0; row < RowTileSize; ++row) {
            rowNorm[row] =
                    laneId < numWarps ? smem[row * numWarps + laneId] : 0;
        }

#pragma unroll
        for (int row = 0; row < RowTileSize; ++row) {
            rowNorm[row] = warpReduceAllSum(rowNorm[row]);
        }

        if (laneId == 0) {
#pragma unroll
            for (int row = 0; row < RowTileSize; ++row) {
                int outCol = rowStart + row;

                if (lastRowTile) {
                    if (outCol < output.getSize(0)) {
                        output[outCol] = NormSquared
                                ? ConvertTo<float>::to(rowNorm[row])
                                : sqrtf(ConvertTo<float>::to(rowNorm[row]));
                    }
                } else {
                    output[outCol] = NormSquared
                            ? ConvertTo<float>::to(rowNorm[row])
                            : sqrtf(ConvertTo<float>::to(rowNorm[row]));
                }
            }
        }
    }
}

template <typename T, bool NormSquared>
__global__ void l2NormColMajor(
        Tensor<T, 2, true> input,
        Tensor<float, 1, true> output) {
    for (idx_t batch = idx_t(blockIdx.x) * blockDim.x + threadIdx.x;
         batch < input.getSize(1);
         batch += gridDim.x * blockDim.x) {
        float sum = 0;

        for (idx_t dim = 0; dim < input.getSize(0); ++dim) {
            float v = ConvertTo<float>::to(input[dim][batch]);
            sum += v * v;
        }

        if (!NormSquared) {
            sum = sqrtf(sum);
        }

        output[batch] = ConvertTo<float>::to(sum);
    }
}

template <typename T, typename TVec>
void runL2Norm(
        Tensor<T, 2, true>& input,
        bool inputRowMajor,
        Tensor<float, 1, true>& output,
        bool normSquared,
        cudaStream_t stream) {
    idx_t maxThreads = (idx_t)getMaxThreadsCurrentDevice();
    constexpr int rowTileSize = 8;

#define RUN_L2_ROW_MAJOR(TYPE_T, TYPE_TVEC, INPUT)                           \
    do {                                                                     \
        if (normLoop) {                                                      \
            if (normSquared) {                                               \
                l2NormRowMajor<TYPE_T, TYPE_TVEC, rowTileSize, true, true>   \
                        <<<grid, block, smem, stream>>>(INPUT, output);      \
            } else {                                                         \
                l2NormRowMajor<TYPE_T, TYPE_TVEC, rowTileSize, true, false>  \
                        <<<grid, block, smem, stream>>>(INPUT, output);      \
            }                                                                \
        } else {                                                             \
            if (normSquared) {                                               \
                l2NormRowMajor<TYPE_T, TYPE_TVEC, rowTileSize, false, true>  \
                        <<<grid, block, smem, stream>>>(INPUT, output);      \
            } else {                                                         \
                l2NormRowMajor<TYPE_T, TYPE_TVEC, rowTileSize, false, false> \
                        <<<grid, block, smem, stream>>>(INPUT, output);      \
            }                                                                \
        }                                                                    \
    } while (0)

    if (inputRowMajor) {

        if (input.template canCastResize<TVec>()) {
            auto inputV = input.template castResize<TVec>();

            auto dim = inputV.getSize(1);
            bool normLoop = dim > maxThreads;
            auto numThreads = std::min(dim, maxThreads);

            auto grid = dim3(utils::divUp(inputV.getSize(0), rowTileSize));
            auto block = dim3(numThreads);

            auto smem = sizeof(float) * rowTileSize *
                    utils::divUp(numThreads, kWarpSize);

            RUN_L2_ROW_MAJOR(T, TVec, inputV);
        } else {

            auto dim = input.getSize(1);
            bool normLoop = dim > maxThreads;
            auto numThreads = std::min(dim, maxThreads);

            auto grid = dim3(utils::divUp(input.getSize(0), rowTileSize));
            auto block = dim3(numThreads);

            auto smem = sizeof(float) * rowTileSize *
                    utils::divUp(numThreads, kWarpSize);

            RUN_L2_ROW_MAJOR(T, T, input);
        }
    } else {

        auto block = 128;

        auto grid = (int)std::min(
                utils::divUp(input.getSize(1), (idx_t)block), (idx_t)65536);

        if (normSquared) {
            l2NormColMajor<T, true><<<grid, block, 0, stream>>>(input, output);
        } else {
            l2NormColMajor<T, false><<<grid, block, 0, stream>>>(input, output);
        }
    }

#undef RUN_L2

    CUDA_TEST_ERROR();
}

void runL2Norm(
        Tensor<float, 2, true>& input,
        bool inputRowMajor,
        Tensor<float, 1, true>& output,
        bool normSquared,
        cudaStream_t stream) {
    runL2Norm<float, float4>(input, inputRowMajor, output, normSquared, stream);
}

void runL2Norm(
        Tensor<half, 2, true>& input,
        bool inputRowMajor,
        Tensor<float, 1, true>& output,
        bool normSquared,
        cudaStream_t stream) {
    runL2Norm<half, half2>(input, inputRowMajor, output, normSquared, stream);
}

}
}
