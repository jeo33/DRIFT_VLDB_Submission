/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda.h>

namespace faiss {
namespace gpu {

#ifdef USE_AMD_ROCM

#if __AMDGCN_WAVEFRONT_SIZE == 32u
constexpr int kWarpSize = 32;
#else
constexpr int kWarpSize = 64;
#endif

__forceinline__ __device__ void warpFence() {
    __threadfence_block();
}

#define GPU_MAX_SELECTION_K 2048

#else

#if CUDA_VERSION < 8000
#error "CUDA >= 8.0 is required"
#endif

constexpr int kWarpSize = 32;

__forceinline__ __device__ void warpFence() {
#if CUDA_VERSION >= 9000
    __syncwarp();
#else
#endif
}

#if CUDA_VERSION > 9000
#define GPU_MAX_SELECTION_K 2048
#else
#define GPU_MAX_SELECTION_K 1024
#endif

#endif

}
}
