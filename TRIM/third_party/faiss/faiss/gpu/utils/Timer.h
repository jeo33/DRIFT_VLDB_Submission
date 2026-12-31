/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda_runtime.h>
#include <chrono>

namespace faiss {
namespace gpu {

class KernelTimer {
   public:
    KernelTimer(cudaStream_t stream = nullptr);

    ~KernelTimer();

    float elapsedMilliseconds();

   private:
    cudaEvent_t startEvent_;
    cudaEvent_t stopEvent_;
    cudaStream_t stream_;
    bool valid_;
};

class CpuTimer {
   public:
    CpuTimer();

    float elapsedMilliseconds();

   private:
    std::chrono::time_point<std::chrono::steady_clock> start_;
};

}
}
