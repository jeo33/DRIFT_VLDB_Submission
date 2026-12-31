/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda_runtime.h>
#include <faiss/gpu/GpuResources.h>
#include <list>
#include <memory>
#include <tuple>
#include <unordered_map>

namespace faiss {
namespace gpu {

class StackDeviceMemory {
   public:
    StackDeviceMemory(GpuResources* res, int device, size_t allocPerDevice);

    StackDeviceMemory(int device, void* p, size_t size, bool isOwner);

    ~StackDeviceMemory();

    int getDevice() const;

    void* allocMemory(cudaStream_t stream, size_t size);
    void deallocMemory(int device, cudaStream_t, size_t size, void* p);

    size_t getSizeAvailable() const;
    std::string toString() const;

   protected:
    struct Range {
        inline Range(char* s, char* e, cudaStream_t str)
                : start_(s), end_(e), stream_(str) {}

        char* start_;
        char* end_;
        cudaStream_t stream_;
    };

    struct Stack {
        Stack(GpuResources* res, int device, size_t size);

        ~Stack();

        size_t getSizeAvailable() const;

        char* getAlloc(size_t size, cudaStream_t stream);

        void returnAlloc(char* p, size_t size, cudaStream_t stream);

        std::string toString() const;

        GpuResources* res_;

        int device_;

        char* alloc_;

        size_t allocSize_;

        char* start_;
        char* end_;

        char* head_;

        std::list<Range> lastUsers_;

        size_t highWaterMemoryUsed_;
    };

    int device_;

    Stack stack_;
};

}
}
