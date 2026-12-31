// @lint-ignore-every LICENSELINT
/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */
/*
 * Copyright (c) 2023-2024, NVIDIA CORPORATION.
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

#if defined USE_NVIDIA_CUVS
#include <raft/core/device_resources.hpp>
#include <rmm/mr/host/pinned_memory_resource.hpp>
#endif

#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/gpu/utils/StackDeviceMemory.h>
#include <functional>
#include <map>
#include <unordered_map>
#include <vector>

#pragma GCC visibility push(default)
namespace faiss {
namespace gpu {

class StandardGpuResourcesImpl : public GpuResources {
   public:
    StandardGpuResourcesImpl();

    ~StandardGpuResourcesImpl() override;

    bool supportsBFloat16(int device) override;

    void noTempMemory();

    void setTempMemory(size_t size);

    void setPinnedMemory(size_t size);

    void setDefaultStream(int device, cudaStream_t stream) override;

    void revertDefaultStream(int device);

    cudaStream_t getDefaultStream(int device) override;

#if defined USE_NVIDIA_CUVS
    raft::device_resources& getRaftHandle(int device) override;
#endif

    void setDefaultNullStreamAllDevices();

    void setLogMemoryAllocations(bool enable);

   public:

    void initializeForDevice(int device) override;

    cublasHandle_t getBlasHandle(int device) override;

    std::vector<cudaStream_t> getAlternateStreams(int device) override;

    void* allocMemory(const AllocRequest& req) override;

    void deallocMemory(int device, void* in) override;

    size_t getTempMemoryAvailable(int device) const override;

    std::map<int, std::map<std::string, std::pair<int, size_t>>> getMemoryInfo()
            const;

    std::pair<void*, size_t> getPinnedMemory() override;

    cudaStream_t getAsyncCopyStream(int device) override;

   protected:
    bool isInitialized(int device) const;

    static size_t getDefaultTempMemForGPU(int device, size_t requested);

   protected:
    std::unordered_map<int, std::unordered_map<void*, AllocRequest>> allocs_;

    std::unordered_map<int, std::unique_ptr<StackDeviceMemory>> tempMemory_;

    std::unordered_map<int, cudaStream_t> defaultStreams_;

    std::unordered_map<int, cudaStream_t> userDefaultStreams_;

    std::unordered_map<int, std::vector<cudaStream_t>> alternateStreams_;

    std::unordered_map<int, cudaStream_t> asyncCopyStreams_;

    std::unordered_map<int, cublasHandle_t> blasHandles_;

#if defined USE_NVIDIA_CUVS
    std::unordered_map<int, raft::device_resources> raftHandles_;


    std::unique_ptr<rmm::mr::device_memory_resource> mmr_;

    std::unique_ptr<rmm::mr::host_memory_resource> pmr_;
#endif

    void* pinnedMemAlloc_;
    size_t pinnedMemAllocSize_;

    size_t tempMemSize_;

    size_t pinnedMemSize_;

    bool allocLogging_;
};

class StandardGpuResources : public GpuResourcesProvider {
   public:
    StandardGpuResources();
    ~StandardGpuResources() override;

    std::shared_ptr<GpuResources> getResources() override;

    bool supportsBFloat16(int device);

    bool supportsBFloat16CurrentDevice();

    void noTempMemory();

    void setTempMemory(size_t size);

    void setPinnedMemory(size_t size);

    void setDefaultStream(int device, cudaStream_t stream);

    void revertDefaultStream(int device);

    void setDefaultNullStreamAllDevices();

    std::map<int, std::map<std::string, std::pair<int, size_t>>> getMemoryInfo()
            const;
    cudaStream_t getDefaultStream(int device);

#if defined USE_NVIDIA_CUVS
    raft::device_resources& getRaftHandle(int device);
#endif

    size_t getTempMemoryAvailable(int device) const;

    void syncDefaultStreamCurrentDevice();

    void setLogMemoryAllocations(bool enable);

   private:
    std::shared_ptr<StandardGpuResourcesImpl> res_;
};

}
}
#pragma GCC visibility pop
