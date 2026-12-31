/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/gpu/utils/StackDeviceMemory.h>
#include <functional>
#include <map>
#include <unordered_map>
#include <vector>

namespace faiss {
namespace gpu {

class StandardGpuResourcesImpl : public GpuResources {
   public:
    StandardGpuResourcesImpl();

    ~StandardGpuResourcesImpl() override;

    void noTempMemory();

    void setTempMemory(size_t size);

    void setPinnedMemory(size_t size);

    void setDefaultStream(int device, cudaStream_t stream) override;

    void revertDefaultStream(int device);

    cudaStream_t getDefaultStream(int device) override;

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

   private:
    bool isInitialized(int device) const;

    static size_t getDefaultTempMemForGPU(int device, size_t requested);

   private:
    std::unordered_map<int, std::unordered_map<void*, AllocRequest>> allocs_;

    std::unordered_map<int, std::unique_ptr<StackDeviceMemory>> tempMemory_;

    std::unordered_map<int, cudaStream_t> defaultStreams_;

    std::unordered_map<int, cudaStream_t> userDefaultStreams_;

    std::unordered_map<int, std::vector<cudaStream_t>> alternateStreams_;

    std::unordered_map<int, cudaStream_t> asyncCopyStreams_;

    std::unordered_map<int, cublasHandle_t> blasHandles_;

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

    void noTempMemory();

    void setTempMemory(size_t size);

    void setPinnedMemory(size_t size);

    void setDefaultStream(int device, cudaStream_t stream);

    void revertDefaultStream(int device);

    void setDefaultNullStreamAllDevices();

    std::map<int, std::map<std::string, std::pair<int, size_t>>> getMemoryInfo()
            const;

    cudaStream_t getDefaultStream(int device);

    size_t getTempMemoryAvailable(int device) const;

    void syncDefaultStreamCurrentDevice();

    void setLogMemoryAllocations(bool enable);

   private:
    std::shared_ptr<StandardGpuResourcesImpl> res_;
};

}
}
