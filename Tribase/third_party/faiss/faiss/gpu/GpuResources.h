/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <faiss/impl/FaissAssert.h>
#include <memory>
#include <utility>
#include <vector>

namespace faiss {
namespace gpu {

class GpuResources;

enum AllocType {
    Other = 0,

    FlatData = 1,

    IVFLists = 2,

    Quantizer = 3,

    QuantizerPrecomputedCodes = 4,


    TemporaryMemoryBuffer = 10,

    TemporaryMemoryOverflow = 11,
};

std::string allocTypeToString(AllocType t);

enum MemorySpace {
    Temporary = 0,

    Device = 1,

    Unified = 2,
};

std::string memorySpaceToString(MemorySpace s);

struct AllocInfo {
    inline AllocInfo()
            : type(AllocType::Other),
              device(0),
              space(MemorySpace::Device),
              stream(nullptr) {}

    inline AllocInfo(AllocType at, int dev, MemorySpace sp, cudaStream_t st)
            : type(at), device(dev), space(sp), stream(st) {}

    std::string toString() const;

    AllocType type;

    int device;

    MemorySpace space;

    cudaStream_t stream;
};

AllocInfo makeDevAlloc(AllocType at, cudaStream_t st);

AllocInfo makeTempAlloc(AllocType at, cudaStream_t st);

AllocInfo makeSpaceAlloc(AllocType at, MemorySpace sp, cudaStream_t st);

struct AllocRequest : public AllocInfo {
    inline AllocRequest() : AllocInfo(), size(0) {}

    inline AllocRequest(const AllocInfo& info, size_t sz)
            : AllocInfo(info), size(sz) {}

    inline AllocRequest(
            AllocType at,
            int dev,
            MemorySpace sp,
            cudaStream_t st,
            size_t sz)
            : AllocInfo(at, dev, sp, st), size(sz) {}

    std::string toString() const;

    size_t size;
};

struct GpuMemoryReservation {
    GpuMemoryReservation();
    GpuMemoryReservation(
            GpuResources* r,
            int dev,
            cudaStream_t str,
            void* p,
            size_t sz);
    GpuMemoryReservation(GpuMemoryReservation&& m) noexcept;
    ~GpuMemoryReservation();

    GpuMemoryReservation& operator=(GpuMemoryReservation&& m);

    inline void* get() {
        return data;
    }

    void release();

    GpuResources* res;
    int device;
    cudaStream_t stream;
    void* data;
    size_t size;
};

class GpuResources {
   public:
    virtual ~GpuResources();

    virtual void initializeForDevice(int device) = 0;

    virtual cublasHandle_t getBlasHandle(int device) = 0;

    virtual cudaStream_t getDefaultStream(int device) = 0;

    virtual void setDefaultStream(int device, cudaStream_t stream) = 0;

    virtual std::vector<cudaStream_t> getAlternateStreams(int device) = 0;

    virtual void* allocMemory(const AllocRequest& req) = 0;

    virtual void deallocMemory(int device, void* in) = 0;

    virtual size_t getTempMemoryAvailable(int device) const = 0;

    virtual std::pair<void*, size_t> getPinnedMemory() = 0;

    virtual cudaStream_t getAsyncCopyStream(int device) = 0;


    cublasHandle_t getBlasHandleCurrentDevice();

    cudaStream_t getDefaultStreamCurrentDevice();

    size_t getTempMemoryAvailableCurrentDevice() const;

    GpuMemoryReservation allocMemoryHandle(const AllocRequest& req);

    void syncDefaultStream(int device);

    void syncDefaultStreamCurrentDevice();

    std::vector<cudaStream_t> getAlternateStreamsCurrentDevice();

    cudaStream_t getAsyncCopyStreamCurrentDevice();
};

class GpuResourcesProvider {
   public:
    virtual ~GpuResourcesProvider();

    virtual std::shared_ptr<GpuResources> getResources() = 0;
};

class GpuResourcesProviderFromInstance : public GpuResourcesProvider {
   public:
    explicit GpuResourcesProviderFromInstance(std::shared_ptr<GpuResources> p);
    ~GpuResourcesProviderFromInstance() override;

    std::shared_ptr<GpuResources> getResources() override;

   private:
    std::shared_ptr<GpuResources> res_;
};

}
}
