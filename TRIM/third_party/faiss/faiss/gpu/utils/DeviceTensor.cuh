/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/utils/Tensor.cuh>

namespace faiss {
namespace gpu {

template <
        typename T,
        int Dim,
        bool InnerContig = false,
        typename IndexT = idx_t,
        template <typename U> class PtrTraits = traits::DefaultPtrTraits>
class DeviceTensor : public Tensor<T, Dim, InnerContig, IndexT, PtrTraits> {
   public:
    typedef IndexT IndexType;
    typedef typename PtrTraits<T>::PtrType DataPtrType;

    __host__ DeviceTensor();

    __host__ ~DeviceTensor();

    __host__ DeviceTensor(
            DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t);

    __host__ DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& operator=(
            DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t);

    __host__ DeviceTensor(
            GpuResources* res,
            const AllocInfo& info,
            const IndexT sizes[Dim]);

    __host__ DeviceTensor(
            GpuResources* res,
            const AllocInfo& info,
            std::initializer_list<IndexT> sizes);

    __host__ DeviceTensor(DataPtrType data, const IndexT sizes[Dim]);

    __host__ DeviceTensor(
            DataPtrType data,
            std::initializer_list<IndexT> sizes);

    __host__ DeviceTensor(
            DataPtrType data,
            const IndexT sizes[Dim],
            const IndexT strides[Dim]);

    __host__ DeviceTensor(
            GpuResources* res,
            const AllocInfo& info,
            Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t);

    __host__ DeviceTensor<T, Dim, InnerContig, IndexT, PtrTraits>& zero(
            cudaStream_t stream);

   private:
    GpuMemoryReservation reservation_;
};

}
}

#include <faiss/gpu/utils/DeviceTensor-inl.cuh>
