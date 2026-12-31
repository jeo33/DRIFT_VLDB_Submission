/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/gpu/utils/Tensor.cuh>

namespace faiss {
namespace gpu {

template <
        typename T,
        int Dim,
        bool InnerContig = false,
        typename IndexT = idx_t,
        template <typename U> class PtrTraits = traits::DefaultPtrTraits>
class HostTensor : public Tensor<T, Dim, InnerContig, IndexT, PtrTraits> {
   public:
    typedef IndexT IndexType;
    typedef typename PtrTraits<T>::PtrType DataPtrType;

    __host__ HostTensor();

    __host__ ~HostTensor();

    __host__ HostTensor(HostTensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t);

    __host__ HostTensor<T, Dim, InnerContig, IndexT, PtrTraits>& operator=(
            HostTensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t);

    __host__ HostTensor(const IndexT sizes[Dim]);
    __host__ HostTensor(std::initializer_list<IndexT> sizes);

    __host__ HostTensor(DataPtrType data, const IndexT sizes[Dim]);
    __host__ HostTensor(DataPtrType data, std::initializer_list<IndexT> sizes);

    __host__ HostTensor(
            DataPtrType data,
            const IndexT sizes[Dim],
            const IndexT strides[Dim]);

    __host__ HostTensor(
            const Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t,
            cudaStream_t stream);

    __host__ HostTensor<T, Dim, InnerContig, IndexT, PtrTraits>& zero();

    __host__ T
    maxDiff(const HostTensor<T, Dim, InnerContig, IndexT, PtrTraits>& t) const;

    __host__ bool equal(
            const HostTensor<T, Dim, InnerContig, IndexT, PtrTraits>& t) const {
        return (maxDiff(t) == (T)0);
    }

   private:
    enum AllocState {
        Owner,

        NotOwner,
    };

    AllocState state_;
};

}
}

#include <faiss/gpu/utils/HostTensor-inl.cuh>
