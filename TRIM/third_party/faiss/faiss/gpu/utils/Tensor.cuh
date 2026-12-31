/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <assert.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <faiss/Index.h>
#include <stdint.h>
#include <initializer_list>
#include <vector>


namespace faiss {
namespace gpu {

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
class Tensor;

namespace detail {
template <
        typename TensorType,
        int SubDim,
        template <typename U>
        class PtrTraits>
class SubTensor;
}

namespace traits {

template <typename T>
struct RestrictPtrTraits {
    typedef T* __restrict__ PtrType;
};

template <typename T>
struct DefaultPtrTraits {
    typedef T* PtrType;
};

}

template <
        typename T,
        int Dim,
        bool InnerContig = false,
        typename IndexT = idx_t,
        template <typename U> class PtrTraits = traits::DefaultPtrTraits>
class Tensor {
   public:
    enum { NumDim = Dim };
    typedef T DataType;
    typedef IndexT IndexType;
    enum { IsInnerContig = InnerContig };
    typedef typename PtrTraits<T>::PtrType DataPtrType;
    typedef Tensor<T, Dim, InnerContig, IndexT, PtrTraits> TensorType;

    __host__ __device__ Tensor();

    __host__ __device__
    Tensor(Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t);

    __host__ __device__
    Tensor(Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t);

    __host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&
    operator=(Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t);

    __host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&
    operator=(Tensor<T, Dim, InnerContig, IndexT, PtrTraits>&& t);

    __host__ __device__ Tensor(DataPtrType data, const IndexT sizes[Dim]);
    __host__ __device__
    Tensor(DataPtrType data, std::initializer_list<IndexT> sizes);

    __host__ __device__
    Tensor(DataPtrType data,
           const IndexT sizes[Dim],
           const IndexT strides[Dim]);

    __host__ void copyFrom(
            const Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t,
            cudaStream_t stream);

    __host__ void copyTo(
            Tensor<T, Dim, InnerContig, IndexT, PtrTraits>& t,
            cudaStream_t stream);

    __host__ void copyFrom(const std::vector<T>& v, cudaStream_t stream);

    __host__ std::vector<T> copyToVector(cudaStream_t stream);

    template <typename OtherT, int OtherDim>
    __host__ __device__ bool isSame(
            const Tensor<OtherT, OtherDim, InnerContig, IndexT, PtrTraits>& rhs)
            const;

    template <typename OtherT, int OtherDim>
    __host__ __device__ bool isSameSize(
            const Tensor<OtherT, OtherDim, InnerContig, IndexT, PtrTraits>& rhs)
            const;

    template <typename U>
    __host__ __device__ Tensor<U, Dim, InnerContig, IndexT, PtrTraits> cast();

    template <typename U>
    __host__ __device__ const Tensor<U, Dim, InnerContig, IndexT, PtrTraits>
    cast() const;

    template <typename U>
    __host__ __device__ Tensor<U, Dim, InnerContig, IndexT, PtrTraits>
    castResize();

    template <typename U>
    __host__ __device__ const Tensor<U, Dim, InnerContig, IndexT, PtrTraits>
    castResize() const;

    template <typename U>
    __host__ __device__ bool canCastResize() const;

    template <typename NewIndexT>
    __host__ Tensor<T, Dim, InnerContig, NewIndexT, PtrTraits> castIndexType()
            const;

    template <typename NewIndexT>
    __host__ bool canUseIndexType() const;

    __host__ __device__ inline DataPtrType data() {
        return data_;
    }

    __host__ __device__ inline DataPtrType end() {
        return data() + numElements();
    }

    __host__ __device__ inline const DataPtrType data() const {
        return data_;
    }

    __host__ __device__ inline DataPtrType end() const {
        return data() + numElements();
    }

    template <typename U>
    __host__ __device__ inline typename PtrTraits<U>::PtrType dataAs() {
        return reinterpret_cast<typename PtrTraits<U>::PtrType>(data_);
    }

    template <typename U>
    __host__ __device__ inline const typename PtrTraits<const U>::PtrType
    dataAs() const {
        return reinterpret_cast<typename PtrTraits<const U>::PtrType>(data_);
    }

    __host__ __device__ inline detail::
            SubTensor<TensorType, Dim - 1, PtrTraits> operator[](IndexT);

    __host__ __device__ inline const detail::
            SubTensor<TensorType, Dim - 1, PtrTraits> operator[](IndexT) const;

    __host__ __device__ inline IndexT getSize(int i) const {
        return size_[i];
    }

    __host__ __device__ inline IndexT getStride(int i) const {
        return stride_[i];
    }

    __host__ __device__ IndexT numElements() const;

    __host__ __device__ size_t getSizeInBytes() const {
        return numElements() * sizeof(T);
    }

    __host__ __device__ inline const IndexT* sizes() const {
        return size_;
    }

    __host__ __device__ inline const IndexT* strides() const {
        return stride_;
    }

    __host__ __device__ bool isContiguous() const;

    __host__ __device__ bool isConsistentlySized(int i) const;

    __host__ __device__ bool isConsistentlySized() const;

    __host__ __device__ bool isContiguousDim(int i) const;

    __host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits> transpose(
            int dim1,
            int dim2) const;

    __host__ __device__ Tensor<T, Dim, false, IndexT, PtrTraits>
    transposeInnermost(int dim1) const;

    template <int NewDim>
    __host__ __device__ Tensor<T, NewDim, InnerContig, IndexT, PtrTraits>
    upcastOuter();

    template <int NewDim>
    __host__ __device__ Tensor<T, NewDim, InnerContig, IndexT, PtrTraits>
    upcastInner();

    template <int NewDim>
    __host__ __device__ Tensor<T, NewDim, InnerContig, IndexT, PtrTraits>
    downcastOuter();

    template <int NewDim>
    __host__ __device__ Tensor<T, NewDim, InnerContig, IndexT, PtrTraits>
    downcastInner();

    template <int SubDim>
    __host__ __device__ Tensor<T, SubDim, InnerContig, IndexT, PtrTraits> view(
            DataPtrType at);

    template <int SubDim>
    __host__ __device__ Tensor<T, SubDim, InnerContig, IndexT, PtrTraits> view();

    __host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits>
    narrowOutermost(IndexT start, IndexT size);

    __host__ __device__ Tensor<T, Dim, InnerContig, IndexT, PtrTraits> narrow(
            int dim,
            IndexT start,
            IndexT size);

    template <int NewDim>
    __host__ __device__ Tensor<T, NewDim, InnerContig, IndexT, PtrTraits> view(
            std::initializer_list<IndexT> sizes);

   protected:
    DataPtrType data_;

    IndexT stride_[Dim];

    IndexT size_[Dim];
};

namespace detail {

template <typename IndexType>
bool canUseIndexType() {
    return true;
}

template <typename IndexType, typename T, typename... U>
bool canUseIndexType(const T& arg, const U&... args) {
    return arg.template canUseIndexType<IndexType>() &&
            canUseIndexType(args...);
}

}

template <typename IndexType, typename... T>
bool canUseIndexType(const T&... args) {
    return detail::canUseIndexType(args...);
}

namespace detail {

template <typename TensorType, template <typename U> class PtrTraits>
class SubTensor<TensorType, 0, PtrTraits> {
   public:
    __host__ __device__ SubTensor<TensorType, 0, PtrTraits> operator=(
            typename TensorType::DataType val) {
        *data_ = val;
        return *this;
    }

    __host__ __device__ operator typename TensorType::DataType &() {
        return *data_;
    }

    __host__ __device__ operator const typename TensorType::DataType &() const {
        return *data_;
    }

    __host__ __device__ typename TensorType::DataType* operator&() {
        return data_;
    }

    __host__ __device__ const typename TensorType::DataType* operator&() const {
        return data_;
    }

    __host__ __device__ inline typename TensorType::DataPtrType data() {
        return data_;
    }

    __host__ __device__ inline const typename TensorType::DataPtrType data()
            const {
        return data_;
    }

    template <typename T>
    __host__ __device__ T& as() {
        return *dataAs<T>();
    }

    template <typename T>
    __host__ __device__ const T& as() const {
        return *dataAs<T>();
    }

    template <typename T>
    __host__ __device__ inline typename PtrTraits<T>::PtrType dataAs() {
        return reinterpret_cast<typename PtrTraits<T>::PtrType>(data_);
    }

    template <typename T>
    __host__ __device__ inline typename PtrTraits<const T>::PtrType dataAs()
            const {
        return reinterpret_cast<typename PtrTraits<const T>::PtrType>(data_);
    }

    __device__ inline typename TensorType::DataType ldg() const {
#if __CUDA_ARCH__ >= 350 || defined(USE_AMD_ROCM)
        return __ldg(data_);
#else
        return *data_;
#endif
    }

    template <typename T>
    __device__ inline T ldgAs() const {
#if __CUDA_ARCH__ >= 350 || defined(USE_AMD_ROCM)
        return __ldg(dataAs<T>());
#else
        return as<T>();
#endif
    }

   protected:
    friend class SubTensor<TensorType, 1, PtrTraits>;

    friend class Tensor<
            typename TensorType::DataType,
            1,
            TensorType::IsInnerContig,
            typename TensorType::IndexType,
            PtrTraits>;

    __host__ __device__ inline SubTensor(
            TensorType& t,
            typename TensorType::DataPtrType data)
            : tensor_(t), data_(data) {}

    TensorType& tensor_;

    typename TensorType::DataPtrType const data_;
};

template <
        typename TensorType,
        int SubDim,
        template <typename U>
        class PtrTraits>
class SubTensor {
   public:
    __host__ __device__ inline SubTensor<TensorType, SubDim - 1, PtrTraits>
    operator[](typename TensorType::IndexType index) {
        if (TensorType::IsInnerContig && SubDim == 1) {
            return SubTensor<TensorType, SubDim - 1, PtrTraits>(
                    tensor_, data_ + index);
        } else {
            return SubTensor<TensorType, SubDim - 1, PtrTraits>(
                    tensor_,
                    data_ +
                            index *
                                    tensor_.getStride(
                                            TensorType::NumDim - SubDim));
        }
    }

    __host__ __device__ inline const SubTensor<
            TensorType,
            SubDim - 1,
            PtrTraits>
    operator[](typename TensorType::IndexType index) const {
        if (TensorType::IsInnerContig && SubDim == 1) {
            return SubTensor<TensorType, SubDim - 1, PtrTraits>(
                    tensor_, data_ + index);
        } else {
            return SubTensor<TensorType, SubDim - 1, PtrTraits>(
                    tensor_,
                    data_ +
                            index *
                                    tensor_.getStride(
                                            TensorType::NumDim - SubDim));
        }
    }

    __host__ __device__ typename TensorType::DataType* operator&() {
        return data_;
    }

    __host__ __device__ const typename TensorType::DataType* operator&() const {
        return data_;
    }

    __host__ __device__ inline typename TensorType::DataPtrType data() {
        return data_;
    }

    __host__ __device__ inline const typename TensorType::DataPtrType data()
            const {
        return data_;
    }

    template <typename T>
    __host__ __device__ T& as() {
        return *dataAs<T>();
    }

    template <typename T>
    __host__ __device__ const T& as() const {
        return *dataAs<T>();
    }

    template <typename T>
    __host__ __device__ inline typename PtrTraits<T>::PtrType dataAs() {
        return reinterpret_cast<typename PtrTraits<T>::PtrType>(data_);
    }

    template <typename T>
    __host__ __device__ inline typename PtrTraits<const T>::PtrType dataAs()
            const {
        return reinterpret_cast<typename PtrTraits<const T>::PtrType>(data_);
    }

    __device__ inline typename TensorType::DataType ldg() const {
#if __CUDA_ARCH__ >= 350 || defined(USE_AMD_ROCM)
        return __ldg(data_);
#else
        return *data_;
#endif
    }

    template <typename T>
    __device__ inline T ldgAs() const {
#if __CUDA_ARCH__ >= 350 || defined(USE_AMD_ROCM)
        return __ldg(dataAs<T>());
#else
        return as<T>();
#endif
    }

    Tensor<typename TensorType::DataType,
           SubDim,
           TensorType::IsInnerContig,
           typename TensorType::IndexType,
           PtrTraits>
    view() {
        return tensor_.template view<SubDim>(data_);
    }

   protected:
    friend class SubTensor<TensorType, SubDim + 1, PtrTraits>;

    friend class Tensor<
            typename TensorType::DataType,
            TensorType::NumDim,
            TensorType::IsInnerContig,
            typename TensorType::IndexType,
            PtrTraits>;

    __host__ __device__ inline SubTensor(
            TensorType& t,
            typename TensorType::DataPtrType data)
            : tensor_(t), data_(data) {}

    TensorType& tensor_;

    typename TensorType::DataPtrType const data_;
};

}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ inline detail::SubTensor<
        Tensor<T, Dim, InnerContig, IndexT, PtrTraits>,
        Dim - 1,
        PtrTraits>
Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::operator[](IndexT index) {
    return detail::SubTensor<TensorType, Dim - 1, PtrTraits>(
            detail::SubTensor<TensorType, Dim, PtrTraits>(*this, data_)[index]);
}

template <
        typename T,
        int Dim,
        bool InnerContig,
        typename IndexT,
        template <typename U>
        class PtrTraits>
__host__ __device__ inline const detail::SubTensor<
        Tensor<T, Dim, InnerContig, IndexT, PtrTraits>,
        Dim - 1,
        PtrTraits>
Tensor<T, Dim, InnerContig, IndexT, PtrTraits>::operator[](IndexT index) const {
    return detail::SubTensor<TensorType, Dim - 1, PtrTraits>(
            detail::SubTensor<TensorType, Dim, PtrTraits>(
                    const_cast<TensorType&>(*this), data_)[index]);
}

}
}

#include <faiss/gpu/utils/Tensor-inl.cuh>
