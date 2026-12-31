/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Copyright 2004-present Facebook. All Rights Reserved.
// -*- c -*-

#ifndef FAISS_GPU_RESOURCES_C_H
#define FAISS_GPU_RESOURCES_C_H

#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#include "../faiss_c.h"

#ifdef __cplusplus
extern "C" {
#endif

FAISS_DECLARE_CLASS(GpuResources)

FAISS_DECLARE_DESTRUCTOR(GpuResources)

int faiss_GpuResources_initializeForDevice(FaissGpuResources*, int);

int faiss_GpuResources_getBlasHandle(FaissGpuResources*, int, cublasHandle_t*);

int faiss_GpuResources_getDefaultStream(FaissGpuResources*, int, cudaStream_t*);

int faiss_GpuResources_getPinnedMemory(FaissGpuResources*, void**, size_t*);

int faiss_GpuResources_getAsyncCopyStream(
        FaissGpuResources*,
        int,
        cudaStream_t*);

int faiss_GpuResources_getBlasHandleCurrentDevice(
        FaissGpuResources*,
        cublasHandle_t*);

int faiss_GpuResources_getDefaultStreamCurrentDevice(
        FaissGpuResources*,
        cudaStream_t*);

int faiss_GpuResources_syncDefaultStream(FaissGpuResources*, int);

int faiss_GpuResources_syncDefaultStreamCurrentDevice(FaissGpuResources*);

int faiss_GpuResources_getAsyncCopyStreamCurrentDevice(
        FaissGpuResources*,
        cudaStream_t*);

FAISS_DECLARE_CLASS(GpuResourcesProvider)

FAISS_DECLARE_DESTRUCTOR(GpuResourcesProvider)

int faiss_GpuResourcesProvider_getResources(
        FaissGpuResourcesProvider*,
        FaissGpuResources**);

#ifdef __cplusplus
}
#endif
#endif
