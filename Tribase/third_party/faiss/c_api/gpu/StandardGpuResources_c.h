/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Copyright 2004-present Facebook. All Rights Reserved.
// -*- c -*-

#ifndef FAISS_STANDARD_GPURESOURCES_C_H
#define FAISS_STANDARD_GPURESOURCES_C_H

#include <cuda_runtime_api.h>
#include "../faiss_c.h"
#include "GpuResources_c.h"

#ifdef __cplusplus
extern "C" {
#endif

FAISS_DECLARE_CLASS_INHERITED(StandardGpuResources, GpuResourcesProvider)

FAISS_DECLARE_DESTRUCTOR(StandardGpuResources)

int faiss_StandardGpuResources_new(FaissStandardGpuResources**);

int faiss_StandardGpuResources_noTempMemory(FaissStandardGpuResources*);

int faiss_StandardGpuResources_setTempMemory(
        FaissStandardGpuResources*,
        size_t size);

int faiss_StandardGpuResources_setPinnedMemory(
        FaissStandardGpuResources*,
        size_t size);

int faiss_StandardGpuResources_setDefaultStream(
        FaissStandardGpuResources*,
        int device,
        cudaStream_t stream);

int faiss_StandardGpuResources_setDefaultNullStreamAllDevices(
        FaissStandardGpuResources*);

#ifdef __cplusplus
}
#endif
#endif
