/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Copyright 2004-present Facebook. All Rights Reserved.
// -*- c -*-

#ifndef FAISS_GPU_CLONER_OPTIONS_C_H
#define FAISS_GPU_CLONER_OPTIONS_C_H

#include "../faiss_c.h"
#include "GpuIndicesOptions_c.h"

#ifdef __cplusplus
extern "C" {
#endif

FAISS_DECLARE_CLASS(GpuClonerOptions)

FAISS_DECLARE_DESTRUCTOR(GpuClonerOptions)

int faiss_GpuClonerOptions_new(FaissGpuClonerOptions**);

FAISS_DECLARE_GETTER_SETTER(
        GpuClonerOptions,
        FaissIndicesOptions,
        indicesOptions)

FAISS_DECLARE_GETTER_SETTER(GpuClonerOptions, int, useFloat16CoarseQuantizer)

FAISS_DECLARE_GETTER_SETTER(GpuClonerOptions, int, useFloat16)

FAISS_DECLARE_GETTER_SETTER(GpuClonerOptions, int, usePrecomputed)

FAISS_DECLARE_GETTER_SETTER(GpuClonerOptions, long, reserveVecs)

FAISS_DECLARE_GETTER_SETTER(GpuClonerOptions, int, storeTransposed)

FAISS_DECLARE_GETTER_SETTER(GpuClonerOptions, int, verbose)

FAISS_DECLARE_CLASS_INHERITED(GpuMultipleClonerOptions, GpuClonerOptions)

FAISS_DECLARE_DESTRUCTOR(GpuMultipleClonerOptions)

int faiss_GpuMultipleClonerOptions_new(FaissGpuMultipleClonerOptions**);

FAISS_DECLARE_GETTER_SETTER(GpuMultipleClonerOptions, int, shard)

FAISS_DECLARE_GETTER_SETTER(GpuMultipleClonerOptions, int, shard_type)

#ifdef __cplusplus
}
#endif
#endif
