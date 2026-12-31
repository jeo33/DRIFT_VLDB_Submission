/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/gpu/GpuIndicesOptions.h>

namespace faiss {
namespace gpu {

struct GpuClonerOptions {
    IndicesOptions indicesOptions = INDICES_64_BIT;

    bool useFloat16CoarseQuantizer = false;

    bool useFloat16 = false;

    bool usePrecomputed = false;

    long reserveVecs = 0;

    bool storeTransposed = false;

    bool verbose = false;

#if defined USE_NVIDIA_CUVS
    bool use_cuvs = true;
#else
    bool use_cuvs = false;
#endif

    bool allowCpuCoarseQuantizer = false;
};

struct GpuMultipleClonerOptions : public GpuClonerOptions {
    bool shard = false;

    int shard_type = 1;

    bool common_ivf_quantizer = false;
};

}
}
