/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Index.h>

#pragma GCC visibility push(default)
namespace faiss {
namespace gpu {

class GpuResourcesProvider;

enum class DistanceDataType {
    F32 = 1,
    F16,
    BF16,
};

enum class IndicesDataType {
    I64 = 1,
    I32,
};

struct GpuDistanceParams {

    faiss::MetricType metric = METRIC_L2;

    float metricArg = 0;

    int k = 0;

    int dims = 0;


    const void* vectors = nullptr;
    DistanceDataType vectorType = DistanceDataType::F32;
    bool vectorsRowMajor = true;
    idx_t numVectors = 0;

    const float* vectorNorms = nullptr;


    const void* queries = nullptr;
    DistanceDataType queryType = DistanceDataType::F32;
    bool queriesRowMajor = true;
    idx_t numQueries = 0;


    float* outDistances = nullptr;

    bool ignoreOutDistances = false;

    IndicesDataType outIndicesType = IndicesDataType::I64;
    void* outIndices = nullptr;


    int device = -1;

#if defined USE_NVIDIA_CUVS
    bool use_cuvs = true;
#else
    bool use_cuvs = false;
#endif
};

bool should_use_cuvs(GpuDistanceParams args);

void bfKnn(GpuResourcesProvider* resources, const GpuDistanceParams& args);

void bfKnn_tiling(
        GpuResourcesProvider* resources,
        const GpuDistanceParams& args,
        size_t vectorsMemoryLimit,
        size_t queriesMemoryLimit);

void bruteForceKnn(
        GpuResourcesProvider* resources,
        faiss::MetricType metric,
        const float* vectors,
        bool vectorsRowMajor,
        idx_t numVectors,
        const float* queries,
        bool queriesRowMajor,
        idx_t numQueries,
        int dims,
        int k,
        float* outDistances,
        idx_t* outIndices);

}
}
#pragma GCC visibility pop
