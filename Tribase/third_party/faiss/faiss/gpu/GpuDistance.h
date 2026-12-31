/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Index.h>

namespace faiss {
namespace gpu {

class GpuResourcesProvider;

enum class DistanceDataType {
    F32 = 1,
    F16,
};

enum class IndicesDataType {
    I64 = 1,
    I32,
};

struct GpuDistanceParams {
    GpuDistanceParams()
            : metric(faiss::MetricType::METRIC_L2),
              metricArg(0),
              k(0),
              dims(0),
              vectors(nullptr),
              vectorType(DistanceDataType::F32),
              vectorsRowMajor(true),
              numVectors(0),
              vectorNorms(nullptr),
              queries(nullptr),
              queryType(DistanceDataType::F32),
              queriesRowMajor(true),
              numQueries(0),
              outDistances(nullptr),
              ignoreOutDistances(false),
              outIndicesType(IndicesDataType::I64),
              outIndices(nullptr),
              device(-1) {}


    faiss::MetricType metric;

    float metricArg;

    int k;

    int dims;


    const void* vectors;
    DistanceDataType vectorType;
    bool vectorsRowMajor;
    idx_t numVectors;

    const float* vectorNorms;


    const void* queries;
    DistanceDataType queryType;
    bool queriesRowMajor;
    idx_t numQueries;


    float* outDistances;

    bool ignoreOutDistances;

    IndicesDataType outIndicesType;
    void* outIndices;


    int device;
};

void bfKnn(GpuResourcesProvider* resources, const GpuDistanceParams& args);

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
