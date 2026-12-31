/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */



#pragma once

#include <stdint.h>
#include <random>

namespace faiss {


struct RandomGenerator {
    std::mt19937 mt;

    int rand_int();

    int64_t rand_int64();

    int rand_int(int max);

    float rand_float();

    double rand_double();

    explicit RandomGenerator(int64_t seed = 1234);
};

struct SplitMix64RandomGenerator {
    uint64_t state;

    int rand_int();

    int64_t rand_int64();

    int rand_int(int max);

    float rand_float();

    double rand_double();

    explicit SplitMix64RandomGenerator(int64_t seed = 1234);

    uint64_t next();
};

void float_rand(float* x, size_t n, int64_t seed);
void float_randn(float* x, size_t n, int64_t seed);
void int64_rand(int64_t* x, size_t n, int64_t seed);
void byte_rand(uint8_t* x, size_t n, int64_t seed);
void int64_rand_max(int64_t* x, size_t n, uint64_t max, int64_t seed);

void rand_perm(int* perm, size_t n, int64_t seed);
void rand_perm_splitmix64(int* perm, size_t n, int64_t seed);

void rand_smooth_vectors(size_t n, size_t d, float* x, int64_t seed);

}
