/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Copyright 2004-present Facebook. All Rights Reserved.
// -*- c -*-

#ifndef FAISS_DISTANCES_C_H
#define FAISS_DISTANCES_C_H

#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif


void faiss_pairwise_L2sqr(
        int64_t d,
        int64_t nq,
        const float* xq,
        int64_t nb,
        const float* xb,
        float* dis,
        int64_t ldq,
        int64_t ldb,
        int64_t ldd);

void faiss_pairwise_L2sqr_with_defaults(
        int64_t d,
        int64_t nq,
        const float* xq,
        int64_t nb,
        const float* xb,
        float* dis);

void faiss_fvec_inner_products_ny(
        float* ip,
        const float* x,
        const float* y,
        size_t d,
        size_t ny);

void faiss_fvec_L2sqr_ny(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny);

float faiss_fvec_norm_L2sqr(const float* x, size_t d);

void faiss_fvec_norms_L2(float* norms, const float* x, size_t d, size_t nx);

void faiss_fvec_norms_L2sqr(float* norms, const float* x, size_t d, size_t nx);

void faiss_fvec_renorm_L2(size_t d, size_t nx, float* x);

void faiss_set_distance_compute_blas_threshold(int value);

int faiss_get_distance_compute_blas_threshold();

void faiss_set_distance_compute_blas_query_bs(int value);

int faiss_get_distance_compute_blas_query_bs();

void faiss_set_distance_compute_blas_database_bs(int value);

int faiss_get_distance_compute_blas_database_bs();

void faiss_set_distance_compute_min_k_reservoir(int value);

int faiss_get_distance_compute_min_k_reservoir();

#ifdef __cplusplus
}
#endif

#endif
