/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */



#ifndef FAISS_utils_h
#define FAISS_utils_h

#include <stdint.h>
#include <set>
#include <string>
#include <vector>

#include <faiss/impl/platform_macros.h>
#include <faiss/utils/Heap.h>

namespace faiss {


std::string get_compile_options();


std::string get_version();

double getmillisecs();

size_t get_mem_usage_kb();

uint64_t get_cycles();


void reflection(const float* u, float* x, size_t n, size_t d, size_t nu);

void matrix_qr(int m, int n, float* a);

void ranklist_handle_ties(int k, int64_t* idx, const float* dis);

size_t ranklist_intersection_size(
        size_t k1,
        const int64_t* v1,
        size_t k2,
        const int64_t* v2);

size_t merge_result_table_with(
        size_t n,
        size_t k,
        int64_t* I0,
        float* D0,
        const int64_t* I1,
        const float* D1,
        bool keep_min = true,
        int64_t translation = 0);

double imbalance_factor(int64_t n, int k, const int64_t* assign);

double imbalance_factor(int k, const int64_t* hist);

int ivec_hist(size_t n, const int* v, int vmax, int* hist);

void bincode_hist(size_t n, size_t nbits, const uint8_t* codes, int* hist);

uint64_t ivec_checksum(size_t n, const int32_t* a);

uint64_t bvec_checksum(size_t n, const uint8_t* a);

void bvecs_checksum(size_t n, size_t d, const uint8_t* a, uint64_t* cs);

const float* fvecs_maybe_subsample(
        size_t d,
        size_t* n,
        size_t nmax,
        const float* x,
        bool verbose = false,
        int64_t seed = 1234);

void binary_to_real(size_t d, const uint8_t* x_in, float* x_out);

void real_to_binary(size_t d, const float* x_in, uint8_t* x_out);

uint64_t hash_bytes(const uint8_t* bytes, int64_t n);

bool check_openmp();


template <typename T>
struct CombinerRangeKNN {
    int64_t nq;
    size_t k;
    T r2;
    bool keep_max;

    CombinerRangeKNN(int64_t nq, size_t k, T r2, bool keep_max)
            : nq(nq), k(k), r2(r2), keep_max(keep_max) {}

    const int64_t* I = nullptr;
    const T* D = nullptr;

    const bool* mask =
            nullptr;
    const int64_t* lim_remain = nullptr;
    const T* D_remain = nullptr;
    const int64_t* I_remain = nullptr;

    const int64_t* L_res = nullptr;
    void compute_sizes(int64_t* L_res);

    void write_result(T* D_res, int64_t* I_res);
};

struct CodeSet {
    size_t d;
    std::set<std::vector<uint8_t>> s;

    explicit CodeSet(size_t d) : d(d) {}
    void insert(size_t n, const uint8_t* codes, bool* inserted);
};

}

#endif
