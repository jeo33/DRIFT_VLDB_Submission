
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "rabitqlib/defines.hpp"

namespace rabitqlib::fastscan {

constexpr static size_t kBatchSize = 32;

constexpr static std::array<int, 16> kPos = {
    3 ,
    3 ,
    2 ,
    3 ,
    1 ,
    3 ,
    2 ,
    3 ,
    0 ,
    3 ,
    2 ,
    3 ,
    1 ,
    3 ,
    2 ,
    3 ,
};

constexpr static std::array<int, 16> kPerm0 = {
    0,
    8,
    1,
    9,
    2,
    10,
    3,
    11,
    4,
    12,
    5,
    13,
    6,
    14,
    7,
    15};

template <typename T, class TA>
static inline void get_column(
    const T* src, size_t rows, size_t cols, size_t row, size_t col, TA& dest
) {
    size_t k = 0;
    size_t max_k = std::min(rows - row, dest.size());
    for (; k < max_k; ++k) {
        dest[k] = src[((k + row) * cols) + col];
    }
    if (k < dest.size()) {
        std::fill(dest.begin() + k, dest.end(), 0);
    }
}

inline void pack_codes(
    size_t padded_dim, const uint8_t* quantization_code, size_t num, uint8_t* blocks
) {
    size_t cols = padded_dim / 8;

    size_t row = 0;
    for (; num - row >= kBatchSize; row += kBatchSize) {
        for (size_t i = 0; i < cols; ++i) {
            for (size_t j = 0; j < 16; ++j) {
                const size_t first = row + kPerm0[j];
                const uint8_t a = quantization_code[first * cols + i];
                const uint8_t b = quantization_code[(first + 16) * cols + i];
                blocks[j] = (a >> 4) | (b & 0xF0);
                blocks[j + 16] = (a & 0x0F) | (b << 4);
            }
            blocks += 32;
        }
    }

    if (row < num) {
        std::array<uint8_t, 32> col;
        for (size_t i = 0; i < cols; ++i) {
            get_column(quantization_code, num, cols, row, i, col);
            for (size_t j = 0; j < 16; ++j) {
                const uint8_t a = col[kPerm0[j]];
                const uint8_t b = col[kPerm0[j] + 16];
                blocks[j] = (a >> 4) | (b & 0xF0);
                blocks[j + 16] = (a & 0x0F) | (b << 4);
            }
            blocks += 32;
        }
    }
}

void accumulate(
    const uint8_t* __restrict__ codes,
    const uint8_t* __restrict__ lp_table,
    int32_t* __restrict__ result,
    size_t dim
);

template <typename T>
inline void pack_lut(size_t dim, const T* __restrict__ query, T* __restrict__ lut) {
    size_t num_codebook = dim >> 2;
    volatile T zero = 0;
    for (size_t i = 0; i < num_codebook; ++i) {
        lut[0] = zero;
        for (size_t j = 1; j < 16; ++j) {
            lut[j] = lut[j - LOWBIT(j)] + query[kPos[j]];
        }
        lut += 16;
        query += 4;
    }
}
template <>
void pack_lut<float>(size_t dim, const float* __restrict__ query, float* __restrict__ lut);
}
