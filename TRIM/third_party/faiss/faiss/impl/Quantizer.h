/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <stdint.h>

namespace faiss {

struct Quantizer {
    size_t d;
    size_t code_size;

    explicit Quantizer(size_t d = 0, size_t code_size = 0)
            : d(d), code_size(code_size) {}

    virtual void train(size_t n, const float* x) = 0;

    virtual void compute_codes(const float* x, uint8_t* codes, size_t n)
            const = 0;

    virtual void decode(const uint8_t* code, float* x, size_t n) const = 0;

    virtual ~Quantizer() {}
};

}
