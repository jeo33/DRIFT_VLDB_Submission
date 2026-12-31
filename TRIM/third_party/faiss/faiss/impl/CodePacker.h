/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/MetricType.h>

namespace faiss {

struct CodePacker {
    size_t code_size;
    size_t nvec;
    size_t block_size;

    virtual void pack_1(
            const uint8_t*
                    flat_code,
            size_t offset,
            uint8_t* block
    ) const = 0;

    virtual void unpack_1(
            const uint8_t* block,
            size_t offset,
            uint8_t* flat_code
    ) const = 0;

    virtual void pack_all(
            const uint8_t* flat_codes,
            uint8_t* block
    ) const;

    virtual void unpack_all(
            const uint8_t* block,
            uint8_t* flat_codes
    ) const;

    virtual ~CodePacker() {}
};

struct CodePackerFlat : CodePacker {
    explicit CodePackerFlat(size_t code_size);

    void pack_1(const uint8_t* flat_code, size_t offset, uint8_t* block)
            const final;
    void unpack_1(const uint8_t* block, size_t offset, uint8_t* flat_code)
            const final;

    void pack_all(const uint8_t* flat_codes, uint8_t* block) const final;
    void unpack_all(const uint8_t* block, uint8_t* flat_codes) const final;
};

}
