/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <vector>

#include <faiss/IndexFlatCodes.h>
#include <faiss/impl/lattice_Zn.h>

namespace faiss {

struct IndexLattice : IndexFlatCodes {
    int nsq;
    size_t dsq;

    ZnSphereCodecAlt zn_sphere_codec;

    int scale_nbit, lattice_nbit;

    std::vector<float> trained;

    IndexLattice(idx_t d, int nsq, int scale_nbit, int r2);

    void train(idx_t n, const float* x) override;

    size_t sa_code_size() const override;

    void sa_encode(idx_t n, const float* x, uint8_t* bytes) const override;

    void sa_decode(idx_t n, const uint8_t* bytes, float* x) const override;
};

}
