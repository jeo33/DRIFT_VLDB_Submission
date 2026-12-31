/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/AutoTune.h>
#include <faiss/Index.h>

namespace faiss {
namespace gpu {

struct GpuParameterSpace : faiss::ParameterSpace {
    void initialize(const faiss::Index* index) override;

    void set_index_parameter(
            faiss::Index* index,
            const std::string& name,
            double val) const override;
};

}
}
