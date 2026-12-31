/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/gpu/impl/RemapIndices.h>
#include <faiss/impl/FaissAssert.h>

namespace faiss {
namespace gpu {

void ivfOffsetToUserIndex(
        idx_t* indices,
        idx_t numLists,
        idx_t queries,
        int k,
        const std::vector<std::vector<idx_t>>& listOffsetToUserIndex) {
    FAISS_ASSERT(numLists == listOffsetToUserIndex.size());

#pragma omp parallel for
    for (idx_t q = 0; q < queries; ++q) {
        for (idx_t r = 0; r < k; ++r) {
            auto offsetIndex = indices[q * k + r];

            if (offsetIndex < 0) {
                continue;
            }

            int listId = (int)(offsetIndex >> 32);
            int listOffset = (int)(offsetIndex & 0xffffffff);

            FAISS_ASSERT(listId < numLists);
            auto& listIndices = listOffsetToUserIndex[listId];

            FAISS_ASSERT(listOffset < listIndices.size());
            indices[q * k + r] = listIndices[listOffset];
        }
    }
}

}
}
