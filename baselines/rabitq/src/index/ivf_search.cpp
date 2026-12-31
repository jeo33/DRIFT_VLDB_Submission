#include <cstddef>

#include "rabitqlib/defines.hpp"
#include "rabitqlib/index/ivf/ivf.hpp"
#include "rabitqlib/utils/buffer.hpp"

namespace rabitqlib::ivf::detail {
void insert_candidates(
    buffer::SearchBuffer<float>& knns, const PID* ids, const float* distances, size_t count
) {
    for (size_t i = 0; i < count; ++i) {
        knns.insert(ids[i], distances[i]);
    }
}
}
