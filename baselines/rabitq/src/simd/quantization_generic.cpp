#include <cstddef>

#include "rabitqlib/simd/quantization_dispatch.hpp"
#include "rescale_search.hpp"

namespace rabitqlib::simd {
double best_rescale_factor_generic(const float*, size_t, int, double, double) { return -1; }
namespace detail {

RescaleScratch& get_thread_local_rescale_scratch(size_t dim) {
    thread_local RescaleScratch scratch;
    if (scratch.magnitudes.size() < dim)
        scratch.magnitudes.resize(dim);
    if (scratch.reciprocals.size() < dim)
        scratch.reciprocals.resize(dim);
    return scratch;
}

}
}
