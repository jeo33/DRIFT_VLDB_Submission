#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <utility>
#include "rabitqlib/defines.hpp"
#include "rabitqlib/simd/space_dispatch.hpp"
#include "rabitqlib/simd/warmup_dispatch.hpp"
#include "rabitqlib/simd/rotator_dispatch.hpp"
#include "rabitqlib/simd/quantization_dispatch.hpp"
#include "rabitqlib/simd/matrix_dispatch.hpp"
#include "rabitqlib/simd/pack_excode_dispatch.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/index/hnsw/hnsw.hpp"
#include "rabitqlib/simd/hnsw_dispatch.hpp"

namespace rabitqlib::simd {
float euclidean_sqr(const float* a, const float* b, size_t dim) { return euclidean_sqr_generic(a, b, dim); }
float dot_product(const float* a, const float* b, size_t dim) { return dot_product_generic(a, b, dim); }
float dot_product_dis(const float* a, const float* b, size_t dim) { return dot_product_dis_generic(a, b, dim); }
float l2norm_sqr(const float* a, size_t dim) { return l2norm_sqr_generic(a, dim); }
void scalar_quantize_uint8(uint8_t* r, const float* v, size_t dim, float lo, float delta) {
    const float od = 1.0F / delta; for (size_t i = 0; i < dim; i++) r[i] = static_cast<uint8_t>(std::round((v[i] - lo) * od)); }
void scalar_quantize_uint16(uint16_t* r, const float* v, size_t dim, float lo, float delta) {
    const float od = 1.0F / delta; for (size_t i = 0; i < dim; i++) r[i] = static_cast<uint16_t>(std::round((v[i] - lo) * od)); }
void flip_sign(const uint8_t* flip, float* data, size_t dim) {
    for (size_t i = 0; i < dim; i++) if ((flip[i >> 3] >> (i & 7)) & 1U) data[i] = -data[i]; }
void kacs_walk(float* data, size_t len) {
    const size_t h = len / 2; for (size_t i = 0; i < h; i++) { float x = data[i], y = data[i + h]; data[i] = x + y; data[i + h] = x - y; } }
static void fht_scalar(float* d, size_t n) {
    for (size_t len = 1; len < n; len <<= 1) for (size_t i = 0; i < n; i += 2 * len) for (size_t j = i; j < i + len; j++) {
        float a = d[j], b = d[j + len]; d[j] = a + b; d[j + len] = a - b; } }
static void rescale_scalar(float* d, size_t n, float f) { for (size_t i = 0; i < n; i++) d[i] *= f; }
void fht_rotate(const float* data, float* out, size_t dim, size_t padded_dim, size_t trunc_dim, float fac, const uint8_t* flip) {
    if (trunc_dim < 64 || (trunc_dim & (trunc_dim - 1)) != 0 || trunc_dim > padded_dim) throw std::invalid_argument("Unsupported dimension for FhtKacRotator");
    std::memcpy(out, data, sizeof(float) * dim); std::fill(out + dim, out + padded_dim, 0.0F);
    const size_t fb = padded_dim / 8;
    if (trunc_dim == padded_dim) {
        for (int r = 0; r < 4; r++) { flip_sign(flip + r * fb, out, padded_dim); fht_scalar(out, trunc_dim); rescale_scalar(out, trunc_dim, fac); }
        return; }
    const size_t start = padded_dim - trunc_dim;
    flip_sign(flip, out, padded_dim);          fht_scalar(out, trunc_dim);         rescale_scalar(out, trunc_dim, fac);         kacs_walk(out, padded_dim);
    flip_sign(flip + fb, out, padded_dim);     fht_scalar(out + start, trunc_dim); rescale_scalar(out + start, trunc_dim, fac); kacs_walk(out, padded_dim);
    flip_sign(flip + 2 * fb, out, padded_dim); fht_scalar(out, trunc_dim);         rescale_scalar(out, trunc_dim, fac);         kacs_walk(out, padded_dim);
    flip_sign(flip + 3 * fb, out, padded_dim); fht_scalar(out + start, trunc_dim); rescale_scalar(out + start, trunc_dim, fac); kacs_walk(out, padded_dim);
    rescale_scalar(out, padded_dim, 0.25F);
}
double best_rescale_factor(const float* m, size_t dim, int max_code, double s, double e) { return best_rescale_factor_generic(m, dim, max_code, s, e); }
[[noreturn]] static void index_time_only(const char* what) { throw std::runtime_error(std::string("fair build searches only; index-time kernel not available: ") + what); }
void packing_2bit_excode(const uint8_t*, uint8_t*, size_t) { index_time_only("packing_2bit_excode"); }
void packing_3bit_excode(const uint8_t*, uint8_t*, size_t) { index_time_only("packing_3bit_excode"); }
void packing_4bit_excode(const uint8_t*, uint8_t*, size_t) { index_time_only("packing_4bit_excode"); }
void packing_5bit_excode(const uint8_t*, uint8_t*, size_t) { index_time_only("packing_5bit_excode"); }
void packing_6bit_excode(const uint8_t*, uint8_t*, size_t) { index_time_only("packing_6bit_excode"); }
void packing_7bit_excode(const uint8_t*, uint8_t*, size_t) { index_time_only("packing_7bit_excode"); }
}

namespace rabitqlib {
static float ip_fxu0(const float*, const uint8_t*, size_t) { return 0.0F; }
static float ip_fx_unsupported(const float*, const uint8_t*, size_t) { throw std::runtime_error("fair build: ex-code inner product implemented for 6 and 8 extra bits only"); }
static float ip64_fxu6_scalar(const float* __restrict__ q, const uint8_t* __restrict__ c, size_t dim) {
    float s = 0.0F;
    for (size_t i = 0; i < dim; i += 64) {
        const uint8_t* b1 = c; const uint8_t* b2 = c + 16; const uint8_t* b3 = c + 32;
        for (size_t t = 0; t < 16; t++) {
            s += q[i + t] * static_cast<float>(b1[t] & 63) + q[i + 16 + t] * static_cast<float>(b2[t] & 63) + q[i + 32 + t] * static_cast<float>(b3[t] & 63)
               + q[i + 48 + t] * static_cast<float>((b1[t] >> 6) | ((b2[t] >> 6) << 2) | ((b3[t] >> 6) << 4)); }
        c += 48; }
    return s; }
static float ip16_fxu8_scalar(const float* __restrict__ q, const uint8_t* __restrict__ c, size_t dim) {
    float s = 0.0F; for (size_t i = 0; i < dim; i++) s += q[i] * static_cast<float>(c[i]); return s; }
ex_ipfunc select_excode_ipfunc(size_t ex_bits) {
    if (ex_bits > 8) throw std::invalid_argument("Bad IP function for IVF");
    if (ex_bits == 0) return ip_fxu0; if (ex_bits == 6) return ip64_fxu6_scalar; if (ex_bits == 8) return ip16_fxu8_scalar;
    return ip_fx_unsupported; }
void new_transpose_bin_512(const uint8_t* q, uint64_t* tq, size_t padded_dim, size_t b_query) {
    for (size_t i = 0; i < padded_dim;) {
        const size_t block = std::min<size_t>(512, padded_dim - i), nch = block / 64;
        for (size_t k = 0; k < nch; k++) for (size_t j = 0; j < b_query; j++) {
            const unsigned bit_idx = static_cast<unsigned>(b_query - 1 - j); uint64_t m = 0;
            for (size_t c = 0; c < 64; c++) if ((q[i + k * 64 + c] >> bit_idx) & 1U) m |= (uint64_t{1} << c);
            tq[(b_query - j - 1) * nch + k] = reverse_bits_u64(m); }
        i += block; tq += nch * b_query; } }
void new_transpose_bin(const uint16_t*, uint64_t*, size_t, size_t) { throw std::runtime_error("fair build: new_transpose_bin (IVF path) not available"); }
float mask_ip_x0_q(const float* query, const uint64_t* data, size_t padded_dim) {
    float s = 0.0F; const size_t nb = padded_dim / 64;
    for (size_t b = 0; b < nb; b++) { uint64_t w = data[b]; const float* qb = query + b * 64;
        while (w) { const int hb = 63 - __builtin_clzll(w); s += qb[63 - hb]; w &= ~(uint64_t{1} << hb); } }
    return s; }
float mask_ip_x0_q(const float* query, const uint8_t* data, size_t padded_dim) {
    const size_t nb = padded_dim / 64; float s = 0.0F;
    for (size_t b = 0; b < nb; b++) { uint64_t w; std::memcpy(&w, data + b * 8, 8); const float* qb = query + b * 64;
        while (w) { const int hb = 63 - __builtin_clzll(w); s += qb[63 - hb]; w &= ~(uint64_t{1} << hb); } }
    return s; }
float warmup_ip_x0_q_512(const uint64_t* data, const uint64_t* query, float delta, float vl, size_t padded_dim, size_t b_query) {
    if (b_query > 8) throw std::invalid_argument("warmup_ip_x0_q_512 requires at most 8 query bits");
    uint64_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; uint64_t ppc = 0; size_t i = 0;
    for (; i + 512 <= padded_dim; i += 512) {
        for (size_t w = 0; w < 8; w++) ppc += static_cast<uint64_t>(__builtin_popcountll(data[w]));
        for (size_t j = 0; j < b_query; j++) { for (size_t w = 0; w < 8; w++) acc[j] += static_cast<uint64_t>(__builtin_popcountll(data[w] & query[w])); query += 8; }
        data += 8; }
    const size_t nch = (padded_dim - i) / 64;
    if (nch) {
        for (size_t w = 0; w < nch; w++) ppc += static_cast<uint64_t>(__builtin_popcountll(data[w]));
        for (size_t j = 0; j < b_query; j++) { for (size_t w = 0; w < nch; w++) acc[j] += static_cast<uint64_t>(__builtin_popcountll(data[w] & query[w])); query += nch; } }
    uint64_t ip = 0; for (size_t j = 0; j < b_query; j++) ip += acc[j] << j;
    return (delta * static_cast<float>(ip)) + (vl * static_cast<float>(ppc)); }
float warmup_ip_x0_q_512(const uint8_t* data, const uint64_t* query, float delta, float vl, size_t padded_dim, size_t b_query) {
    return warmup_ip_x0_q_512(reinterpret_cast<const uint64_t*>(data), query, delta, vl, padded_dim, b_query); }
}

namespace rabitqlib::hnsw::detail {
struct HnswFairKernel {
    static inline float warmup_ip_x0_q_512(const uint64_t* data, const uint64_t* query, float delta, float vl, size_t padded_dim, size_t b_query) {
        return rabitqlib::warmup_ip_x0_q_512(data, query, delta, vl, padded_dim, b_query); }
    static inline float mask_ip_x0_q(const float* query, const uint64_t* data, size_t padded_dim) { return rabitqlib::mask_ip_x0_q(query, data, padded_dim); }
};
std::priority_queue<std::pair<float, PID>> search_knn_generic(HierarchicalNSW& index, const float* rotated_query, size_t topk) {
    return index.search_knn_direct<HnswFairKernel>(rotated_query, topk); }
std::priority_queue<std::pair<float, PID>> search_knn(HierarchicalNSW& index, const float* query, size_t topk) { return search_knn_generic(index, query, topk); }
}

namespace rabitqlib::fastscan {
void accumulate(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ lp_table, int32_t* __restrict__ result, size_t dim) {
    int32_t acc[kBatchSize] = {0};
    const size_t cols = dim / 8;
    for (size_t i = 0; i < cols; ++i) {
        const uint8_t* blk = codes + i * 32; const uint8_t* lut0 = lp_table + (2 * i) * 16; const uint8_t* lut1 = lut0 + 16;
        for (size_t j = 0; j < 16; ++j) {
            const uint8_t b0 = blk[j], b1 = blk[j + 16]; const int v = kPerm0[j];
            acc[v]      += lut0[b0 & 0x0F] + lut1[b1 & 0x0F];
            acc[v + 16] += lut0[b0 >> 4]   + lut1[b1 >> 4];
        }
    }
    for (size_t v = 0; v < kBatchSize; ++v) result[v] = acc[v];
}
void accumulate_hacc(const uint8_t*, const uint8_t*, int32_t*, size_t) { throw std::runtime_error("fair build: FastScan accumulate_hacc (IVF/QG path) not available"); }
}

#include "rabitqlib/simd/estimator_dispatch.hpp"
namespace rabitqlib::simd {
void split_batch_estdist(const char* batch_data, const SplitBatchQuery<float>& q_obj, size_t padded_dim, float* est_distance, float* low_distance, float* ip_x0_qr, bool use_hacc) {
    split_batch_estdist_generic(batch_data, q_obj, padded_dim, est_distance, low_distance, ip_x0_qr, use_hacc);
}
}

#include "rabitqlib/simd/matrix_dispatch.hpp"
#include "rabitqlib/simd/fastscan_dispatch.hpp"
namespace rabitqlib::simd {
void matrix_product(const float* a, const float* b, float* c, size_t m, size_t n, size_t k) { matrix_product_generic(a, b, c, m, n, k); }
void matrix_product_transposed(const float* a, const float* b, float* c, size_t m, size_t n, size_t k) { matrix_product_transposed_generic(a, b, c, m, n, k); }
}
namespace rabitqlib::fastscan {
template <>
void pack_lut<float>(size_t dim, const float* __restrict__ query, float* __restrict__ lut) { rabitqlib::fastscan::simd::pack_lut_generic(dim, query, lut); }
void transfer_lut_hacc(const uint16_t*, size_t, uint8_t*) { throw std::runtime_error("fair build: high-accuracy FastScan LUT transfer not available (use 1-bit codes + raw reranking)"); }
}
