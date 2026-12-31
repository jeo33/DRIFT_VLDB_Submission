#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "rabitqlib/defines.hpp"
#include "rabitqlib/fastscan/fastscan.hpp"
#include "rabitqlib/quantization/data_layout.hpp"
#include "rabitqlib/quantization/pack_excode.hpp"
#include "rabitqlib/simd/quantization_dispatch.hpp"
#include "rabitqlib/utils/space.hpp"

namespace rabitqlib::quant::rabitq_impl {

constexpr float kConstEpsilon = 1.9;

namespace one_bit {

template <typename T>
inline RowMajorArray<T> one_bit_code(
    const T* data, const T* centroid, size_t dim, int* binary_code
) {
    ConstRowMajorArrayMap<T> data_arr(data, 1, dim);
    ConstRowMajorArrayMap<T> cent_arr(centroid, 1, dim);

    RowMajorArray<T> residual_arr = data_arr - cent_arr;

    RowMajorArrayMap<int> x_u(binary_code, 1, static_cast<long>(dim));
    x_u = (residual_arr > 0).template cast<int>();

    return residual_arr;
}

template <typename T>
inline void one_bit_code_with_factor(
    const T* data,
    const T* centroid,
    size_t dim,
    int* binary_code,
    T& f_add,
    T& f_rescale,
    T& f_error,
    MetricType metric_type = METRIC_L2
) {
    thread_local RowMajorArray<T> residual_arr;
    thread_local RowMajorArray<T> xu_cb;
    ConstRowMajorArrayMap<T> data_arr(data, 1, dim);
    ConstRowMajorArrayMap<T> cent_arr(centroid, 1, dim);
    residual_arr = data_arr - cent_arr;
    RowMajorArrayMap<int> x_u(binary_code, 1, static_cast<long>(dim));
    x_u = (residual_arr > 0).template cast<int>();

    float cb = -((1 << 1) - 1) / 2.F;
    xu_cb = x_u.template cast<T>() + cb;

    T l2_sqr = l2norm_sqr<T>(residual_arr.data(), dim);
    T l2_norm = std::sqrt(l2_sqr);

    if (l2_sqr == 0) {
        if (metric_type == METRIC_L2) {
            f_add = 0;
        } else if (metric_type == METRIC_IP) {
            f_add = 1;
        } else {
            throw std::invalid_argument("Unsupported metric type in quantization");
        }
        f_rescale = 0;
        f_error = 0;
        return;
    }

    T ip_resi_xucb = dot_product<T>(residual_arr.data(), xu_cb.data(), dim);
    T ip_cent_xucb = dot_product<T>(centroid, xu_cb.data(), dim);

    assert(ip_resi_xucb > 0);

    const T normalized_error =
        (((l2_sqr * l2norm_sqr<T>(xu_cb.data(), dim)) / (ip_resi_xucb * ip_resi_xucb)) - 1
        ) /
        (dim - 1);
    T tmp_error = l2_norm * kConstEpsilon * std::sqrt(std::max(normalized_error, T{0}));

    if (metric_type == METRIC_L2) {
        f_add = l2_sqr + (2 * l2_sqr * ip_cent_xucb / ip_resi_xucb);
        f_rescale = -2 * l2_sqr / ip_resi_xucb;
        f_error = 2 * tmp_error;
    } else if (metric_type == METRIC_IP) {
        f_add = 1 - dot_product<T>(residual_arr.data(), centroid, dim) +
                (l2_sqr * ip_cent_xucb / ip_resi_xucb);
        f_rescale = -l2_sqr / ip_resi_xucb;
        f_error = 1 * tmp_error;
    } else {
        throw std::invalid_argument("Unsupported metric type in quantization");
    }
}

template <typename T, typename TC>
inline void one_bit_compact_code_to_bytes(
    const T* data,
    const T* centroid,
    size_t padded_dim,
    uint8_t* compact_code,
    T& f_add,
    T& f_recale,
    T& f_error,
    MetricType metric_type = METRIC_L2
) {
    thread_local std::vector<int> binary_code;
    binary_code.resize(padded_dim);

    one_bit_code_with_factor(
        data,
        centroid,
        padded_dim,
        binary_code.data(),
        f_add,
        f_recale,
        f_error,
        metric_type
    );

    pack_binary_to_bytes<TC>(binary_code.data(), compact_code, padded_dim);
}

template <typename T, typename TC>
inline void one_bit_compact_code(
    const T* data,
    const T* centroid,
    size_t padded_dim,
    TC* compact_code,
    T& f_add,
    T& f_recale,
    T& f_error,
    MetricType metric_type = METRIC_L2
) {
    one_bit_compact_code_to_bytes<T, TC>(
        data,
        centroid,
        padded_dim,
        reinterpret_cast<uint8_t*>(compact_code),
        f_add,
        f_recale,
        f_error,
        metric_type
    );
}

template <
    typename T,
    typename TC,
    bool Parallel = false,
    typename FAdd,
    typename FRescale,
    typename FError>
inline void one_bit_compact_codes(
    const T* data,
    const T* centroid,
    size_t num,
    size_t padded_dim,
    TC* compact_code,
    FAdd f_add,
    FRescale f_rescale,
    FError f_error,
    MetricType metric_type = METRIC_L2
) {
    constexpr size_t kTypeBits = sizeof(TC) * 8;

#pragma omp parallel for if (Parallel)
    for (std::ptrdiff_t index = 0; index < static_cast<std::ptrdiff_t>(num); ++index) {
        const size_t i = static_cast<size_t>(index);
        T add;
        T rescale;
        T error;
        one_bit_compact_code(
            data + (padded_dim * i),
            centroid,
            padded_dim,
            compact_code + (padded_dim / kTypeBits * i),
            add,
            rescale,
            error,
            metric_type
        );
        f_add[i] = add;
        f_rescale[i] = rescale;
        f_error[i] = error;
    }
}

template <
    typename T,
    bool Parallel = false,
    typename FAdd,
    typename FRescale,
    typename FError>
inline void one_bit_batch_code(
    const T* data,
    const T* centroid,
    size_t num,
    size_t padded_dim,
    uint8_t* packed_code,
    FAdd f_add,
    FRescale f_recale,
    FError f_error,
    MetricType metric_type = METRIC_L2
) {
    std::vector<uint8_t> compact_codes(num * padded_dim / 8);

    one_bit_compact_codes<T, uint8_t, Parallel>(
        data,
        centroid,
        num,
        padded_dim,
        compact_codes.data(),
        f_add,
        f_recale,
        f_error,
        metric_type
    );
    fastscan::pack_codes(padded_dim, compact_codes.data(), num, packed_code);
}

}

namespace ex_bits {

constexpr std::array<float, 9> kTightStart = {
    0,
    0.15,
    0.20,
    0.52,
    0.59,
    0.71,
    0.75,
    0.77,
    0.81,
};

inline int quantized_level_at_scale(double magnitude, double t, int max_code) {
    if (magnitude == 0)
        return 0;
    int code = static_cast<int>(std::min(t * magnitude, static_cast<double>(max_code)));
    if (code < max_code && (code + 1.0) / magnitude <= t)
        ++code;
    else if (code > 0 && static_cast<double>(code) / magnitude > t)
        --code;
    return code;
}

template <typename T>
inline double best_rescale_factor(const T* o_abs, size_t dim, size_t ex_bits) {
    if (ex_bits >= kTightStart.size()) {
        throw std::invalid_argument("ex_bits exceeds the supported search table");
    }
    if (dim == 0)
        return 0;
    const double max_o = static_cast<double>(*std::max_element(o_abs, o_abs + dim));
    if (max_o == 0)
        return 0;

    const int max_code = (1 << ex_bits) - 1;
    const double t_end = static_cast<double>(max_code + 10) / max_o;
    const double t_start = t_end * kTightStart[ex_bits];

    if constexpr (std::is_same_v<T, float>) {
        const double t = simd::best_rescale_factor(o_abs, dim, max_code, t_start, t_end);
        if (t >= 0)
            return t;
    }

    using Event = std::pair<double, size_t>;
    std::vector<Event> next_t;
    next_t.reserve(dim);
    std::vector<int> cur_o_bar(dim);
    double sqr_denominator = static_cast<double>(dim) * 0.25;
    double numerator = 0;

    for (size_t i = 0; i < dim; ++i) {
        const double magnitude = static_cast<double>(o_abs[i]);
        const int cur = quantized_level_at_scale(magnitude, t_start, max_code);
        cur_o_bar[i] = cur;
        sqr_denominator += (cur * cur) + cur;
        numerator += (cur + 0.5) * magnitude;
        if (magnitude > 0 && cur < max_code) {
            const double next = static_cast<double>(cur + 1) / magnitude;
            if (next < t_end)
                next_t.emplace_back(next, i);
        }
    }
    std::make_heap(next_t.begin(), next_t.end(), std::greater<Event>{});

    double max_ip = numerator / std::sqrt(sqr_denominator);
    double best_t = t_start;

    while (!next_t.empty()) {
        const double cur_t = next_t.front().first;
        do {
            const size_t i = next_t.front().second;
            ++cur_o_bar[i];
            sqr_denominator += 2.0 * cur_o_bar[i];
            const double magnitude = static_cast<double>(o_abs[i]);
            numerator += magnitude;

            Event next{t_end, i};
            if (cur_o_bar[i] < max_code)
                next.first = static_cast<double>(cur_o_bar[i] + 1) / magnitude;
            if (next.first >= t_end) {
                next = next_t.back();
                next_t.pop_back();
            }
            if (!next_t.empty()) {
                size_t parent = 0;
                size_t child = 1;
                while (child < next_t.size()) {
                    if (child + 1 < next_t.size() && next_t[child + 1] < next_t[child])
                        ++child;
                    if (!(next_t[child] < next))
                        break;
                    next_t[parent] = next_t[child];
                    parent = child;
                    child = 2 * parent + 1;
                }
                next_t[parent] = next;
            }
        } while (!next_t.empty() && next_t.front().first == cur_t);

        const double cur_ip = numerator / std::sqrt(sqr_denominator);
        if (cur_ip > max_ip) {
            max_ip = cur_ip;
            best_t = cur_t;
        }
    }
    return best_t;
}

template <typename T, typename TP>
inline T quantize_ex(const T* o_abs, TP* code, size_t dim, size_t ex_bits) {
    const double t = best_rescale_factor<T>(o_abs, dim, ex_bits);
    const int max_code = (1 << ex_bits) - 1;
    double ipnorm = 0;
    for (size_t i = 0; i < dim; ++i) {
        const double magnitude = static_cast<double>(o_abs[i]);
        const int value = quantized_level_at_scale(magnitude, t, max_code);
        code[i] = static_cast<TP>(value);
        ipnorm += (value + 0.5) * magnitude;
    }
    if (ipnorm == 0)
        return static_cast<T>(1);
    const T ipnorm_inv = static_cast<T>(1.0 / ipnorm);
    return std::isnormal(ipnorm_inv) ? ipnorm_inv : static_cast<T>(1);
}

inline double get_const_scaling_factors(size_t dim, size_t ex_bits) {
    constexpr long kConstNum = 100;

    RowMajorArray<double> rand = random_gaussian_matrix<double>(kConstNum, dim, 42);

    rand = rand.rowwise().normalized().abs();

    double sum = 0;
    for (long j = 0; j < kConstNum; ++j) {
        sum += best_rescale_factor(&rand(j, 0), dim, ex_bits);
    }

    double t_const = sum / kConstNum;

    return t_const;
}

template <typename T, typename TP>
T faster_quantize_ex(const T* o_abs, TP* code, size_t dim, size_t ex_bits, double t_const) {
    constexpr double kEps = 1e-5;
    double ipnorm = 0;

    std::vector<int> tmp_code(dim);
    for (size_t i = 0; i < dim; i++) {
        tmp_code[i] = static_cast<int>((t_const * o_abs[i]) + kEps);
        if (tmp_code[i] >= (1 << ex_bits)) {
            tmp_code[i] = (1 << ex_bits) - 1;
        }
        code[i] = static_cast<TP>(tmp_code[i]);

        ipnorm += (tmp_code[i] + 0.5) * o_abs[i];
    }

    T ipnorm_inv = static_cast<double>(1 / ipnorm);
    if (!std::isnormal(ipnorm_inv)) {
        ipnorm_inv = 1.F;
    }

    return ipnorm_inv;
}

template <typename T, typename TP>
inline T ex_bits_code(
    const T* residual, size_t dim, size_t ex_bits, TP* ex_code, double t_const = -1
) {
    ConstRowMajorArrayMap<T> res_arr(residual, 1, dim);

    T ipnorm_inv = 1;
    const T residual_norm = std::sqrt(l2norm_sqr<T>(residual, dim));
    if (residual_norm == 0) {
        std::fill(ex_code, ex_code + dim, static_cast<TP>(0));
    } else {
        RowMajorArray<T> abs_res = res_arr.abs() / residual_norm;
        if (t_const > 0) {
            ipnorm_inv = faster_quantize_ex(abs_res.data(), ex_code, dim, ex_bits, t_const);
        } else {
            ipnorm_inv = quantize_ex(abs_res.data(), ex_code, dim, ex_bits);
        }
    }

    int32_t mask = (1 << ex_bits) - 1;
    for (size_t j = 0; j < dim; ++j) {
        if (res_arr.data()[j] <= 0) {
            TP tmp = ex_code[j];
            ex_code[j] = (~tmp) & mask;
        }
    }

    return ipnorm_inv;
}

template <typename T, typename TP>
inline void ex_bits_code_with_factor(
    const T* data,
    const T* centroid,
    size_t dim,
    size_t ex_bits,
    TP* ex_code,
    T& f_add_ex,
    T& f_rescale_ex,
    T& f_error_ex,
    MetricType metric_type = METRIC_L2,
    double t_const = -1
) {
    ConstRowMajorArrayMap<T> data_arr(data, 1, dim);
    ConstRowMajorArrayMap<T> cent_arr(centroid, 1, dim);

    RowMajorArray<T> residual_arr = data_arr - cent_arr;

    const T l2_sqr = l2norm_sqr(residual_arr.data(), dim);
    if (l2_sqr == 0) {
        std::fill(ex_code, ex_code + dim, static_cast<TP>(0));
        if (metric_type == METRIC_L2) {
            f_add_ex = 0;
        } else if (metric_type == METRIC_IP) {
            f_add_ex = 1;
        } else {
            throw std::invalid_argument("Unsupported metric for ex_bits_code()");
        }
        f_rescale_ex = 0;
        f_error_ex = 0;
        return;
    }

    T ipnorm_inv = ex_bits_code<T, TP>(residual_arr.data(), dim, ex_bits, ex_code, t_const);

    RowMajorArray<int> total_code =
        RowMajorArrayMap<TP>(ex_code, 1, dim).template cast<int>();
    for (size_t i = 0; i < dim; ++i) {
        total_code(0, static_cast<long>(i)) += static_cast<int>(residual_arr.data()[i] > 0)
                                               << ex_bits;
    }

    float cb = -(static_cast<float>(1 << ex_bits) - 0.5F);
    RowMajorArray<T> xu_cb = total_code.template cast<T>() + cb;

    T l2_norm = std::sqrt(l2_sqr);

    T ip_resi_xucb = dot_product<T>(residual_arr.data(), xu_cb.data(), dim);
    T ip_cent_xucb = dot_product<T>(centroid, xu_cb.data(), dim);

    assert(ip_resi_xucb > 0);

    const T normalized_error =
        (((l2_sqr * l2norm_sqr<T>(xu_cb.data(), dim)) / (ip_resi_xucb * ip_resi_xucb)) - 1
        ) /
        (dim - 1);
    T tmp_error = l2_norm * kConstEpsilon * std::sqrt(std::max(normalized_error, T{0}));

    if (metric_type == METRIC_L2) {
        f_add_ex = l2_sqr + (2 * l2_sqr * ip_cent_xucb / ip_resi_xucb);
        f_rescale_ex = ipnorm_inv * -2 * l2_norm;
        f_error_ex = 2 * tmp_error;
    } else if (metric_type == METRIC_IP) {
        f_add_ex = 1 - dot_product<T>(residual_arr.data(), centroid, dim) +
                   (l2_sqr * ip_cent_xucb / ip_resi_xucb);
        f_rescale_ex = ipnorm_inv * -l2_norm;
        f_error_ex = 1 * tmp_error;
    } else {
        throw std::invalid_argument("Unsupported metric for ex_bits_code()");
    }
}

template <typename T, typename TP>
inline void ex_bits_compact_code(
    const T* data,
    const T* centroid,
    size_t padded_dim,
    size_t ex_bits,
    TP* compact_code,
    T& f_add_ex,
    T& f_rescale_ex,
    T& f_error_ex,
    MetricType metric_type = METRIC_L2,
    double t_const = -1
) {
    std::vector<uint8_t> ex_code(padded_dim);

    ex_bits_code_with_factor(
        data,
        centroid,
        padded_dim,
        ex_bits,
        ex_code.data(),
        f_add_ex,
        f_rescale_ex,
        f_error_ex,
        metric_type,
        t_const
    );

    packing_rabitqplus_code(ex_code.data(), compact_code, padded_dim, ex_bits);
}
}

namespace total_bits {

template <typename T, typename TP>
inline void combined_code(
    const T* residual, size_t dim, size_t total_bits, TP* total_code, double t_const = -1
) {
    const size_t ex_bits = total_bits - 1;

    ConstRowMajorArrayMap<T> res_arr(residual, 1, static_cast<long>(dim));
    RowMajorArrayMap<TP> code_arr(total_code, 1, static_cast<long>(dim));

    if (ex_bits > 0) {
        ex_bits::ex_bits_code<T, TP>(residual, dim, ex_bits, total_code, t_const);
    } else {
        code_arr.setZero();
    }

    code_arr += (res_arr > 0).template cast<TP>() * static_cast<TP>(1 << ex_bits);
}

template <typename T, typename TP>
static inline void rabitq_scalar_impl(
    const T* data,
    const T* centroid,
    size_t dim,
    size_t total_bits,
    TP* total_code,
    T& delta,
    T& vl,
    double t_const = -1,
    ScalarQuantizerType scalar_quantizer_type = ScalarQuantizerType::RECONSTRUCTION
) {
    size_t ex_bits = total_bits - 1;

    ConstRowMajorArrayMap<T> data_arr(data, 1, static_cast<long>(dim));
    ConstRowMajorArrayMap<T> cent_arr(centroid, 1, static_cast<long>(dim));
    RowMajorArray<T> residual_arr = data_arr - cent_arr;

    if (l2norm_sqr(residual_arr.data(), dim) == 0) {
        std::fill(total_code, total_code + dim, static_cast<TP>(0));
        delta = 0;
        vl = 0;
        return;
    }

    combined_code<T, TP>(residual_arr.data(), dim, total_bits, total_code, t_const);

    float cb = -(static_cast<float>(1 << ex_bits) - 0.5F);
    RowMajorArrayMap<TP> total_code_arr(total_code, 1, dim);
    RowMajorArray<T> u_cb = total_code_arr.template cast<T>() + cb;

    float norm_data = std::sqrt(l2norm_sqr(residual_arr.data(), dim));
    float norm_quan = std::sqrt(l2norm_sqr(u_cb.data(), dim));
    float cos_similarity =
        dot_product<T>(residual_arr.data(), u_cb.data(), dim) / (norm_data * norm_quan);

    if (scalar_quantizer_type == ScalarQuantizerType::RECONSTRUCTION) {
        delta = norm_data / norm_quan * cos_similarity;
    } else if (scalar_quantizer_type == ScalarQuantizerType::UNBIASED_ESTIMATION) {
        delta = norm_data / norm_quan / cos_similarity;
    } else if (scalar_quantizer_type == ScalarQuantizerType::PLAIN) {
        delta = norm_data / norm_quan;
    }

    vl = delta * cb;
}

template <typename T, typename TP>
static inline void rabitq_full_impl(
    const T* data,
    const T* centroid,
    size_t dim,
    size_t total_bits,
    TP* total_code,
    T& f_add,
    T& f_rescale,
    T& f_error,
    MetricType metric_type = METRIC_L2,
    double t_const = -1
) {
    std::vector<int> binary_code(dim);
    size_t ex_bits = total_bits - 1;

    rabitq_impl::one_bit::one_bit_code(data, centroid, dim, binary_code.data());

    if (ex_bits > 0) {
        ex_bits::ex_bits_code_with_factor<T, TP>(
            data,
            centroid,
            dim,
            ex_bits,
            total_code,
            f_add,
            f_rescale,
            f_error,
            metric_type,
            t_const
        );
    } else {
        one_bit::one_bit_code_with_factor(
            data, centroid, dim, binary_code.data(), f_add, f_rescale, f_error, metric_type
        );
    }

    for (size_t i = 0; i < dim; ++i) {
        const TP sign_code = static_cast<TP>(binary_code[i]) << ex_bits;
        total_code[i] = ex_bits > 0 ? total_code[i] + sign_code : sign_code;
    }
}
}

namespace xy_bits {

constexpr size_t kMaxCombinedBits = 9;

static_assert(
    ex_bits::kTightStart.size() >= kMaxCombinedBits,
    "kTightStart must cover magnitude widths up to kMaxCombinedBits - 1"
);

inline void validate_bit_size(size_t base_bits, size_t ex_bits) {
    if (base_bits < 1 || base_bits > 8) {
        throw std::invalid_argument("base_bits must be in [1, 8]");
    }
    if (ex_bits > 8) {
        throw std::invalid_argument("ex_bits must be in [0, 8]");
    }
    if (base_bits + ex_bits > kMaxCombinedBits) {
        throw std::invalid_argument("base_bits + ex_bits exceeds the supported limit");
    }
}

template <typename T>
inline void code_factors(
    const T* residual,
    const T* centroid,
    size_t dim,
    const int* code,
    float cb,
    T& f_add,
    T& f_rescale,
    T& f_error,
    MetricType metric_type = METRIC_L2
) {
    ConstRowMajorArrayMap<int> code_arr(code, 1, static_cast<long>(dim));
    RowMajorArray<T> xu_cb = code_arr.template cast<T>() + cb;

    T l2_sqr = l2norm_sqr<T>(residual, dim);

    if (l2_sqr == 0) {
        if (metric_type == METRIC_L2) {
            f_add = 0;
        } else if (metric_type == METRIC_IP) {
            f_add = 1;
        } else {
            throw std::invalid_argument("Unsupported metric type in code_factors()");
        }
        f_rescale = 0;
        f_error = 0;
        return;
    }

    T l2_norm = std::sqrt(l2_sqr);

    T ip_resi_xucb = dot_product<T>(residual, xu_cb.data(), dim);
    T ip_cent_xucb = dot_product<T>(centroid, xu_cb.data(), dim);

    assert(ip_resi_xucb > 0);

    const T normalized_error =
        (((l2_sqr * l2norm_sqr<T>(xu_cb.data(), dim)) / (ip_resi_xucb * ip_resi_xucb)) - 1
        ) /
        (dim - 1);
    T tmp_error = l2_norm * kConstEpsilon * std::sqrt(std::max(normalized_error, T{0}));

    if (metric_type == METRIC_L2) {
        f_add = l2_sqr + (2 * l2_sqr * ip_cent_xucb / ip_resi_xucb);
        f_rescale = -2 * l2_sqr / ip_resi_xucb;
        f_error = 2 * tmp_error;
    } else if (metric_type == METRIC_IP) {
        f_add = 1 - dot_product<T>(residual, centroid, dim) +
                (l2_sqr * ip_cent_xucb / ip_resi_xucb);
        f_rescale = -l2_sqr / ip_resi_xucb;
        f_error = 1 * tmp_error;
    } else {
        throw std::invalid_argument("Unsupported metric type in code_factors()");
    }
}

template <typename T>
inline void split_code_with_factor(
    const T* data,
    const T* centroid,
    size_t dim,
    size_t base_bits,
    size_t ex_bits,
    char* base_data,
    char* ex_data,
    MetricType metric_type = METRIC_L2,
    double t_const = -1
) {
    validate_bit_size(base_bits, ex_bits);

    ConstRowMajorArrayMap<T> data_arr(data, 1, static_cast<long>(dim));
    ConstRowMajorArrayMap<T> cent_arr(centroid, 1, static_cast<long>(dim));
    RowMajorArray<T> residual_arr = data_arr - cent_arr;
    const T* residual = residual_arr.data();

    const size_t total_bits = base_bits + ex_bits;
    std::vector<int> total_code(dim);
    total_bits::combined_code<T, int>(
        residual, dim, total_bits, total_code.data(), t_const
    );

    const auto ex_mask = (ex_bits > 0) ? static_cast<int>((1U << ex_bits) - 1) : 0;
    std::vector<int> base_code_int(dim);
    std::vector<uint8_t> ex_raw(ex_bits > 0 ? dim : 0, 0);
    for (size_t i = 0; i < dim; ++i) {
        base_code_int[i] = total_code[i] >> ex_bits;
        if (ex_bits > 0) {
            ex_raw[i] = static_cast<uint8_t>(total_code[i] & ex_mask);
        }
    }

    std::vector<uint8_t> base_raw(dim);
    for (size_t i = 0; i < dim; ++i) {
        base_raw[i] = static_cast<uint8_t>(base_code_int[i]);
    }

    BaseDataMap<T> base_map(base_data, dim, base_bits);
    T f_add_base;
    T f_rescale_base;
    T f_error_base;
    code_factors<T>(
        residual,
        centroid,
        dim,
        base_code_int.data(),
        -(static_cast<float>((1U << base_bits) - 1) / 2.F),
        f_add_base,
        f_rescale_base,
        f_error_base,
        metric_type
    );
    base_map.f_add() = f_add_base;
    base_map.f_rescale() = f_rescale_base;
    base_map.f_error() = f_error_base;
    ex_bits::packing_rabitqplus_code(base_raw.data(), base_map.base_code(), dim, base_bits);

    if (ex_bits == 0) {
        return;
    }

    ExDataMap<T> ex_map(ex_data, dim, ex_bits);
    T f_add_ex;
    T f_rescale_ex;
    T f_error_ex = 0;
    code_factors<T>(
        residual,
        centroid,
        dim,
        total_code.data(),
        -(static_cast<float>((1U << total_bits) - 1) / 2.F),
        f_add_ex,
        f_rescale_ex,
        f_error_ex,
        metric_type
    );
    ex_map.f_add_ex() = f_add_ex;
    ex_map.f_rescale_ex() = f_rescale_ex;

    ex_bits::packing_rabitqplus_code(ex_raw.data(), ex_map.ex_code(), dim, ex_bits);
}
}
}
