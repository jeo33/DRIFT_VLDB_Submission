#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "rabitqlib/defines.hpp"
#include "rabitqlib/fastscan/fastscan.hpp"
#include "rabitqlib/index/query.hpp"
#include "rabitqlib/quantization/data_layout.hpp"
#include "rabitqlib/simd/estimator_dispatch.hpp"
#include "rabitqlib/utils/space.hpp"
#include "rabitqlib/utils/warmup_space.hpp"

namespace rabitqlib {
inline void split_batch_estdist(
    const char* batch_data,
    const SplitBatchQuery<float>& q_obj,
    size_t padded_dim,
    float* est_distance,
    float* low_distance,
    float* ip_x0_qr,
    bool use_hacc
) {
    simd::split_batch_estdist(
        batch_data, q_obj, padded_dim, est_distance, low_distance, ip_x0_qr, use_hacc
    );
}

template <class Query>
inline float split_distance_boosting(
    const char* ex_data,
    float (*ip_func_)(const float*, const uint8_t*, size_t),
    const Query& q_obj,
    size_t padded_dim,
    size_t ex_bits,
    float ip_x0_qr
) {
    ConstExDataMap<float> cur_ex(ex_data, padded_dim, ex_bits);

    float ex_dist =
        cur_ex.f_add_ex() + q_obj.g_add() +
        (cur_ex.f_rescale_ex() *
         (static_cast<float>(1 << ex_bits) * ip_x0_qr +
          ip_func_(q_obj.rotated_query(), cur_ex.ex_code(), padded_dim) + q_obj.kbxsumq()));

    return ex_dist;
}

template <class Kernel, class Query>
inline void split_single_fulldist_direct(
    const char* bin_data,
    const char* ex_data,
    float (*ip_func_)(const float*, const uint8_t*, size_t),
    const Query& q_obj,
    size_t padded_dim,
    size_t ex_bits,
    float& est_dist,
    float& low_dist,
    float& ip_x0_qr,
    float g_add,
    float g_error
) {
    ConstBinDataMap<float> cur_bin(bin_data, padded_dim);
    ConstExDataMap<float> cur_ex(ex_data, padded_dim, ex_bits);

    ip_x0_qr = Kernel::mask_ip_x0_q(
        q_obj.rotated_query(),
        reinterpret_cast<const uint64_t*>(cur_bin.bin_code()),
        padded_dim
    );

    est_dist =
        cur_ex.f_add_ex() + g_add +
        (cur_ex.f_rescale_ex() *
         (static_cast<float>(1 << ex_bits) * ip_x0_qr +
          ip_func_(q_obj.rotated_query(), cur_ex.ex_code(), padded_dim) + q_obj.kbxsumq()));

    low_dist = est_dist - (cur_bin.f_error() * g_error / static_cast<float>(1 << ex_bits));
}

template <typename T, typename TA = int32_t>
inline void qg_batch_estdist(
    const char* batch_data, const BatchQuery<T>& q_obj, size_t padded_dim, T* est_distance
) {
    static_assert(std::is_same_v<TA, int32_t>, "FastScan accumulation requires int32_t");
    if constexpr (std::is_same_v<T, float>) {
        simd::qg_batch_estdist(batch_data, q_obj, padded_dim, est_distance);
        return;
    }

    ConstQGBatchDataMap<T> cur_batch(batch_data, padded_dim);
    std::array<TA, fastscan::kBatchSize> accu_res{};
    fastscan::accumulate(cur_batch.bin_code(), q_obj.lut(), accu_res.data(), padded_dim);
    ConstRowMajorArrayMap<TA> ip_arr(accu_res.data(), 1, fastscan::kBatchSize);
    std::array<T, fastscan::kBatchSize> f_add_values;
    std::array<T, fastscan::kBatchSize> f_rescale_values;
    cur_batch.f_add().copy_to(f_add_values.data(), f_add_values.size());
    cur_batch.f_rescale().copy_to(f_rescale_values.data(), f_rescale_values.size());
    ConstRowMajorArrayMap<T> f_add_arr(f_add_values.data(), 1, fastscan::kBatchSize);
    ConstRowMajorArrayMap<T> f_rescale_arr(
        f_rescale_values.data(), 1, fastscan::kBatchSize
    );

    RowMajorArrayMap<T> est_dist_arr(est_distance, 1, fastscan::kBatchSize);

    est_dist_arr = f_add_arr + q_obj.g_add() +
                   (f_rescale_arr * (q_obj.delta() * (ip_arr.template cast<T>()) +
                                     q_obj.sum_vl_lut() + q_obj.k1xsumq()));
}

inline void split_single_fulldist(
    const char* bin_data,
    const char* ex_data,
    float (*ip_func_)(const float*, const uint8_t*, size_t),
    const SplitSingleQuery<float>& q_obj,
    size_t padded_dim,
    size_t ex_bits,
    float& est_dist,
    float& low_dist,
    float& ip_x0_qr,
    float g_add,
    float g_error
) {
    ConstBinDataMap<float> cur_bin(bin_data, padded_dim);
    ConstExDataMap<float> cur_ex(ex_data, padded_dim, ex_bits);

    ip_x0_qr = mask_ip_x0_q(q_obj.rotated_query(), cur_bin.bin_code(), padded_dim);

    est_dist =
        cur_ex.f_add_ex() + g_add +
        (cur_ex.f_rescale_ex() *
         (static_cast<float>(1 << ex_bits) * ip_x0_qr +
          ip_func_(q_obj.rotated_query(), cur_ex.ex_code(), padded_dim) + q_obj.kbxsumq()));

    low_dist = est_dist - (cur_bin.f_error() * g_error / static_cast<float>(1 << ex_bits));
}

inline void split_single_estdist(
    const char* bin_data,
    const SplitSingleQuery<float>& q_obj,
    size_t padded_dim,
    float& ip_x0_qr,
    float& est_dist,
    float& low_dist,
    float g_add = 0,
    float g_error = 0
) {
    ConstBinDataMap<float> cur_bin(bin_data, padded_dim);

    ip_x0_qr = warmup_ip_x0_q_512(
        cur_bin.bin_code(),
        q_obj.query_bin(),
        q_obj.delta(),
        q_obj.vl(),
        padded_dim,
        q_obj.num_bits()
    );

    est_dist =
        cur_bin.f_add() + g_add + (cur_bin.f_rescale() * (ip_x0_qr + q_obj.k1xsumq()));

    low_dist = est_dist - (cur_bin.f_error() * g_error);
};

template <class Kernel>
inline void split_single_estdist_direct(
    const char* bin_data,
    const SplitSingleQuery<float>& q_obj,
    size_t padded_dim,
    float& ip_x0_qr,
    float& est_dist,
    float& low_dist,
    float g_add = 0,
    float g_error = 0
) {
    ConstBinDataMap<float> cur_bin(bin_data, padded_dim);

    ip_x0_qr = Kernel::warmup_ip_x0_q_512(
        reinterpret_cast<const uint64_t*>(cur_bin.bin_code()),
        q_obj.query_bin(),
        q_obj.delta(),
        q_obj.vl(),
        padded_dim,
        q_obj.num_bits()
    );

    est_dist =
        cur_bin.f_add() + g_add + (cur_bin.f_rescale() * (ip_x0_qr + q_obj.k1xsumq()));

    low_dist = est_dist - (cur_bin.f_error() * g_error);
};

inline void xy_single_base_dist(
    const char* base_data,
    float (*base_ip_func)(const float*, const uint8_t*, size_t),
    const SplitSingleQuery<float>& q_obj,
    size_t padded_dim,
    size_t base_bits,
    float& ip_base,
    float& est_dist,
    float& low_dist,
    float g_add = 0,
    float g_error = 0
) {
    ConstBaseDataMap<float> cur_base(base_data, padded_dim, base_bits);

    ip_base = base_ip_func(q_obj.rotated_query(), cur_base.base_code(), padded_dim);

    est_dist =
        cur_base.f_add() + g_add + (cur_base.f_rescale() * (ip_base + q_obj.kbase_sumq()));

    low_dist = est_dist - (cur_base.f_error() * g_error);
}

inline void xy_single_full_dist(
    const char* base_data,
    const char* ex_data,
    float (*base_ip_func)(const float*, const uint8_t*, size_t),
    float (*ex_ip_func)(const float*, const uint8_t*, size_t),
    const SplitSingleQuery<float>& q_obj,
    size_t padded_dim,
    size_t base_bits,
    size_t ex_bits,
    float& est_dist,
    float& low_dist,
    float& ip_base,
    float g_add = 0,
    float g_error = 0
) {
    ConstBaseDataMap<float> cur_base(base_data, padded_dim, base_bits);
    ip_base = base_ip_func(q_obj.rotated_query(), cur_base.base_code(), padded_dim);

    if (ex_bits == 0) {
        est_dist = cur_base.f_add() + g_add +
                   (cur_base.f_rescale() * (ip_base + q_obj.kbase_sumq()));
        low_dist = est_dist - (cur_base.f_error() * g_error);
        return;
    }

    ConstExDataMap<float> cur_ex(ex_data, padded_dim, ex_bits);

    float ip = (static_cast<float>(1 << ex_bits) * ip_base) +
               ex_ip_func(q_obj.rotated_query(), cur_ex.ex_code(), padded_dim);

    est_dist = cur_ex.f_add_ex() + g_add + (cur_ex.f_rescale_ex() * (ip + q_obj.kbxsumq()));

    low_dist = est_dist - (cur_base.f_error() * g_error / static_cast<float>(1 << ex_bits));
}

}
