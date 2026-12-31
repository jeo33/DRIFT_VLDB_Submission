#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace rabitqlib::simd::detail {

struct RescaleScratch {
    std::vector<double> magnitudes;
    std::vector<double> reciprocals;
};

RescaleScratch& get_thread_local_rescale_scratch(size_t dim);

struct RescaleSearchState {
    double numerator;
    double squared_norm;
    double first;
    double next;
};

static inline int quantized_code_at_scale(double magnitude, double scale, int max_code) {
    if (magnitude == 0)
        return 0;
    int code = static_cast<int>(std::min(scale * magnitude, static_cast<double>(max_code)));
    if (code < max_code && (code + 1.0) / magnitude <= scale)
        ++code;
    else if (code > 0 && static_cast<double>(code) / magnitude > scale)
        --code;
    return code;
}

static inline double next_double_up(double value) {
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);
    if (value == 0)
        return std::numeric_limits<double>::denorm_min();
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += value > 0 ? uint64_t{1} : static_cast<uint64_t>(-1);
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

static inline double next_double_down(double value) {
    if (value == 0)
        return -std::numeric_limits<double>::denorm_min();
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += value > 0 ? static_cast<uint64_t>(-1) : uint64_t{1};
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

struct BoundedRescaleState {
    RescaleSearchState state{};
    double numerator_lower = 0;
    double numerator_upper = 0;
    double score_lower = 0;
    double score_upper = 0;
};

static inline double interval_squared_cosine_upper_bound(
    const BoundedRescaleState& left, const BoundedRescaleState& right
) {
    const double endpoints = std::max(left.score_upper, right.score_upper);
    if (left.state.next == right.state.first ||
        left.numerator_upper >= right.numerator_upper)
        return endpoints;

    const double lower_t = next_double_down(left.state.next);
    const double upper_t = next_double_up(right.state.first);
    const double delta_n_lower =
        next_double_down(right.numerator_upper - left.numerator_upper);
    const double delta_n_upper =
        next_double_up(right.numerator_upper - left.numerator_upper);
    const double delta_d_lower =
        next_double_down(right.state.squared_norm - left.state.squared_norm);
    const double delta_d_upper =
        next_double_up(right.state.squared_norm - left.state.squared_norm);

    const double intersection_n_lower =
        next_double_down(next_double_down(2 * upper_t * delta_n_lower) - delta_d_upper);
    const double intersection_n_upper =
        next_double_up(next_double_up(2 * upper_t * delta_n_upper) - delta_d_lower);
    const double intersection_d_lower = 2 * next_double_down(upper_t - lower_t);
    const double intersection_d_upper = 2 * next_double_up(upper_t - lower_t);
    if (intersection_d_lower <= 0) {
        return next_double_up(
            next_double_up(right.numerator_upper * right.numerator_upper) /
            left.state.squared_norm
        );
    }
    const double offset_lower = std::max(
        0.0,
        std::min(
            delta_n_lower,
            next_double_down(std::max(0.0, intersection_n_lower) / intersection_d_upper)
        )
    );
    const double offset_upper = std::max(
        0.0,
        std::min(
            delta_n_upper,
            next_double_up(std::max(0.0, intersection_n_upper) / intersection_d_lower)
        )
    );
    const double numerator = next_double_up(left.numerator_upper + offset_upper);
    const double left_denominator = next_double_down(
        left.state.squared_norm + next_double_down(2 * lower_t * offset_lower)
    );
    const double right_denominator = next_double_down(
        right.state.squared_norm -
        next_double_up(2 * upper_t * next_double_up(delta_n_upper - offset_lower))
    );
    const double denominator =
        std::max({left.state.squared_norm, left_denominator, right_denominator});
    return std::max(
        endpoints, next_double_up(next_double_up(numerator * numerator) / denominator)
    );
}

template <typename Evaluator>
static bool try_find_best_scale_by_interval_search(
    const float* input,
    size_t dim,
    int max_code,
    double t_start,
    double t_end,
    Evaluator evaluator,
    double& best_t
) {
    if (dim == 0 || max_code == 0) {
        best_t = t_start;
        return true;
    }
    const uint64_t largest_odd = static_cast<uint64_t>(2 * max_code + 1);
    if (dim > (uint64_t{1} << 53) / (largest_odd * largest_odd))
        return false;

    auto& scratch = get_thread_local_rescale_scratch(dim);
    auto& magnitudes = scratch.magnitudes;
    auto& reciprocals = scratch.reciprocals;
    for (size_t i = 0; i < dim; ++i) {
        magnitudes[i] = static_cast<double>(input[i]);
        reciprocals[i] = input[i] > 0 ? 1.0 / magnitudes[i] : 0;
    }

    const double delta =
        static_cast<double>(dim + 8) * std::numeric_limits<double>::epsilon();
    const double lower_divisor = next_double_up(1 + delta);
    const double upper_divisor = next_double_down(1 - delta);
    constexpr size_t kEvaluationBudget = 512;
    constexpr size_t kMaxDepth = 64;
    size_t evaluations = 0;
    double best_lower = 0;
    BoundedRescaleState best;
    bool have_best = false;

    const auto try_evaluate_scale_with_score_bounds = [&](double t,
                                                          BoundedRescaleState& result) {
        if (evaluations == kEvaluationBudget)
            return false;
        ++evaluations;
        result.state = evaluator(
            magnitudes.data(), reciprocals.data(), dim, max_code, t_start, t_end, t
        );
        if (result.state.first > t || result.state.next <= t)
            return false;
        result.numerator_lower = next_double_down(result.state.numerator / lower_divisor);
        result.numerator_upper = next_double_up(result.state.numerator / upper_divisor);
        result.score_lower = next_double_down(
            next_double_down(result.numerator_lower * result.numerator_lower) /
            result.state.squared_norm
        );
        result.score_upper = next_double_up(
            next_double_up(result.numerator_upper * result.numerator_upper) /
            result.state.squared_norm
        );
        best_lower = std::max(best_lower, result.score_lower);

        if (!have_best || result.score_lower > best.score_upper) {
            best = result;
            have_best = true;
        } else if (result.score_upper >= best.score_lower &&
                   result.state.squared_norm != best.state.squared_norm) {
            return false;
        }
        return true;
    };

    BoundedRescaleState first;
    BoundedRescaleState last;
    if (!try_evaluate_scale_with_score_bounds(t_start, first) ||
        !try_evaluate_scale_with_score_bounds(next_double_down(t_end), last))
        return false;

    const auto try_search_interval = [&](auto&& self,
                                         const BoundedRescaleState& left,
                                         const BoundedRescaleState& right,
                                         double upper_bound,
                                         size_t depth) -> bool {
        if (left.state.squared_norm == right.state.squared_norm ||
            left.state.next == right.state.first || upper_bound < best_lower)
            return true;
        if (left.state.next > right.state.first || depth == kMaxDepth)
            return false;

        double midpoint = left.state.next + (right.state.first - left.state.next) * 0.5;
        midpoint = std::max(
            left.state.next, std::min(midpoint, next_double_down(right.state.first))
        );
        if (midpoint >= right.state.first)
            return false;
        BoundedRescaleState middle;
        if (!try_evaluate_scale_with_score_bounds(midpoint, middle) ||
            middle.state.squared_norm <= left.state.squared_norm ||
            middle.state.squared_norm >= right.state.squared_norm)
            return false;

        const double left_upper = interval_squared_cosine_upper_bound(left, middle);
        const double right_upper = interval_squared_cosine_upper_bound(middle, right);
        if (left_upper > right_upper) {
            return self(self, left, middle, left_upper, depth + 1) &&
                   self(self, middle, right, right_upper, depth + 1);
        }
        return self(self, middle, right, right_upper, depth + 1) &&
               self(self, left, middle, left_upper, depth + 1);
    };
    if (!try_search_interval(
            try_search_interval,
            first,
            last,
            interval_squared_cosine_upper_bound(first, last),
            0
        ))
        return false;
    best_t = best.state.first;
    return true;
}

}
