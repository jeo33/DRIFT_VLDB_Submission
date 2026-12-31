#pragma once
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

#include "common.h"
#include "profile.h"
#include "utils.h"

namespace tribase {
class Stats {
   public:
    size_t total_count;

    size_t skip_triangle_count;
    size_t skip_triangle_large_count;

    size_t check_subnn_L2_ele_count;
    size_t check_subnn_IP_ele_count;
    size_t check_subnn_L2_count;
    size_t check_subnn_IP_count;
    size_t skip_subnn_L2_count;
    size_t skip_subnn_IP_count;

    size_t simi_update_count;
    size_t dis_calculate_count;

    size_t nlist;
    size_t nprobe;

    double faiss_query_time;
    double query_time;

    OptLevel opt_level;

    double recall;
    double r2;
    float simi_ratio;

    size_t n_query;

#if defined(PROFILE_TIME)
    unsigned long long t_total;
    unsigned long long t_ti;
    unsigned long long t_cand_loop;
    size_t d = 0;
#endif

   private:
    float pruning_triangle;
    float pruning_triangle_large;
    float pruning_subnn_L2;
    float pruning_subnn_IP;
    float check_subnn_L2;
    float check_subnn_IP;

    float simi_update_rate;

    float time_speedup;
    float pruning_speedup;
    double qps;

   public:
    void reset() {
        total_count = 0;
        skip_triangle_count = 0;
        skip_triangle_large_count = 0;
        check_subnn_L2_ele_count = 0;
        check_subnn_IP_ele_count = 0;
        check_subnn_L2_count = 0;
        check_subnn_IP_count = 0;
        skip_subnn_L2_count = 0;
        skip_subnn_IP_count = 0;
        simi_update_count = 0;
#if defined(PROFILE_TIME)
        t_total = t_ti = t_cand_loop = 0;
#endif
    }

    Stats() { reset(); }

    void summary() {
        dis_calculate_count = total_count - skip_triangle_count - skip_triangle_large_count - skip_subnn_L2_count - skip_subnn_IP_count;
        simi_update_rate = dis_calculate_count == 0 ? 0 : 100.0 * simi_update_count / dis_calculate_count;
        pruning_triangle = skip_triangle_count == 0 ? 0 : 100.0 * skip_triangle_count / total_count;
        pruning_triangle_large = skip_triangle_large_count == 0 ? 0 : 100.0 * skip_triangle_large_count / total_count;
        pruning_subnn_L2 = skip_subnn_L2_count == 0 ? 0 : 100.0 * skip_subnn_L2_count / total_count;
        pruning_subnn_IP = skip_subnn_IP_count == 0 ? 0 : 100.0 * skip_subnn_IP_count / total_count;
        check_subnn_IP = check_subnn_IP_count == 0 ? 0 : 1.0 * check_subnn_IP_ele_count / check_subnn_IP_count;
        check_subnn_L2 = check_subnn_L2_count == 0 ? 0 : 1.0 * check_subnn_L2_ele_count / check_subnn_L2_count;

        time_speedup = query_time == 0 ? 0 : 100.0 * faiss_query_time / query_time;
        pruning_speedup = dis_calculate_count == 0 ? 0 : 100.0 * total_count / dis_calculate_count;
        qps = static_cast<double>(n_query) / query_time;
    }

    void print() {
        summary();
        std::cout << std::format("nprobe:{} opt_level: {} simi_ratio: {}\n", nprobe, static_cast<int>(opt_level), simi_ratio)
                  << std::format("tri: {}({:.2f}%) tri_large: {}({:.2f}%) subnn_L2: {}({:.2f}%) subnn_IP: {}({:.2f}%)\n", skip_triangle_count, pruning_triangle, skip_triangle_large_count, pruning_triangle_large, skip_subnn_L2_count, pruning_subnn_L2, skip_subnn_IP_count, pruning_subnn_IP)
                  << std::format("simi_update_rate: {:.2f}% check_L2: {} check_IP: {}\n", simi_update_rate, check_subnn_L2, check_subnn_IP)
                  << std::format("time_speedup: {:.2f}% pruning_speedup: {:.2f}% faiss_query_time: {:.6f} query_time: {:.6f} qps: {:f}\n", time_speedup, pruning_speedup, faiss_query_time, query_time, qps)
                  << std::format("recall: {} r2: {}\n", recall, r2);
    }

    void toCsv(std::string filename, bool append, std::string dataset = "Unknown") {
        std::vector<std::string> hdr = {"dataset", "nlist", "nprobe", "opt_level", "simi_ratio",
                                        "tri", "tri_large", "subnn_L2", "subnn_IP", "simi_update_rate",
                                        "check_L2", "check_IP",
                                        "time_speedup", "pruning_speedup", "query_time", "qps",
                                        "recall", "r2"};
#if defined(PROFILE_TIME)
        hdr.insert(hdr.end(), {"t_frac_ti", "t_frac_dco", "t_frac_subnn_l2",
                               "t_frac_subnn_ip", "t_frac_others"});
#endif
        CsvWriter writer(filename, hdr, append, false);
        summary();
        writer << dataset << nlist << nprobe << static_cast<int>(opt_level) << simi_ratio
               << skip_triangle_count << skip_triangle_large_count << skip_subnn_L2_count << skip_subnn_IP_count << simi_update_rate / 100
               << check_subnn_L2 << check_subnn_IP
               << time_speedup / 100 << pruning_speedup / 100 << query_time << qps
               << recall << r2;
#if defined(PROFILE_TIME)
        {
            double tot = static_cast<double>(t_total);
            if (tot <= 0) tot = 1;
            double cand_loop = static_cast<double>(t_cand_loop);
            double oth = static_cast<double>(t_total) - t_ti - cand_loop;
            if (oth < 0) oth = 0;

            const double w_dco_per_cand = static_cast<double>(d);
            const double w_subnn_per_ele = 5.0;
            const double weight_dco = static_cast<double>(dis_calculate_count) * w_dco_per_cand;
            const double weight_l2  = static_cast<double>(check_subnn_L2_ele_count) * w_subnn_per_ele;
            const double weight_ip  = static_cast<double>(check_subnn_IP_ele_count) * w_subnn_per_ele;
            const double weight_sum = weight_dco + weight_l2 + weight_ip;
            double t_dco_est = 0, t_l2_est = 0, t_ip_est = 0;
            if (weight_sum > 0) {
                t_dco_est = cand_loop * weight_dco / weight_sum;
                t_l2_est  = cand_loop * weight_l2  / weight_sum;
                t_ip_est  = cand_loop * weight_ip  / weight_sum;
            }

            writer << static_cast<double>(t_ti) / tot
                   << t_dco_est / tot
                   << t_l2_est  / tot
                   << t_ip_est  / tot
                   << oth       / tot;
        }
#endif
        writer << std::endl;
    }
};

inline Stats mergeStats(std::vector<Stats>& stats) {
    Stats merged;
    for (auto& s : stats) {
        merged.total_count += s.total_count;
        merged.skip_triangle_count += s.skip_triangle_count;
        merged.skip_triangle_large_count += s.skip_triangle_large_count;
        merged.check_subnn_L2_ele_count += s.check_subnn_L2_ele_count;
        merged.check_subnn_IP_ele_count += s.check_subnn_IP_ele_count;
        merged.check_subnn_L2_count += s.check_subnn_L2_count;
        merged.check_subnn_IP_count += s.check_subnn_IP_count;
        merged.skip_subnn_L2_count += s.skip_subnn_L2_count;
        merged.skip_subnn_IP_count += s.skip_subnn_IP_count;
        merged.simi_update_count += s.simi_update_count;
#if defined(PROFILE_TIME)
        merged.t_total += s.t_total;
        merged.t_ti += s.t_ti;
        merged.t_cand_loop += s.t_cand_loop;
        if (s.d != 0) merged.d = s.d;
#endif
    }
    return merged;
}
}