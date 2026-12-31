/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef FAISS_AUTO_TUNE_H
#define FAISS_AUTO_TUNE_H

#include <stdint.h>
#include <unordered_map>
#include <vector>

#include <faiss/Index.h>
#include <faiss/IndexBinary.h>

namespace faiss {

struct AutoTuneCriterion {
    idx_t nq;
    idx_t nnn;
    idx_t gt_nnn;

    std::vector<float> gt_D;
    std::vector<idx_t> gt_I;

    AutoTuneCriterion(idx_t nq, idx_t nnn);

    void set_groundtruth(
            int gt_nnn,
            const float* gt_D_in,
            const idx_t* gt_I_in);

    virtual double evaluate(const float* D, const idx_t* I) const = 0;

    virtual ~AutoTuneCriterion() {}
};

struct OneRecallAtRCriterion : AutoTuneCriterion {
    idx_t R;

    OneRecallAtRCriterion(idx_t nq, idx_t R);

    double evaluate(const float* D, const idx_t* I) const override;

    ~OneRecallAtRCriterion() override {}
};

struct IntersectionCriterion : AutoTuneCriterion {
    idx_t R;

    IntersectionCriterion(idx_t nq, idx_t R);

    double evaluate(const float* D, const idx_t* I) const override;

    ~IntersectionCriterion() override {}
};


struct OperatingPoint {
    double perf;
    double t;
    std::string key;
    int64_t cno;
};

struct OperatingPoints {
    std::vector<OperatingPoint> all_pts;

    std::vector<OperatingPoint> optimal_pts;

    OperatingPoints();

    int merge_with(
            const OperatingPoints& other,
            const std::string& prefix = "");

    void clear();

    bool add(double perf, double t, const std::string& key, size_t cno = 0);

    double t_for_perf(double perf) const;

    void display(bool only_optimal = true) const;

    void all_to_gnuplot(const char* fname) const;
    void optimal_to_gnuplot(const char* fname) const;
};

struct ParameterRange {
    std::string name;
    std::vector<double> values;
};

struct ParameterSpace {
    std::vector<ParameterRange> parameter_ranges;


    int verbose;

    int n_experiments;

    size_t batchsize;

    bool thread_over_batches;

    double min_test_duration;

    ParameterSpace();

    size_t n_combinations() const;

    bool combination_ge(size_t c1, size_t c2) const;

    std::string combination_name(size_t cno) const;

    void display() const;

    ParameterRange& add_range(const std::string& name);

    virtual void initialize(const Index* index);

    void set_index_parameters(Index* index, size_t cno) const;

    void set_index_parameters(Index* index, const char* param_string) const;

    virtual void set_index_parameter(
            Index* index,
            const std::string& name,
            double val) const;

    void update_bounds(
            size_t cno,
            const OperatingPoint& op,
            double* upper_bound_perf,
            double* lower_bound_t) const;

    void explore(
            Index* index,
            size_t nq,
            const float* xq,
            const AutoTuneCriterion& crit,
            OperatingPoints* ops) const;

    virtual ~ParameterSpace() {}
};

}

#endif
