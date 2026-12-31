/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef FAISS_POLYSEMOUS_TRAINING_INCLUDED
#define FAISS_POLYSEMOUS_TRAINING_INCLUDED

#include <faiss/impl/ProductQuantizer.h>

namespace faiss {

struct SimulatedAnnealingParameters {
    double init_temperature = 0.7;
    double temperature_decay = 0.9997893011688015;
    int n_iter = 500000;
    int n_redo = 2;
    int seed = 123;
    int verbose = 0;
    bool only_bit_flips = false;
    bool init_random =
            false;

    SimulatedAnnealingParameters() {}
};

struct PermutationObjective {
    int n;

    virtual double compute_cost(const int* perm) const = 0;

    virtual double cost_update(const int* perm, int iw, int jw) const;

    virtual ~PermutationObjective() {}
};

struct ReproduceDistancesObjective : PermutationObjective {
    double dis_weight_factor;

    static double sqr(double x) {
        return x * x;
    }

    double dis_weight(double x) const;

    std::vector<double> source_dis;
    const double* target_dis;
    std::vector<double> weights;

    double get_source_dis(int i, int j) const;

    double compute_cost(const int* perm) const override;

    double cost_update(const int* perm, int iw, int jw) const override;

    ReproduceDistancesObjective(
            int n,
            const double* source_dis_in,
            const double* target_dis_in,
            double dis_weight_factor);

    static void compute_mean_stdev(
            const double* tab,
            size_t n2,
            double* mean_out,
            double* stddev_out);

    void set_affine_target_dis(const double* source_dis_in);

    ~ReproduceDistancesObjective() override {}
};

struct RandomGenerator;

struct SimulatedAnnealingOptimizer : SimulatedAnnealingParameters {
    PermutationObjective* obj;
    int n;
    FILE* logfile;

    SimulatedAnnealingOptimizer(
            PermutationObjective* obj,
            const SimulatedAnnealingParameters& p);
    RandomGenerator* rnd;

    double init_cost;

    double optimize(int* perm);

    double run_optimization(int* best_perm);

    virtual ~SimulatedAnnealingOptimizer();
};

struct PolysemousTraining : SimulatedAnnealingParameters {
    enum Optimization_type_t {
        OT_None,
        OT_ReproduceDistances_affine,
        OT_Ranking_weighted_diff
    };
    Optimization_type_t optimization_type;

    int ntrain_permutation;
    double dis_weight_factor;

    size_t max_memory;

    std::string log_pattern;

    PolysemousTraining();

    void optimize_pq_for_hamming(ProductQuantizer& pq, size_t n, const float* x)
            const;

    void optimize_ranking(ProductQuantizer& pq, size_t n, const float* x) const;
    void optimize_reproduce_distances(ProductQuantizer& pq) const;

    size_t memory_usage_per_thread(const ProductQuantizer& pq) const;
};

}

#endif
