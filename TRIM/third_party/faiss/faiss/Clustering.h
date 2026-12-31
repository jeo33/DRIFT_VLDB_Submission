/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef FAISS_CLUSTERING_H
#define FAISS_CLUSTERING_H
#include <faiss/Index.h>

#include <vector>

namespace faiss {

struct ClusteringParameters {
    int niter = 25;
    int nredo = 1;

    bool verbose = false;
    bool spherical = false;
    bool int_centroids = false;
    bool update_index = false;

    bool frozen_centroids = false;
    int min_points_per_centroid = 39;
    int max_points_per_centroid = 256;
    int seed = 1234;

    size_t decode_block_size = 32768;

    bool check_input_data_for_NaNs = true;

    bool use_faster_subsampling = false;
};

struct ClusteringIterationStats {
    float obj;
    double time;
    double time_search;
    double imbalance_factor;
    int nsplit;
};

struct Clustering : ClusteringParameters {
    size_t d;
    size_t k;

    std::vector<float> centroids;

    std::vector<ClusteringIterationStats> iteration_stats;

    Clustering(int d, int k);
    Clustering(int d, int k, const ClusteringParameters& cp);

    virtual void train(
            idx_t n,
            const float* x,
            faiss::Index& index,
            const float* x_weights = nullptr);

    void train_encoded(
            idx_t nx,
            const uint8_t* x_in,
            const Index* codec,
            Index& index,
            const float* weights = nullptr);

    void post_process_centroids();

    virtual ~Clustering() {}
};

struct Clustering1D : Clustering {
    explicit Clustering1D(int k);

    Clustering1D(int k, const ClusteringParameters& cp);

    void train_exact(idx_t n, const float* x);

    virtual ~Clustering1D() {}
};

struct ProgressiveDimClusteringParameters : ClusteringParameters {
    int progressive_dim_steps;
    bool apply_pca;

    ProgressiveDimClusteringParameters();
};

struct ProgressiveDimIndexFactory {
    virtual Index* operator()(int dim);

    virtual ~ProgressiveDimIndexFactory() {}
};

struct ProgressiveDimClustering : ProgressiveDimClusteringParameters {
    size_t d;
    size_t k;

    std::vector<float> centroids;

    std::vector<ClusteringIterationStats> iteration_stats;

    ProgressiveDimClustering(int d, int k);
    ProgressiveDimClustering(
            int d,
            int k,
            const ProgressiveDimClusteringParameters& cp);

    void train(idx_t n, const float* x, ProgressiveDimIndexFactory& factory);

    virtual ~ProgressiveDimClustering() {}
};

float kmeans_clustering(
        size_t d,
        size_t n,
        size_t k,
        const float* x,
        float* centroids);

}

#endif
