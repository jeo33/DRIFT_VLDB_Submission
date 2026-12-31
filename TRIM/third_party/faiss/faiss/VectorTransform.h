/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */


#ifndef FAISS_VECTOR_TRANSFORM_H
#define FAISS_VECTOR_TRANSFORM_H


#include <stdint.h>
#include <vector>

#include <faiss/Index.h>

namespace faiss {

struct VectorTransform {
    int d_in;
    int d_out;

    explicit VectorTransform(int d_in = 0, int d_out = 0)
            : d_in(d_in), d_out(d_out), is_trained(true) {}

    bool is_trained;

    virtual void train(idx_t n, const float* x);

    float* apply(idx_t n, const float* x) const;

    virtual void apply_noalloc(idx_t n, const float* x, float* xt) const = 0;

    virtual void reverse_transform(idx_t n, const float* xt, float* x) const;

    virtual void check_identical(const VectorTransform& other) const = 0;

    virtual ~VectorTransform() {}
};

struct LinearTransform : VectorTransform {
    bool have_bias;

    bool is_orthonormal;

    std::vector<float> A;

    std::vector<float> b;

    explicit LinearTransform(
            int d_in = 0,
            int d_out = 0,
            bool have_bias = false);

    void apply_noalloc(idx_t n, const float* x, float* xt) const override;

    void transform_transpose(idx_t n, const float* y, float* x) const;

    void reverse_transform(idx_t n, const float* xt, float* x) const override;

    void set_is_orthonormal();

    bool verbose;
    void print_if_verbose(
            const char* name,
            const std::vector<double>& mat,
            int n,
            int d) const;

    void check_identical(const VectorTransform& other) const override;

    ~LinearTransform() override {}
};

struct RandomRotationMatrix : LinearTransform {
    RandomRotationMatrix(int d_in, int d_out)
            : LinearTransform(d_in, d_out, false) {}

    void init(int seed);

    void train(idx_t n, const float* x) override;

    RandomRotationMatrix() {}
};

struct PCAMatrix : LinearTransform {
    float eigen_power;

    float epsilon;

    bool random_rotation;

    size_t max_points_per_d;

    int balanced_bins;

    std::vector<float> mean;

    std::vector<float> eigenvalues;

    std::vector<float> PCAMat;

    explicit PCAMatrix(
            int d_in = 0,
            int d_out = 0,
            float eigen_power = 0,
            bool random_rotation = false);

    void train(idx_t n, const float* x) override;

    void copy_from(const PCAMatrix& other);

    void prepare_Ab();
};


struct ITQMatrix : LinearTransform {
    int max_iter;
    int seed;

    std::vector<double> init_rotation;

    explicit ITQMatrix(int d = 0);

    void train(idx_t n, const float* x) override;
};

struct ITQTransform : VectorTransform {
    std::vector<float> mean;
    bool do_pca;
    ITQMatrix itq;

    int max_train_per_dim;

    LinearTransform pca_then_itq;

    explicit ITQTransform(int d_in = 0, int d_out = 0, bool do_pca = false);

    void train(idx_t n, const float* x) override;

    void apply_noalloc(idx_t n, const float* x, float* xt) const override;

    void check_identical(const VectorTransform& other) const override;
};

struct ProductQuantizer;

struct OPQMatrix : LinearTransform {
    int M;
    int niter = 50;
    int niter_pq = 4;
    int niter_pq_0 = 40;

    size_t max_train_points = 256 * 256;
    bool verbose = false;

    ProductQuantizer* pq = nullptr;

    explicit OPQMatrix(int d = 0, int M = 1, int d2 = -1);

    void train(idx_t n, const float* x) override;
};

struct RemapDimensionsTransform : VectorTransform {
    std::vector<int> map;

    RemapDimensionsTransform(int d_in, int d_out, const int* map);

    RemapDimensionsTransform(int d_in, int d_out, bool uniform = true);

    void apply_noalloc(idx_t n, const float* x, float* xt) const override;

    void reverse_transform(idx_t n, const float* xt, float* x) const override;

    RemapDimensionsTransform() {}

    void check_identical(const VectorTransform& other) const override;
};

struct NormalizationTransform : VectorTransform {
    float norm;

    explicit NormalizationTransform(int d, float norm = 2.0);
    NormalizationTransform();

    void apply_noalloc(idx_t n, const float* x, float* xt) const override;

    void reverse_transform(idx_t n, const float* xt, float* x) const override;

    void check_identical(const VectorTransform& other) const override;
};

struct CenteringTransform : VectorTransform {
    std::vector<float> mean;

    explicit CenteringTransform(int d = 0);

    void train(idx_t n, const float* x) override;

    void apply_noalloc(idx_t n, const float* x, float* xt) const override;

    void reverse_transform(idx_t n, const float* xt, float* x) const override;

    void check_identical(const VectorTransform& other) const override;
};

}

#endif
