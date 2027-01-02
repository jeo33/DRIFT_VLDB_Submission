#include <iostream>
#include <fstream>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <vector>
#include <algorithm>
#include <limits>
#include <cassert>
#include <cmath>
#include <getopt.h>
#include <cstdlib>
#include <cblas.h>
#include "matrix.h"
#include "utils.h"
#include "drift/drift.h"

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void sub(const char* name, double t0) { fprintf(stderr, "[time] %s %.3f s\n", name, now_s() - t0); fflush(stderr); }

static std::vector<int> load_npy_ids(const char* path, size_t expect_n) {
    std::ifstream f(path, std::ios::binary); if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    char magic[6]; f.read(magic, 6); if (std::memcmp(magic, "\x93NUMPY", 6) != 0) { fprintf(stderr, "not a npy file: %s\n", path); exit(2); }
    unsigned char ver[2]; f.read((char*)ver, 2);
    uint32_t hlen = 0; if (ver[0] == 1) { uint16_t h; f.read((char*)&h, 2); hlen = h; } else { f.read((char*)&hlen, 4); }
    std::string hdr(hlen, ' '); f.read(&hdr[0], hlen);
    bool i8 = hdr.find("'<i8'") != std::string::npos || hdr.find("'int64'") != std::string::npos;
    bool i4 = hdr.find("'<i4'") != std::string::npos || hdr.find("'int32'") != std::string::npos;
    if (!i8 && !i4) { fprintf(stderr, "npy dtype not int64/int32: %s\n", hdr.c_str()); exit(2); }
    if (hdr.find("'fortran_order': True") != std::string::npos) { fprintf(stderr, "fortran order unsupported\n"); exit(2); }
    std::vector<int> ids(expect_n);
    if (i8) { std::vector<int64_t> tmp(expect_n); f.read((char*)tmp.data(), expect_n * 8); if (!f) { fprintf(stderr, "short npy\n"); exit(2); } for (size_t i = 0; i < expect_n; ++i) ids[i] = (int)tmp[i]; }
    else { f.read((char*)ids.data(), expect_n * 4); if (!f) { fprintf(stderr, "short npy\n"); exit(2); } }
    return ids;
}

int main(int argc, char* argv[]) {
    const struct option longopts[] = {
        {"data_path", required_argument, 0, 'd'}, {"centroid_path", required_argument, 0, 'c'},
        {"pca_proj_path", required_argument, 0, 'p'}, {"eigenvalue_path", required_argument, 0, 'l'},
        {"pca_full_path", required_argument, 0, 'P'}, {"lmds_full_path", required_argument, 0, 'L'},
        {"index_path", required_argument, 0, 'i'}, {"assign_path", required_argument, 0, 'A'}, {"check", no_argument, 0, 'k'}, {0, 0, 0, 0}};
    char data_path[512] = "", centroid_path[512] = "", pca_proj_path[512] = "", eigenvalue_path[512] = "",
         pca_full_path[512] = "", lmds_full_path[512] = "", index_path[512] = "", assign_path[512] = "";
    bool check = false; int ind, iarg = 0; opterr = 1;
    while (iarg != -1) {
        iarg = getopt_long(argc, argv, "d:c:p:l:P:L:i:A:k", longopts, &ind);
        switch (iarg) {
            case 'd': strcpy(data_path, optarg); break;      case 'c': strcpy(centroid_path, optarg); break;
            case 'p': strcpy(pca_proj_path, optarg); break;  case 'l': strcpy(eigenvalue_path, optarg); break;
            case 'P': strcpy(pca_full_path, optarg); break;  case 'L': strcpy(lmds_full_path, optarg); break;
            case 'i': strcpy(index_path, optarg); break;     case 'A': strcpy(assign_path, optarg); break;
            case 'k': check = true; break;
        }
    }
    const double T0 = now_s(); double t = now_s();
    Matrix<float> X(data_path); Matrix<float> Cm(centroid_path); Matrix<float> Pm(pca_proj_path);
    Matrix<float> Lm(eigenvalue_path); Matrix<float> Pf(pca_full_path); Matrix<float> Lf(lmds_full_path);
    sub("load", t);

    t = now_s();
    RTIVA r;
    r.N = X.n; r.D = X.d; r.C = Cm.n; r.pca_dims = Pm.n; r.n_words = hamming_words(r.pca_dims); r.cand_stride = rtiva_cand_stride(r.n_words);
    const size_t N = r.N, D = r.D, C = r.C, pca_dims = r.pca_dims, n_words = r.n_words, cand_stride = r.cand_stride;
    assert(Pm.d == D); assert(Cm.d == D); assert((size_t)Lm.d == pca_dims); assert(Pf.n == D && Pf.d == D); assert((size_t)Lf.d == D);
    r.centroids = new float[C * D]; r.pca_proj = new float[pca_dims * D]; r.pca_centroid_proj = new float[C * pca_dims];
    r.pca_full = new float[D * D]; r.lmds_full = new float[D]; r.start = new size_t[C]; r.len = new size_t[C];
    r.raw_data = new float[N * D]; r.cand_meta = new char[N * cand_stride]; std::memset(r.cand_meta, 0, N * cand_stride);
    r.dim_mask = new uint64_t[C * n_words]; r.K_mask = new float[C]; std::memset(r.dim_mask, 0, C * n_words * sizeof(uint64_t));
    memcpy(r.centroids, Cm.data, C * D * sizeof(float)); memcpy(r.pca_proj, Pm.data, pca_dims * D * sizeof(float));
    memcpy(r.pca_full, Pf.data, D * D * sizeof(float));  memcpy(r.lmds_full, Lf.data, D * sizeof(float));
    float* centroids = r.centroids; float* pca_proj = r.pca_proj; float* pca_full = r.pca_full;
    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < C; ++c) {
        const float* cen = centroids + c * D; float* out = r.pca_centroid_proj + c * pca_dims;
        for (size_t i = 0; i < pca_dims; ++i) { const float* row = pca_proj + i * D; float v = 0; for (size_t k = 0; k < D; ++k) v += row[k] * cen[k]; out[i] = v; }
    }
    sub("setup", t);

    t = now_s();
    std::vector<int> assign(N); std::vector<float> adist(N);
    if (assign_path[0]) {
        assign = load_npy_ids(assign_path, N);
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)N; ++i) { int c = assign[i]; if (c < 0 || (size_t)c >= C) { fprintf(stderr, "bad id %d at %ld\n", c, i); exit(2); } adist[i] = rtiva_sqr_dist(X.data + i * D, centroids + c * D, (int)D); }
    } else {
        #pragma omp parallel for schedule(static)
        for (long i = 0; i < (long)N; ++i) {
            float best = std::numeric_limits<float>::max(); int best_c = 0;
            for (size_t c = 0; c < C; ++c) { float d = rtiva_sqr_dist(X.data + i * D, centroids + c * D, (int)D); if (d < best) { best = d; best_c = (int)c; } }
            assign[i] = best_c; adist[i] = best;
        }
    }
    sub("assign", t);

    t = now_s();
    std::vector<std::vector<std::pair<float, size_t>>> clusters(C);
    for (size_t i = 0; i < N; ++i) clusters[assign[i]].emplace_back(adist[i], i);
    size_t pos = 0;
    for (size_t c = 0; c < C; ++c) { auto& cl = clusters[c]; std::sort(cl.begin(), cl.end()); r.start[c] = pos; r.len[c] = cl.size(); pos += cl.size(); }
    std::vector<size_t> orig(N); std::vector<float> d2(N); std::vector<int> cl_of(N);
    for (size_t c = 0; c < C; ++c) for (size_t j = 0; j < r.len[c]; ++j) { size_t s = r.start[c] + j; orig[s] = clusters[c][j].second; d2[s] = clusters[c][j].first; cl_of[s] = (int)c; }
    sub("lists", t);

    const size_t blas_min_d = (size_t)atoi(getenv("BLAS_MIN_D") ? getenv("BLAS_MIN_D") : "128");
    const bool use_blas = D > blas_min_d;
    std::vector<float> sum_sq(C * pca_dims, 0.0f);
    const size_t B = 4096;
    std::vector<float> blk(B * D);
    if (!use_blas) {
        t = now_s();
        #pragma omp parallel for schedule(dynamic, 8)
        for (size_t c = 0; c < C; ++c) {
            for (size_t j = 0; j < r.len[c]; ++j) {
                size_t slot = r.start[c] + j; const float* x = X.data + orig[slot] * D;
                float* xp = r.raw_data + slot * D; std::memset(xp, 0, D * sizeof(float));
                for (size_t jj = 0; jj < D; ++jj) { float xj = x[jj]; const float* prow = pca_full + jj * D; for (size_t kk = 0; kk < D; ++kk) xp[kk] += xj * prow[kk]; }
            }
        }
        sub("rotate", t);
        t = now_s();
        #pragma omp parallel for schedule(dynamic, 8)
        for (size_t c = 0; c < C; ++c) {
            std::vector<float> pj(pca_dims); float* ss = sum_sq.data() + c * pca_dims; const float* cen = centroids + c * D;
            for (size_t j = 0; j < r.len[c]; ++j) {
                size_t slot = r.start[c] + j; const float* x = X.data + orig[slot] * D;
                for (size_t i = 0; i < pca_dims; ++i) { const float* row = pca_proj + i * D; float v = 0; for (size_t k = 0; k < D; ++k) v += row[k] * (x[k] - cen[k]); pj[i] = v; }
                float norm2 = 0; for (size_t i = 0; i < pca_dims; ++i) norm2 += pj[i] * pj[i]; float norm = std::sqrt(norm2);
                char* p = r.cand_meta + slot * cand_stride;
                *(uint32_t*)(p + 0) = (uint32_t)orig[slot]; *(float*)(p + 4) = d2[slot]; *(float*)(p + 8) = norm;
                pack_signs(pj.data(), (uint64_t*)(p + 12), pca_dims);
                for (size_t i = 0; i < pca_dims; ++i) ss[i] += pj[i] * pj[i];
            }
        }
    } else {
    t = now_s();
    for (size_t s0 = 0; s0 < N; s0 += B) {
        size_t nb = std::min(B, N - s0);
        #pragma omp parallel for schedule(static)
        for (long j = 0; j < (long)nb; ++j) std::memcpy(blk.data() + j * D, X.data + orig[s0 + j] * D, D * sizeof(float));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)nb, (int)D, (int)D, 1.0f, blk.data(), (int)D, pca_full, (int)D, 0.0f, r.raw_data + s0 * D, (int)D);
    }
    sub("rotate", t);

    t = now_s();
    std::vector<float> proj(B * pca_dims);
    for (size_t s0 = 0; s0 < N; s0 += B) {
        size_t nb = std::min(B, N - s0);
        #pragma omp parallel for schedule(static)
        for (long j = 0; j < (long)nb; ++j) { const float* x = X.data + orig[s0 + j] * D; const float* cen = centroids + cl_of[s0 + j] * D; float* o = blk.data() + j * D; for (size_t k = 0; k < D; ++k) o[k] = x[k] - cen[k]; }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)nb, (int)pca_dims, (int)D, 1.0f, blk.data(), (int)D, pca_proj, (int)D, 0.0f, proj.data(), (int)pca_dims);
        #pragma omp parallel for schedule(static)
        for (long j = 0; j < (long)nb; ++j) {
            size_t slot = s0 + j; const float* pj = proj.data() + j * pca_dims;
            float norm2 = 0; for (size_t i = 0; i < pca_dims; ++i) norm2 += pj[i] * pj[i]; float norm = std::sqrt(norm2);
            char* p = r.cand_meta + slot * cand_stride;
            *(uint32_t*)(p + 0) = (uint32_t)orig[slot]; *(float*)(p + 4) = d2[slot]; *(float*)(p + 8) = norm;
            pack_signs(const_cast<float*>(pj), (uint64_t*)(p + 12), pca_dims);
        }
        for (size_t j = 0; j < nb; ++j) { float* ss = sum_sq.data() + (size_t)cl_of[s0 + j] * pca_dims; const float* pj = proj.data() + j * pca_dims; for (size_t i = 0; i < pca_dims; ++i) ss[i] += pj[i] * pj[i]; }
    }
    }
    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < C; ++c) {
        uint64_t* mask = r.dim_mask + c * n_words; const float* ss = sum_sq.data() + c * pca_dims;
        if (r.len[c] > 0) {
            float max_var = 0.0f;
            for (size_t i = 0; i < pca_dims; ++i) { float v = ss[i] / (float)r.len[c]; if (v > max_var) max_var = v; }
            const float TAU = 0.01f; float thr = TAU * max_var; int popcnt = 0;
            for (size_t i = 0; i < pca_dims; ++i) { float v = ss[i] / (float)r.len[c]; if (v > thr) { mask[i / 64] |= (uint64_t(1) << (i % 64)); popcnt++; } }
            r.K_mask[c] = (float)std::max(popcnt, 1);
        } else {
            for (size_t w = 0; w < n_words; ++w) mask[w] = ~uint64_t(0);
            size_t leftover = pca_dims % 64; if (leftover) mask[n_words - 1] &= ((uint64_t(1) << leftover) - 1);
            r.K_mask[c] = (float)pca_dims;
        }
    }
    sub("gatecode", t);

    if (check) {
        double max_rot = 0, max_rel_norm = 0; size_t flips = 0, bits = 0;
        #pragma omp parallel for schedule(dynamic, 64) reduction(max:max_rot, max_rel_norm) reduction(+:flips, bits)
        for (long slot = 0; slot < (long)N; ++slot) {
            const float* x = X.data + orig[slot] * D; const float* cen = centroids + cl_of[slot] * D;
            std::vector<float> xp(D, 0.0f), pr(pca_dims);
            for (size_t jj = 0; jj < D; ++jj) { float xj = x[jj]; const float* prow = pca_full + jj * D; for (size_t kk = 0; kk < D; ++kk) xp[kk] += xj * prow[kk]; }
            const float* got = r.raw_data + slot * D; for (size_t k = 0; k < D; ++k) max_rot = std::max(max_rot, (double)std::fabs(got[k] - xp[k]));
            for (size_t i = 0; i < pca_dims; ++i) { const float* row = pca_proj + i * D; float v = 0; for (size_t k = 0; k < D; ++k) v += row[k] * (x[k] - cen[k]); pr[i] = v; }
            float n2 = 0; for (size_t i = 0; i < pca_dims; ++i) n2 += pr[i] * pr[i]; float nr = std::sqrt(n2);
            const char* p = r.cand_meta + slot * cand_stride; float ng = *(const float*)(p + 8);
            if (nr > 0) max_rel_norm = std::max(max_rel_norm, (double)std::fabs(ng - nr) / nr);
            std::vector<uint64_t> sg(n_words, 0); pack_signs(pr.data(), sg.data(), pca_dims); const uint64_t* sgot = (const uint64_t*)(p + 12);
            for (size_t w = 0; w < n_words; ++w) flips += __builtin_popcountll(sg[w] ^ sgot[w]); bits += pca_dims;
        }
        fprintf(stderr, "[check] max_abs_rotation_diff %.3g max_rel_norm_diff %.3g flipped_sign_bits %zu of %zu (%.3g%%)\n", max_rot, max_rel_norm, flips, bits, 100.0 * flips / (double)bits);
        sub("total", T0); return 0;
    }
    std::cerr << "RTIVA index built (v2: " << (assign_path[0] ? "assignment reused" : "assignment recomputed") << (use_blas ? ", BLAS rotations" : ", scalar rotations (small D)") << "). N=" << N << " D=" << D << " C=" << C << " pca_dims=" << pca_dims << std::endl;
    t = now_s(); r.save(index_path); sub("write", t);
    sub("total", T0);
    return 0;
}
