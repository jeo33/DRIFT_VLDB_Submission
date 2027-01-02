#pragma once
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <cassert>
#include <algorithm>
#include <vector>
#include <limits>
#include <fstream>
#include <stdexcept>
#include <iostream>
#include <omp.h>

#include "matrix.h"
#include "utils.h"
#include "dade.h"
#include "profile.h"

static inline float rtiva_sqr_dist(const float* __restrict__ a,
                                    const float* __restrict__ b, int D) {
    float ret = 0;
    for (int i = 0; i < D; ++i) { float t = a[i] - b[i]; ret += t * t; }
    return ret;
}

static inline float rtiva_sqr_dist_thresh(const float* __restrict__ a,
                                          const float* __restrict__ b,
                                          int D, float thresh) {
    float res = 0;
    constexpr int BLOCK = 32;
    int i = 0;
    for (; i + BLOCK <= D; i += BLOCK) {
        for (int j = i; j < i + BLOCK; ++j) {
            float t = a[j] - b[j];
            res += t * t;
        }
        if (res > thresh) return res;
    }
    for (; i < D; ++i) {
        float t = a[i] - b[i];
        res += t * t;
    }
    return res;
}

namespace rtiva_stats {
    unsigned long long tot_cluster_visited = 0;
    unsigned long long tot_ti_pruned       = 0;
    unsigned long long tot_candidates      = 0;
    unsigned long long tot_hamming_pruned  = 0;
    unsigned long long tot_exact_dist      = 0;
    unsigned long long& tot_pruned         = tot_hamming_pruned;

#if defined(PROFILE_TIME)
    unsigned long long prof_total     = 0;
    unsigned long long prof_transform = 0;
    unsigned long long prof_ti        = 0;
    unsigned long long prof_cand_loop = 0;
#endif
#if defined(PROFILE_PRUNE)
    unsigned long long false_ti        = 0;
    unsigned long long false_hamming   = 0;
    unsigned long long false_dco       = 0;
    unsigned long long tot_dco_dropped = 0;
    const std::unordered_set<unsigned>* cur_gt = nullptr;
#endif

    void clear() {
        tot_cluster_visited = tot_ti_pruned = tot_candidates =
            tot_hamming_pruned = tot_exact_dist = 0;
#if defined(PROFILE_TIME)
        prof_total = prof_ti = prof_cand_loop = 0;
#endif
#if defined(PROFILE_PRUNE)
        false_ti = false_hamming = false_dco = tot_dco_dropped = 0;
#endif
    }
}


static inline size_t hamming_words(size_t pca_dims) {
    return (pca_dims + 63) / 64;
}

static inline void pack_signs(const float* proj, uint64_t* words, size_t pca_dims) {
    size_t nw = hamming_words(pca_dims);
    memset(words, 0, nw * sizeof(uint64_t));
    for (size_t i = 0; i < pca_dims; ++i)
        if (proj[i] >= 0.0f)
            words[i / 64] |= (uint64_t(1) << (i % 64));
}

static inline int hamming_dist(const uint64_t* a, const uint64_t* b, size_t nw) {
    int h = 0;
    for (size_t i = 0; i < nw; ++i)
        h += __builtin_popcountll(a[i] ^ b[i]);
    return h;
}


static inline size_t rtiva_cand_stride(size_t n_words) {
    size_t raw = 16 + n_words * 8;
    return ((raw + 31) / 32) * 32;
}

static inline uint32_t        rtiva_slot_id  (const char* p) { return *(const uint32_t*)(p +  0); }
static inline float           rtiva_slot_d2c (const char* p) { return *(const float*   )(p +  4); }
static inline float           rtiva_slot_norm(const char* p) { return *(const float*   )(p +  8); }
static inline float           rtiva_slot_x0  (const char* p) { return *(const float*   )(p + 12); }
static inline const uint64_t* rtiva_slot_hcd (const char* p) { return  (const uint64_t*)(p + 16); }


class RTIVA {
public:
    size_t N;
    size_t D;
    size_t C;
    size_t pca_dims;
    size_t n_words;
    size_t cand_stride;
    float  global_peff;

    float*   centroids;
    size_t*  start;
    size_t*  len;

    float*   pca_proj;
    float*   pca_centroid_proj;
    float*   local_peff;

    float*   pca_full;
    float*   lmds_full;

    char*    cand_meta;

    float*   raw_data;

    uint64_t* dim_mask;
    float*    K_mask;

    bool      use_dim_mask = false;
    bool      use_peff     = true;
    bool      use_x0       = true;

    RTIVA();
    RTIVA(const Matrix<float>& X,
          const Matrix<float>& _centroids,
          const Matrix<float>& _pca_proj,
          const Matrix<float>& _eigenvalues,
          const Matrix<float>& _pca_full,
          const Matrix<float>& _lmds_full);
    ~RTIVA();

    ResultHeap search(const float* query,
                      const float* q_rot, const float* Pq,
                      size_t k, size_t nprobe,
                      float sigma = 2.0f,
                      float distK = std::numeric_limits<float>::max()) const;

    void search_batch(size_t n_q, const float* queries,
                      size_t k, size_t nprobe, float sigma,
                      int* labels, float* dists) const;

    void save(const char* filename) const;
    void load(const char* filename);
};


RTIVA::RTIVA()
    : N(0), D(0), C(0), pca_dims(0), n_words(0), cand_stride(0), global_peff(0.0f),
      centroids(nullptr), start(nullptr), len(nullptr),
      pca_proj(nullptr), pca_centroid_proj(nullptr), local_peff(nullptr),
      pca_full(nullptr), lmds_full(nullptr),
      cand_meta(nullptr), raw_data(nullptr),
      dim_mask(nullptr), K_mask(nullptr) {}


RTIVA::RTIVA(const Matrix<float>& X,
             const Matrix<float>& _centroids,
             const Matrix<float>& _pca_proj,
             const Matrix<float>& _eigenvalues,
             const Matrix<float>& _pca_full,
             const Matrix<float>& _lmds_full)
{
    N        = X.n;
    D        = X.d;
    C        = _centroids.n;
    pca_dims = _pca_proj.n;
    n_words  = hamming_words(pca_dims);
    cand_stride = rtiva_cand_stride(n_words);

    assert(_pca_proj.d == D);
    assert(_centroids.d == D);
    assert((size_t)_eigenvalues.d == pca_dims);
    assert(_pca_full.n == D && _pca_full.d == D);
    assert((size_t)_lmds_full.d == D);

    centroids          = new float [C * D];
    pca_proj           = new float [pca_dims * D];
    pca_centroid_proj  = new float [C * pca_dims];
    local_peff         = new float [C];
    pca_full           = new float [D * D];
    lmds_full          = new float [D];
    start              = new size_t[C];
    len                = new size_t[C];
    raw_data           = new float [N * D];
    cand_meta          = new char  [N * cand_stride];
    std::memset(cand_meta, 0, N * cand_stride);
    dim_mask           = new uint64_t[C * n_words];
    K_mask             = new float   [C];
    std::memset(dim_mask, 0, C * n_words * sizeof(uint64_t));

    memcpy(centroids, _centroids.data, C * D        * sizeof(float));
    memcpy(pca_proj,  _pca_proj.data,  pca_dims * D * sizeof(float));
    memcpy(pca_full,  _pca_full.data,  D * D        * sizeof(float));
    memcpy(lmds_full, _lmds_full.data, D            * sizeof(float));

    {
        float s1 = 0, s2 = 0;
        for (size_t i = 0; i < pca_dims; ++i) {
            float lv = _eigenvalues.data[i];
            s1 += lv;  s2 += lv * lv;
        }
        global_peff = (s2 > 0) ? (s1 * s1) / s2 : (float)pca_dims;
    }
    std::cerr << "Global P_eff = " << global_peff << std::endl;

    const bool raw_gate = [](){ const char* e = getenv("RTIVA_RAW_GATE");
                                return e && e[0] && e[0] != '0'; }();
    if (raw_gate) std::cerr << "RTIVA build: RAW_GATE=1 (no residual anchor in gate)" << std::endl;

    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < C; ++c) {
        const float* cen = centroids + c * D;
        float* out = pca_centroid_proj + c * pca_dims;
        for (size_t i = 0; i < pca_dims; ++i) {
            if (raw_gate) { out[i] = 0.0f; continue; }
            const float* row = pca_proj + i * D;
            float v = 0;
            for (size_t k = 0; k < D; ++k) v += row[k] * cen[k];
            out[i] = v;
        }
    }

    std::vector<std::vector<std::pair<float, size_t>>> clusters(C);
    std::vector<int>   assign(N);
    std::vector<float> adist(N);
    #pragma omp parallel for schedule(static)
    for (long i = 0; i < (long)N; ++i) {
        float best = std::numeric_limits<float>::max();
        int   best_c = 0;
        for (size_t c = 0; c < C; ++c) {
            float d = rtiva_sqr_dist(X.data + i * D, centroids + c * D, (int)D);
            if (d < best) { best = d; best_c = (int)c; }
        }
        assign[i] = best_c; adist[i] = best;
    }
    for (size_t i = 0; i < N; ++i)
        clusters[assign[i]].emplace_back(adist[i], i);
    std::cerr << "  Assignment done." << std::endl;

    size_t pos = 0;
    for (size_t c = 0; c < C; ++c) {
        auto& cl = clusters[c];
        std::sort(cl.begin(), cl.end());
        start[c] = pos;
        len[c]   = cl.size();
        pos += cl.size();
    }

    const float sqrt_pca = std::sqrt((float)pca_dims);

    #pragma omp parallel for schedule(dynamic, 8)
    for (size_t c = 0; c < C; ++c) {
        std::vector<float> proj(pca_dims);
        std::vector<float> sum_sq(pca_dims, 0.0f);
        const float* cen = centroids + c * D;

        for (size_t j = 0; j < len[c]; ++j) {
            size_t slot     = start[c] + j;
            size_t orig_idx = clusters[c][j].second;
            float  d2_xc    = clusters[c][j].first;
            const float* x  = X.data + orig_idx * D;

            float* xp = raw_data + slot * D;
            std::memset(xp, 0, D * sizeof(float));
            for (size_t jj = 0; jj < D; ++jj) {
                float xj = x[jj];
                const float* prow = pca_full + jj * D;
                for (size_t kk = 0; kk < D; ++kk) xp[kk] += xj * prow[kk];
            }

            for (size_t i = 0; i < pca_dims; ++i) {
                const float* row = pca_proj + i * D;
                float v = 0;
                for (size_t k = 0; k < D; ++k)
                    v += row[k] * (raw_gate ? x[k] : (x[k] - cen[k]));
                proj[i] = v;
            }

            float norm2 = 0;
            for (size_t i = 0; i < pca_dims; ++i) norm2 += proj[i] * proj[i];
            float norm = std::sqrt(norm2);

            float l1 = 0;
            for (size_t i = 0; i < pca_dims; ++i) l1 += std::abs(proj[i]);
            float x0 = (norm > 1e-12f) ? l1 / (sqrt_pca * norm) : 0.0f;

            char* p = cand_meta + slot * cand_stride;
            *(uint32_t*)(p +  0) = (uint32_t)orig_idx;
            *(float*   )(p +  4) = d2_xc;
            *(float*   )(p +  8) = norm;
            *(float*   )(p + 12) = x0;
            pack_signs(proj.data(), (uint64_t*)(p + 16), pca_dims);

            for (size_t i = 0; i < pca_dims; ++i) sum_sq[i] += proj[i] * proj[i];
        }

        if (len[c] > 0) {
            float sv1 = 0, sv2 = 0;
            for (size_t i = 0; i < pca_dims; ++i) {
                float var_i = sum_sq[i] / (float)len[c];
                sv1 += var_i;
                sv2 += var_i * var_i;
            }
            local_peff[c] = (sv2 > 0) ? (sv1 * sv1) / sv2 : (float)pca_dims;
        } else {
            local_peff[c] = (float)pca_dims;
        }

        uint64_t* mask = dim_mask + c * n_words;
        if (len[c] > 0) {
            float max_var = 0.0f;
            for (size_t i = 0; i < pca_dims; ++i) {
                float v = sum_sq[i] / (float)len[c];
                if (v > max_var) max_var = v;
            }
            const float TAU = 0.01f;
            float thr = TAU * max_var;
            int popcnt = 0;
            for (size_t i = 0; i < pca_dims; ++i) {
                float v = sum_sq[i] / (float)len[c];
                if (v > thr) {
                    mask[i / 64] |= (uint64_t(1) << (i % 64));
                    popcnt++;
                }
            }
            K_mask[c] = (float)std::max(popcnt, 1);
        } else {
            for (size_t w = 0; w < n_words; ++w) mask[w] = ~uint64_t(0);
            size_t leftover = pca_dims % 64;
            if (leftover) mask[n_words-1] &= ((uint64_t(1) << leftover) - 1);
            K_mask[c] = (float)pca_dims;
        }
    }

    std::cerr << "RTIVA index built. N=" << N << " D=" << D << " C=" << C
              << " pca_dims=" << pca_dims
              << " cand_stride=" << cand_stride << std::endl;
}

RTIVA::~RTIVA() {
    delete[] centroids;
    delete[] pca_proj;
    delete[] pca_centroid_proj;
    delete[] local_peff;
    delete[] pca_full;
    delete[] lmds_full;
    delete[] start;
    delete[] len;
    delete[] raw_data;
    delete[] cand_meta;
    delete[] dim_mask;
    delete[] K_mask;
}

template<bool USE_MASK, bool USE_PEFF, bool USE_X0>
static void rtiva_search_one_impl(
    const float* __restrict__ query,
    const float* __restrict__ q_rot,
    const float* __restrict__ Pq,
    size_t k, size_t nprobe, float sigma, float distK,
    size_t D, size_t C, size_t pca_dims, size_t n_words, size_t cand_stride,
    const float*    centroids,
    const float*    pca_centroid_proj,
    const float*    local_peff_arr,
    const size_t*   starts,
    const size_t*   lens,
    const char*     cand_meta,
    const float*    raw_data,
    const uint64_t* dim_mask_arr,
    const float*    K_mask_arr,
    ResultHeap& KNNs,
    unsigned long long& stats_cluster_visited,
    unsigned long long& stats_ti_pruned,
    unsigned long long& stats_cand,
    unsigned long long& stats_pruned,
    unsigned long long& stats_exact)
{
    const float sqrt_pca = std::sqrt((float)pca_dims);
    nprobe = std::min(nprobe, C);
#if defined(PROFILE_TIME)
    const unsigned long long _kt0 = prof_cycles();
#endif

    std::vector<std::pair<float,int>> cdists(C);
    for (size_t c = 0; c < C; ++c)
        cdists[c] = std::make_pair(
            rtiva_sqr_dist(query, centroids + c * D, (int)D), (int)c);
    std::partial_sort(cdists.begin(), cdists.begin() + (int)nprobe, cdists.end());


    std::vector<float>    proj_q(pca_dims);
    std::vector<uint64_t> qbits(n_words);
    std::vector<float>    cos_lut(pca_dims + 1);

    static const bool NO_TI      = [](){ const char* e=getenv("RTIVA_NO_TI");      return e && e[0] && e[0]!='0'; }();
    static const bool NO_HAMMING = [](){ const char* e=getenv("RTIVA_NO_HAMMING"); return e && e[0] && e[0]!='0'; }();

    for (size_t probe_i = 0; probe_i < nprobe; ++probe_i) {
        int   c     = cdists[probe_i].second;
        float d2_qc = cdists[probe_i].first;
        float d_qc  = std::sqrt(d2_qc);

        const float* Pcl = pca_centroid_proj + c * pca_dims;
        float norm2_q = 0, l1_q = 0;
        for (size_t i = 0; i < pca_dims; ++i) {
            float v = Pq[i] - Pcl[i];
            proj_q[i] = v;
            norm2_q  += v * v;
            l1_q     += std::abs(v);
        }
        float norm_q = std::sqrt(norm2_q);
        float x0_q   = (norm_q > 1e-12f) ? l1_q / (sqrt_pca * norm_q) : 0.0f;
        pack_signs(proj_q.data(), qbits.data(), pca_dims);

        const uint64_t* cmask = nullptr;
        float K_eff, lpeff_c;
        if constexpr (USE_MASK) {
            cmask   = dim_mask_arr + c * n_words;
            K_eff   = K_mask_arr[c];
            lpeff_c = K_mask_arr[c];
        } else {
            K_eff   = (float)pca_dims;
            if constexpr (USE_PEFF) {
                lpeff_c = local_peff_arr[c];
            } else {
                lpeff_c = (float)pca_dims;
            }
        }
        float delta_cl = sigma * (float)M_PI / (2.0f * std::sqrt(std::max(lpeff_c, 1.0f)));
        const size_t lut_max = (size_t)K_eff;
        for (size_t h = 0; h <= lut_max; ++h) {
            float a = (float)M_PI * h / K_eff - delta_cl;
            cos_lut[h] = (a <= 0.0f) ? 1.0f : std::cos(a);
        }

        float d_k   = (distK < std::numeric_limits<float>::max())
                      ? std::sqrt(distK) : std::numeric_limits<float>::max();
        float lo_d2 = std::max(0.0f, d_qc - d_k);  lo_d2 *= lo_d2;
        float hi_d  = d_qc + d_k;
        float hi_d2 = hi_d * hi_d;

        size_t base = starts[c];
        size_t sz   = lens[c];
        stats_cluster_visited += sz;

#if defined(PROFILE_TIME)
        const unsigned long long _tbs0 = prof_cycles();
#endif
        size_t jlo = 0, jhi = sz;
        while (jlo < jhi) {
            size_t m = (jlo + jhi) / 2;
            const char* pm = cand_meta + (base + m) * cand_stride;
            if (rtiva_slot_d2c(pm) < lo_d2) jlo = m + 1;
            else jhi = m;
        }
#if defined(PROFILE_TIME)
        rtiva_stats::prof_ti += prof_cycles() - _tbs0;
#endif
        if (NO_TI) jlo = 0;

#if defined(PROFILE_TIME)
        const unsigned long long _cl0 = prof_cycles();
#endif
        static const bool BYPASS_GATE_TI = [](){
            const char* e = getenv("RTIVA_NO_GATE_TI");
            return e && e[0] != '0';
        }();

        size_t j;
        size_t entered = 0;
        size_t j_top_skipped = sz;

        if (BYPASS_GATE_TI) {
            for (j = 0; j < sz; ++j) {
                const char* p = cand_meta + (base + j) * cand_stride;
                size_t slot = base + j;
                stats_cand++;
                stats_exact++;
                float tmp = dade::dist_comp(distK,
                                            (void*)(raw_data + slot * D),
                                            (void*)q_rot, 0.0f, 0);
#if defined(PROFILE_PRUNE)
                if (tmp <= 0) {
                    rtiva_stats::tot_dco_dropped++;
                    if (rtiva_stats::cur_gt &&
                        rtiva_stats::cur_gt->count(rtiva_slot_id(p)))
                        rtiva_stats::false_dco++;
                }
#endif
                if (tmp >= 0) {
                    KNNs.emplace(tmp, (int)rtiva_slot_id(p));
                    if (KNNs.size() > k) KNNs.pop();
                    if (KNNs.size() == k && KNNs.top().first < distK) {
                        distK = KNNs.top().first;
                    }
                }
            }
            entered = sz;
            goto cluster_done;
        }

        for (j = jlo; j < sz; ++j) {
            const char* p = cand_meta + (base + j) * cand_stride;
            float d2c = rtiva_slot_d2c(p);
            if (!NO_TI && d2c > hi_d2) { j_top_skipped = j; break; }
            entered++;

            stats_cand++;

          if (!NO_HAMMING) {
            const uint64_t* xbits = rtiva_slot_hcd(p);
            int H = 0;
            if constexpr (USE_MASK) {
                for (size_t w = 0; w < n_words; ++w)
                    H += __builtin_popcountll(cmask[w] & (qbits[w] ^ xbits[w]));
            } else {
                for (size_t w = 0; w < n_words; ++w)
                    H += __builtin_popcountll(qbits[w] ^ xbits[w]);
            }

            float cos_ub;
            if constexpr (USE_X0) {
                float x0v    = rtiva_slot_x0(p);
                float x0_use = std::min(x0_q, x0v);
                float peff_x = K_eff * ((float)M_PI / 2.0f) * x0_use * x0_use;
                if (peff_x > lpeff_c) {
                    float delta_x = sigma * (float)M_PI / (2.0f * std::sqrt(peff_x));
                    float angle   = (float)M_PI * H / K_eff - delta_x;
                    cos_ub = (angle <= 0.0f) ? 1.0f : std::cos(angle);
                } else {
                    cos_ub = cos_lut[H];
                }
            } else {
                cos_ub = cos_lut[H];
            }

            float nx   = rtiva_slot_norm(p);
            float d2_lb = norm2_q + nx * nx - 2.0f * norm_q * nx * cos_ub;

            if (d2_lb > distK) {
                stats_pruned++;
#if defined(PROFILE_PRUNE)
                if (rtiva_stats::cur_gt &&
                    rtiva_stats::cur_gt->count(rtiva_slot_id(p)))
                    rtiva_stats::false_hamming++;
#endif
                continue;
            }
          }

            stats_exact++;
            size_t slot = base + j;
            float tmp = dade::dist_comp(distK,
                                        (void*)(raw_data + slot * D),
                                        (void*)q_rot, 0.0f, 0);
#if defined(PROFILE_PRUNE)
            if (tmp <= 0) {
                rtiva_stats::tot_dco_dropped++;
                if (rtiva_stats::cur_gt &&
                    rtiva_stats::cur_gt->count(rtiva_slot_id(p)))
                    rtiva_stats::false_dco++;
            }
#endif
            if (tmp >= 0) {
                KNNs.emplace(tmp, (int)rtiva_slot_id(p));
                if (KNNs.size() > k) KNNs.pop();
                if (KNNs.size() == k && KNNs.top().first < distK) {
                    distK = KNNs.top().first;
                    d_k   = std::sqrt(distK);
                    hi_d  = d_qc + d_k;
                    hi_d2 = hi_d * hi_d;
                }
            }
        }
cluster_done:
#if defined(PROFILE_TIME)
        rtiva_stats::prof_cand_loop += prof_cycles() - _cl0;
#endif
        stats_ti_pruned += (sz - entered);
#if defined(PROFILE_PRUNE)
        if (rtiva_stats::cur_gt) {
            const auto& _gt = *rtiva_stats::cur_gt;
            for (size_t s = 0; s < jlo; ++s)
                if (_gt.count(rtiva_slot_id(cand_meta + (base + s) * cand_stride)))
                    rtiva_stats::false_ti++;
            for (size_t s = j_top_skipped; s < sz; ++s)
                if (_gt.count(rtiva_slot_id(cand_meta + (base + s) * cand_stride)))
                    rtiva_stats::false_ti++;
        }
#endif
    }
#if defined(PROFILE_TIME)
    rtiva_stats::prof_total += prof_cycles() - _kt0;
#endif
}

static inline void rtiva_search_one(
    const float* __restrict__ query,
    const float* __restrict__ q_rot,
    const float* __restrict__ Pq,
    size_t k, size_t nprobe, float sigma, float distK,
    size_t D, size_t C, size_t pca_dims, size_t n_words, size_t cand_stride,
    const float*    centroids,
    const float*    pca_centroid_proj,
    const float*    local_peff_arr,
    const size_t*   starts,
    const size_t*   lens,
    const char*     cand_meta,
    const float*    raw_data,
    const uint64_t* dim_mask_arr,
    const float*    K_mask_arr,
    bool use_mask, bool use_peff, bool use_x0,
    ResultHeap& KNNs,
    unsigned long long& clv, unsigned long long& tip,
    unsigned long long& cand, unsigned long long& pruned,
    unsigned long long& exact)
{
#define _RTIVA_DISPATCH(M, P, X)                                                       \
    rtiva_search_one_impl<M, P, X>(query, q_rot, Pq, k, nprobe, sigma, distK,          \
        D, C, pca_dims, n_words, cand_stride,                                          \
        centroids, pca_centroid_proj, local_peff_arr,                                  \
        starts, lens, cand_meta, raw_data, dim_mask_arr, K_mask_arr,                   \
        KNNs, clv, tip, cand, pruned, exact)
    if (use_mask) {
        if (use_peff) {
            if (use_x0) _RTIVA_DISPATCH(true, true, true);
            else        _RTIVA_DISPATCH(true, true, false);
        } else {
            if (use_x0) _RTIVA_DISPATCH(true, false, true);
            else        _RTIVA_DISPATCH(true, false, false);
        }
    } else {
        if (use_peff) {
            if (use_x0) _RTIVA_DISPATCH(false, true, true);
            else        _RTIVA_DISPATCH(false, true, false);
        } else {
            if (use_x0) _RTIVA_DISPATCH(false, false, true);
            else        _RTIVA_DISPATCH(false, false, false);
        }
    }
#undef _RTIVA_DISPATCH
}


ResultHeap RTIVA::search(const float* query,
                         const float* q_rot, const float* Pq,
                         size_t k, size_t nprobe,
                         float sigma, float distK) const
{
    ResultHeap KNNs;
    unsigned long long clv = 0, tip = 0, cand = 0, pruned = 0, exact = 0;
    rtiva_search_one(query, q_rot, Pq, k, nprobe, sigma, distK,
                     D, C, pca_dims, n_words, cand_stride,
                     centroids, pca_centroid_proj, local_peff,
                     start, len, cand_meta, raw_data,
                     dim_mask, K_mask,
                     use_dim_mask, use_peff, use_x0,
                     KNNs, clv, tip, cand, pruned, exact);
    rtiva_stats::tot_cluster_visited += clv;
    rtiva_stats::tot_ti_pruned       += tip;
    rtiva_stats::tot_candidates      += cand;
    rtiva_stats::tot_hamming_pruned  += pruned;
    rtiva_stats::tot_exact_dist      += exact;
    return KNNs;
}


void RTIVA::search_batch(size_t n_q, const float* queries,
                         size_t k, size_t nprobe, float sigma,
                         int* labels, float* dists) const
{
    int max_t = omp_get_max_threads();
    std::vector<unsigned long long> t_clv(max_t,0), t_tip(max_t,0),
        t_cand(max_t,0), t_pruned(max_t,0), t_exact(max_t,0);

    Matrix<float> Qm(n_q, D);            std::memcpy(Qm.data, queries, n_q * D * sizeof(float));
    Matrix<float> Pf(D, D);              std::memcpy(Pf.data, pca_full, D * D * sizeof(float));
    Matrix<float> PpT(D, pca_dims);
    for (size_t i = 0; i < pca_dims; ++i)
        for (size_t j = 0; j < D; ++j)
            PpT.data[j * pca_dims + i] = pca_proj[i * D + j];
    Matrix<float> Q_rot = mul(Qm, Pf);
    Matrix<float> Q_pca = mul(Qm, PpT);

    #pragma omp parallel for schedule(dynamic, 64)
    for (int qi = 0; qi < (int)n_q; ++qi) {
        int tid = omp_get_thread_num();
        ResultHeap KNNs;
        rtiva_search_one(queries + (size_t)qi * D,
                         Q_rot.data + (size_t)qi * D,
                         Q_pca.data + (size_t)qi * pca_dims,
                         k, nprobe, sigma,
                         std::numeric_limits<float>::max(),
                         D, C, pca_dims, n_words, cand_stride,
                         centroids, pca_centroid_proj, local_peff,
                         start, len, cand_meta, raw_data,
                         dim_mask, K_mask,
                         use_dim_mask, use_peff, use_x0,
                         KNNs, t_clv[tid], t_tip[tid],
                         t_cand[tid], t_pruned[tid], t_exact[tid]);

        int written = 0;
        while (!KNNs.empty() && written < (int)k) {
            labels[(size_t)qi * k + (k - 1 - written)] = (int)KNNs.top().second;
            dists [(size_t)qi * k + (k - 1 - written)] = KNNs.top().first;
            KNNs.pop();
            written++;
        }
        for (; written < (int)k; ++written) {
            labels[(size_t)qi * k + (k - 1 - written)] = -1;
            dists [(size_t)qi * k + (k - 1 - written)] = std::numeric_limits<float>::max();
        }
    }

    for (int t = 0; t < max_t; ++t) {
        rtiva_stats::tot_cluster_visited += t_clv[t];
        rtiva_stats::tot_ti_pruned       += t_tip[t];
        rtiva_stats::tot_candidates      += t_cand[t];
        rtiva_stats::tot_hamming_pruned  += t_pruned[t];
        rtiva_stats::tot_exact_dist      += t_exact[t];
    }
}


void RTIVA::save(const char* filename) const {
    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) throw std::runtime_error("Cannot open index file for writing");

    out.write((char*)&N,           sizeof(size_t));
    out.write((char*)&D,           sizeof(size_t));
    out.write((char*)&C,           sizeof(size_t));
    out.write((char*)&pca_dims,    sizeof(size_t));
    out.write((char*)&n_words,     sizeof(size_t));
    out.write((char*)&cand_stride, sizeof(size_t));
    out.write((char*)&global_peff, sizeof(float));

    out.write((char*)centroids,         C * D            * sizeof(float));
    out.write((char*)pca_proj,          pca_dims * D     * sizeof(float));
    out.write((char*)pca_centroid_proj, C * pca_dims     * sizeof(float));
    out.write((char*)local_peff,        C                * sizeof(float));
    out.write((char*)pca_full,          D * D            * sizeof(float));
    out.write((char*)lmds_full,         D                * sizeof(float));
    out.write((char*)start,             C                * sizeof(size_t));
    out.write((char*)len,               C                * sizeof(size_t));
    out.write((char*)raw_data,          N * D            * sizeof(float));
    out.write((char*)cand_meta,         N * cand_stride);
    out.write((char*)dim_mask,          C * n_words      * sizeof(uint64_t));
    out.write((char*)K_mask,            C                * sizeof(float));

    out.close();
}

void RTIVA::load(const char* filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) throw std::runtime_error(std::string("Cannot open index: ") + filename);

    in.read((char*)&N,           sizeof(size_t));
    in.read((char*)&D,           sizeof(size_t));
    in.read((char*)&C,           sizeof(size_t));
    in.read((char*)&pca_dims,    sizeof(size_t));
    in.read((char*)&n_words,     sizeof(size_t));
    in.read((char*)&cand_stride, sizeof(size_t));
    in.read((char*)&global_peff, sizeof(float));

    std::cerr << "RTIVA load: N=" << N << " D=" << D << " C=" << C
              << " pca_dims=" << pca_dims << " cand_stride=" << cand_stride
              << " global_peff=" << global_peff << std::endl;

    centroids         = new float [C * D];
    pca_proj          = new float [pca_dims * D];
    pca_centroid_proj = new float [C * pca_dims];
    local_peff        = new float [C];
    pca_full          = new float [D * D];
    lmds_full         = new float [D];
    start             = new size_t[C];
    len               = new size_t[C];
    raw_data          = new float [N * D];
    cand_meta         = new char  [N * cand_stride];
    dim_mask          = new uint64_t[C * n_words];
    K_mask            = new float   [C];

    in.read((char*)centroids,         C * D            * sizeof(float));
    in.read((char*)pca_proj,          pca_dims * D     * sizeof(float));
    in.read((char*)pca_centroid_proj, C * pca_dims     * sizeof(float));
    in.read((char*)local_peff,        C                * sizeof(float));
    in.read((char*)pca_full,          D * D            * sizeof(float));
    in.read((char*)lmds_full,         D                * sizeof(float));
    in.read((char*)start,             C                * sizeof(size_t));
    in.read((char*)len,               C                * sizeof(size_t));
    in.read((char*)raw_data,          N * D            * sizeof(float));
    in.read((char*)cand_meta,         N * cand_stride);
    in.read((char*)dim_mask,          C * n_words      * sizeof(uint64_t));
    in.read((char*)K_mask,            C                * sizeof(float));

    in.close();
}
