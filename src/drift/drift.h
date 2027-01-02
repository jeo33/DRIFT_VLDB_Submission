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
#include <mutex>
#include <cstdlib>
#include <sys/mman.h>
#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__) && defined(__AVX512DQ__)
#include <immintrin.h>
#define DRIFT_HAVE_SIMD 1
#endif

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
    unsigned long long tot_sig_words       = 0;
    unsigned long long ck_hist[32]         = {0};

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
        tot_sig_words = 0;
        for (int i = 0; i < 32; ++i) ck_hist[i] = 0;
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

static inline void pack_signs_bf(const float* proj, uint64_t* words, size_t pca_dims) {
    size_t nw = hamming_words(pca_dims);
    memset(words, 0, nw * sizeof(uint64_t));
    for (size_t i = 0; i < pca_dims; ++i)
        words[i / 64] |= (uint64_t)(proj[i] >= 0.0f) << (i % 64);
}

static inline int hamming_dist(const uint64_t* a, const uint64_t* b, size_t nw) {
    int h = 0;
    for (size_t i = 0; i < nw; ++i)
        h += __builtin_popcountll(a[i] ^ b[i]);
    return h;
}


static inline size_t rtiva_cand_stride(size_t n_words) {
    size_t raw = 12 + n_words * 8;
    return ((raw + 31) / 32) * 32;
}

static inline uint32_t        rtiva_slot_id  (const char* p) { return *(const uint32_t*)(p +  0); }
static inline float           rtiva_slot_d2c (const char* p) { return *(const float*   )(p +  4); }
static inline float           rtiva_slot_norm(const char* p) { return *(const float*   )(p +  8); }
static inline const uint64_t* rtiva_slot_hcd (const char* p) { return  (const uint64_t*)(p + 12); }


class RTIVA {
public:
    size_t N;
    size_t D;
    size_t C;
    size_t pca_dims;
    size_t n_words;
    size_t cand_stride;

    float*   centroids;
    size_t*  start;
    size_t*  len;

    float*   pca_proj;
    float*   pca_centroid_proj;

    float*   pca_full;
    float*   lmds_full;

    char*    cand_meta;

    float*   raw_data;

    uint64_t* dim_mask;
    float*    K_mask;

    bool      use_dim_mask = false;

    bool      prog         = false;
    size_t    prefix_words = 0;
    size_t    tail_words   = 0;
    size_t    pstride      = 0;
    size_t    ck_words     = 4;
    float     sigma_add    = 0.f;
    char*     prefix       = nullptr;
    uint64_t* tail         = nullptr;
    void build_prog_layout(size_t pw);

    bool      simd       = false;
    bool      simd_pf    = true;
    bool      simd_dco   = true;
    size_t    simd_win   = 32;
    float     qmask_frac = 0.f;
    size_t    blk_stride = 0;
    char*     blk        = nullptr;
    uint32_t* sids       = nullptr;
    void build_simd_layout(size_t pw, bool huge);
    inline float simd_d2c(size_t s) const { return ((const float*)(blk + (s >> 4) * blk_stride))[s & 15]; }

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
    : N(0), D(0), C(0), pca_dims(0), n_words(0), cand_stride(0),
      centroids(nullptr), start(nullptr), len(nullptr),
      pca_proj(nullptr), pca_centroid_proj(nullptr),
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

    #pragma omp parallel for schedule(static)
    for (size_t c = 0; c < C; ++c) {
        const float* cen = centroids + c * D;
        float* out = pca_centroid_proj + c * pca_dims;
        for (size_t i = 0; i < pca_dims; ++i) {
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

    std::vector<float> gate_t_buf(D * pca_dims);
    float* gate_t = gate_t_buf.data();
    for (size_t i = 0; i < pca_dims; ++i)
        for (size_t k = 0; k < D; ++k) gate_t[k * pca_dims + i] = pca_proj[i * D + k];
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

            float* pj = proj.data();
            std::memset(pj, 0, pca_dims * sizeof(float));
            for (size_t k = 0; k < D; ++k) {
                const float rk = x[k] - cen[k];
                const float* col = gate_t + k * pca_dims;
                for (size_t i = 0; i < pca_dims; ++i) pj[i] += col[i] * rk;
            }

            float norm2 = 0;
            for (size_t i = 0; i < pca_dims; ++i) norm2 += proj[i] * proj[i];
            float norm = std::sqrt(norm2);

            char* p = cand_meta + slot * cand_stride;
            *(uint32_t*)(p +  0) = (uint32_t)orig_idx;
            *(float*   )(p +  4) = d2_xc;
            *(float*   )(p +  8) = norm;
            pack_signs(proj.data(), (uint64_t*)(p + 12), pca_dims);

            for (size_t i = 0; i < pca_dims; ++i) sum_sq[i] += proj[i] * proj[i];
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
    delete[] pca_full;
    delete[] lmds_full;
    delete[] start;
    delete[] len;
    delete[] raw_data;
    delete[] cand_meta;
    delete[] dim_mask;
    delete[] K_mask;
    free(prefix);
    free(tail);
    free(blk);
    free(sids);
}

template<bool USE_MASK>
static void rtiva_search_one_impl(
    const float* __restrict__ query,
    const float* __restrict__ q_rot,
    const float* __restrict__ Pq,
    size_t k, size_t nprobe, float sigma, float distK,
    size_t D, size_t C, size_t pca_dims, size_t n_words, size_t cand_stride,
    const float*    centroids,
    const float*    pca_centroid_proj,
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
    static thread_local std::vector<float> lut_vec;
    static thread_local float lut_K = -1.0f, lut_delta = 0.0f;
    if (lut_vec.size() != pca_dims + 1) { lut_vec.assign(pca_dims + 1, 0.0f); lut_K = -1.0f; }
    float* const cos_lut = lut_vec.data();

    static const bool NO_TI      = [](){ const char* e=getenv("RTIVA_NO_TI");      return e && e[0] && e[0]!='0'; }();
    static const bool NO_HAMMING = [](){ const char* e=getenv("RTIVA_NO_HAMMING"); return e && e[0] && e[0]!='0'; }();
    static const bool LUT_HOIST  = [](){ const char* e=getenv("DRIFT_LUT_HOIST");  return !(e && e[0]=='0'); }();

    bool lut_ready = false;
    if constexpr (!USE_MASK) {
        if (LUT_HOIST) {
            const float K_eff0  = (float)pca_dims;
            const float lpeff0  = (float)pca_dims;
            const float delta0  = sigma * (float)M_PI / (2.0f * std::sqrt(std::max(lpeff0, 1.0f)));
            if (K_eff0 != lut_K || delta0 != lut_delta) {
                const size_t lmax0  = (size_t)K_eff0;
                for (size_t h = 0; h <= lmax0; ++h) {
                    float a = (float)M_PI * h / K_eff0 - delta0;
                    cos_lut[h] = (a <= 0.0f) ? 1.0f : std::cos(a);
                }
                lut_K = K_eff0; lut_delta = delta0;
            }
            lut_ready = true;
        }
    }

    for (size_t probe_i = 0; probe_i < nprobe; ++probe_i) {
        int   c     = cdists[probe_i].second;
        float d2_qc = cdists[probe_i].first;
        float d_qc  = std::sqrt(d2_qc);

        const float* Pcl = pca_centroid_proj + c * pca_dims;
        float norm2_q = 0;
        for (size_t i = 0; i < pca_dims; ++i) {
            float v = Pq[i] - Pcl[i];
            proj_q[i] = v;
            norm2_q  += v * v;
        }
        float norm_q = std::sqrt(norm2_q);
        pack_signs_bf(proj_q.data(), qbits.data(), pca_dims);

        const uint64_t* cmask = nullptr;
        float K_eff, lpeff_c;
        if constexpr (USE_MASK) {
            cmask   = dim_mask_arr + c * n_words;
            K_eff   = K_mask_arr[c];
            lpeff_c = K_mask_arr[c];
        } else {
            K_eff   = (float)pca_dims;
            lpeff_c = (float)pca_dims;
        }
        float delta_cl = sigma * (float)M_PI / (2.0f * std::sqrt(std::max(lpeff_c, 1.0f)));
        if (!lut_ready && (K_eff != lut_K || delta_cl != lut_delta)) {
            const size_t lut_max = (size_t)K_eff;
            for (size_t h = 0; h <= lut_max; ++h) {
                float a = (float)M_PI * h / K_eff - delta_cl;
                cos_lut[h] = (a <= 0.0f) ? 1.0f : std::cos(a);
            }
            lut_K = K_eff; lut_delta = delta_cl;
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

            float cos_ub = cos_lut[H];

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

struct ProgLutCache {
    std::mutex mx;
    float  sigma = -1.f, sadd = -1.f;
    size_t pd = 0, pw = 0, ck = 0, nw = 0;
    int    nck = 0;
    std::vector<size_t> words_at, kbits, off;
    std::vector<float>  data;
};
static ProgLutCache& prog_lut_cache() { static ProgLutCache c; return c; }

static void prog_lut_build(ProgLutCache& L, float sigma, float sadd,
                           size_t pd, size_t pw, size_t ck, size_t nw) {
    L.words_at.clear(); L.kbits.clear(); L.off.clear(); L.data.clear();
    size_t w = pw;
    L.words_at.push_back(w);
    while (w < nw) { w = std::min(w + ck, nw); L.words_at.push_back(w); }
    L.nck = (int)L.words_at.size();
    if (L.nck > 32) throw std::runtime_error("prog: too many checkpoints");
    for (int i = 0; i < L.nck; ++i) {
        size_t kb = std::min<size_t>(64 * L.words_at[i], pd);
        L.kbits.push_back(kb);
        L.off.push_back(L.data.size());
        float s     = sigma + ((i < L.nck - 1) ? sadd : 0.f);
        float K_eff = (float)kb;
        float delta = s * (float)M_PI / (2.0f * std::sqrt(std::max(K_eff, 1.0f)));
        for (size_t h = 0; h <= kb; ++h) {
            float a = (float)M_PI * h / K_eff - delta;
            L.data.push_back((a <= 0.0f) ? 1.0f : std::cos(a));
        }
    }
    L.sigma = sigma; L.sadd = sadd; L.pd = pd; L.pw = pw; L.ck = ck; L.nw = nw;
    std::cerr << "[prog] checkpoints (bits):";
    for (int i = 0; i < L.nck; ++i) std::cerr << " " << L.kbits[i];
    std::cerr << "  sigma=" << sigma << " sigma_add=" << sadd << std::endl;
}

static void rtiva_search_one_prog(
    const RTIVA& R,
    const float* __restrict__ query,
    const float* __restrict__ q_rot,
    const float* __restrict__ Pq,
    size_t k, size_t nprobe, float sigma, float distK,
    ResultHeap& KNNs,
    unsigned long long& stats_cluster_visited,
    unsigned long long& stats_ti_pruned,
    unsigned long long& stats_cand,
    unsigned long long& stats_pruned,
    unsigned long long& stats_exact,
    unsigned long long& stats_sig_words)
{
    const size_t D = R.D, C = R.C, pca_dims = R.pca_dims, n_words = R.n_words;
    const size_t PW = R.prefix_words, TW = R.tail_words, PS = R.pstride, CK = R.ck_words;
    nprobe = std::min(nprobe, C);

    ProgLutCache& L = prog_lut_cache();
    {
        std::lock_guard<std::mutex> g(L.mx);
        if (L.sigma != sigma || L.sadd != R.sigma_add || L.pd != pca_dims ||
            L.pw != PW || L.ck != CK || L.nw != n_words)
            prog_lut_build(L, sigma, R.sigma_add, pca_dims, PW, CK, n_words);
    }
    const float* luts[32];
    for (int i = 0; i < L.nck; ++i) luts[i] = L.data.data() + L.off[i];
    const float* lut0 = luts[0];

    std::vector<std::pair<float,int>> cdists(C);
    for (size_t c = 0; c < C; ++c)
        cdists[c] = std::make_pair(
            rtiva_sqr_dist(query, R.centroids + c * D, (int)D), (int)c);
    std::partial_sort(cdists.begin(), cdists.begin() + (int)nprobe, cdists.end());

    std::vector<float>    proj_q(pca_dims);
    std::vector<uint64_t> qbits(n_words);
    unsigned long long ck_hist[32] = {0};

    for (size_t probe_i = 0; probe_i < nprobe; ++probe_i) {
        int   c     = cdists[probe_i].second;
        float d2_qc = cdists[probe_i].first;
        float d_qc  = std::sqrt(d2_qc);

        const float* Pcl = R.pca_centroid_proj + c * pca_dims;
        float norm2_q = 0;
        for (size_t i = 0; i < pca_dims; ++i) {
            float v = Pq[i] - Pcl[i];
            proj_q[i] = v;
            norm2_q  += v * v;
        }
        float norm_q = std::sqrt(norm2_q);
        pack_signs(proj_q.data(), qbits.data(), pca_dims);

        float d_k   = (distK < std::numeric_limits<float>::max())
                      ? std::sqrt(distK) : std::numeric_limits<float>::max();
        float lo_d2 = std::max(0.0f, d_qc - d_k);  lo_d2 *= lo_d2;
        float hi_d  = d_qc + d_k;
        float hi_d2 = hi_d * hi_d;

        size_t base = R.start[c];
        size_t sz   = R.len[c];
        stats_cluster_visited += sz;
        const char* P = R.prefix + base * PS;

        size_t jlo = 0, jhi = sz;
        while (jlo < jhi) {
            size_t m = (jlo + jhi) / 2;
            if (*(const float*)(P + m * PS) < lo_d2) jlo = m + 1;
            else jhi = m;
        }

        size_t entered = 0, j;
        for (j = jlo; j < sz; ++j) {
            const char* p = P + j * PS;
            float d2c = *(const float*)p;
            if (d2c > hi_d2) break;
            entered++;
            stats_cand++;

            float nx = *(const float*)(p + 4);
            const uint64_t* xb = (const uint64_t*)(p + 16);
            int H = 0;
            for (size_t w = 0; w < PW; ++w)
                H += __builtin_popcountll(qbits[w] ^ xb[w]);
            float cos_ub = lut0[H];
            float d2_lb  = norm2_q + nx * nx - 2.0f * norm_q * nx * cos_ub;
            if (d2_lb > distK) {
                stats_pruned++; ck_hist[0]++; stats_sig_words += PW;
                continue;
            }
            bool   dead = false;
            size_t w    = 0;
            if (TW) {
                const uint64_t* tb = R.tail + (base + j) * TW;
                int ci = 1;
                while (w < TW) {
                    size_t wend = std::min(w + CK, TW);
                    for (; w < wend; ++w)
                        H += __builtin_popcountll(qbits[PW + w] ^ tb[w]);
                    cos_ub = luts[ci][H];
                    d2_lb  = norm2_q + nx * nx - 2.0f * norm_q * nx * cos_ub;
                    if (d2_lb > distK) { dead = true; ck_hist[ci]++; break; }
                    ++ci;
                }
            }
            stats_sig_words += PW + w;
            if (dead) { stats_pruned++; continue; }

            stats_exact++;
            size_t slot = base + j;
            float tmp = dade::dist_comp(distK,
                                        (void*)(R.raw_data + slot * D),
                                        (void*)q_rot, 0.0f, 0);
            if (tmp >= 0) {
                KNNs.emplace(tmp, (int)*(const uint32_t*)(p + 8));
                if (KNNs.size() > k) KNNs.pop();
                if (KNNs.size() == k && KNNs.top().first < distK) {
                    distK = KNNs.top().first;
                    d_k   = std::sqrt(distK);
                    hi_d  = d_qc + d_k;
                    hi_d2 = hi_d * hi_d;
                }
            }
        }
        stats_ti_pruned += (sz - entered);
    }
    for (int i = 0; i < 32; ++i) rtiva_stats::ck_hist[i] += ck_hist[i];
}

#ifdef DRIFT_HAVE_SIMD
static inline float drift_l2_avx512(const float* a, const float* b, size_t D) {
    __m512 s = _mm512_setzero_ps(); size_t i = 0;
    for (; i + 16 <= D; i += 16) {
        __m512 t = _mm512_sub_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i));
        s = _mm512_fmadd_ps(t, t, s);
    }
    if (i < D) {
        __mmask16 m = (__mmask16)((1u << (D - i)) - 1);
        __m512 t = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i));
        s = _mm512_fmadd_ps(t, t, s);
    }
    return _mm512_reduce_add_ps(s);
}

static inline float drift_dco_avx512(float dis, const float* d, const float* q, int D,
                                     const float* rat, unsigned long long& dims) {
    float res = 0; int i = 0, k = 0;
    while (i + 32 <= D) {
        __m512 t0 = _mm512_sub_ps(_mm512_loadu_ps(d + i),      _mm512_loadu_ps(q + i));
        __m512 t1 = _mm512_sub_ps(_mm512_loadu_ps(d + i + 16), _mm512_loadu_ps(q + i + 16));
        res += _mm512_reduce_add_ps(_mm512_fmadd_ps(t1, t1, _mm512_mul_ps(t0, t0)));
        i += 32; ++k;
        if (res >= dis * rat[k]) { dims += i; return -1.0f; }
    }
    if (i < D) {
        __m512 s = _mm512_setzero_ps(); int n = D - i;
        if (n >= 16) {
            __m512 t = _mm512_sub_ps(_mm512_loadu_ps(d + i), _mm512_loadu_ps(q + i));
            s = _mm512_mul_ps(t, t); i += 16; n -= 16;
        }
        if (n) {
            __mmask16 m = (__mmask16)((1u << n) - 1);
            __m512 t = _mm512_sub_ps(_mm512_maskz_loadu_ps(m, d + i), _mm512_maskz_loadu_ps(m, q + i));
            s = _mm512_fmadd_ps(t, t, s);
        }
        res += _mm512_reduce_add_ps(s); ++k;
        if (res >= dis * rat[k]) { dims += D; return -1.0f; }
    }
    dims += D;
    return res;
}

struct QMaskLut {
    std::mutex mx; float sigma = -1.f, sadd = -1.f, frac = -1.f; size_t pd = 0, pw = 0, ck = 0;
    std::vector<size_t> off; std::vector<int> seg_b0, seg_b1, seg_keep; std::vector<float> data;
};
static QMaskLut& qmask_lut_cache() { static QMaskLut q; return q; }
static double qm_phi_inv(double p) {
    double lo = -10, hi = 10;
    for (int i = 0; i < 80; ++i) { double mid = 0.5 * (lo + hi); if (0.5 * std::erfc(-mid / std::sqrt(2.0)) < p) lo = mid; else hi = mid; }
    return 0.5 * (lo + hi);
}
static void qmask_lut_build(QMaskLut& Q, float sigma, float sadd, float frac, const std::vector<size_t>& kbits, size_t pd, size_t pw, size_t ck) {
    Q.off.clear(); Q.seg_b0.clear(); Q.seg_b1.clear(); Q.seg_keep.clear(); Q.data.clear();
    const int nck = (int)kbits.size(), G = 4096; int m = 0;
    std::vector<double> z, mu(G);
    for (int i = 0; i < nck; ++i) {
        const int b0 = i ? (int)kbits[i - 1] : 0, b1 = (int)kbits[i], sz = b1 - b0;
        int drop = (int)(frac * sz + 0.5f); drop = std::max(0, std::min(drop, sz - 1));
        Q.seg_b0.push_back(b0); Q.seg_b1.push_back(b1); Q.seg_keep.push_back(sz - drop); m += sz - drop;
        const int kb = b1;
        z.resize(m);
        for (int j = 0; j < m; ++j) z[j] = qm_phi_inv(0.5 + 0.5 * ((kb - m + j + 0.5) / (double)kb));
        for (int g = 0; g < G; ++g) {
            const double th = (g + 0.5) * M_PI / G, ct = std::cos(th) / std::sin(th); double a = 0;
            for (int j = 0; j < m; ++j) a += 0.5 * std::erfc(z[j] * ct / std::sqrt(2.0));
            mu[g] = a;
        }
        const double slack = (sigma + (i < nck - 1 ? sadd : 0.f)) * std::sqrt((double)m) / 2.0;
        Q.off.push_back(Q.data.size());
        for (int H = 0; H <= kb; ++H) {
            const double target = std::min(H, m) - slack;
            if (target <= mu[0]) { Q.data.push_back(1.0f); continue; }
            int lo = 0, hi = G - 1;
            while (lo < hi) { int mid = (lo + hi + 1) / 2; if (mu[mid] <= target) lo = mid; else hi = mid - 1; }
            Q.data.push_back((float)std::cos((lo + 0.5) * M_PI / G));
        }
    }
    Q.sigma = sigma; Q.sadd = sadd; Q.frac = frac; Q.pd = pd; Q.pw = pw; Q.ck = ck;
    std::cerr << "[qmask] frac=" << frac << " kept per segment:";
    for (int i = 0; i < nck; ++i) std::cerr << " " << Q.seg_keep[i] << "/" << (Q.seg_b1[i] - Q.seg_b0[i]);
    std::cerr << "  sigma=" << sigma << " sigma_add=" << sadd << std::endl;
}

struct SimdDcoTab { std::mutex mx; int D = 0; std::vector<float> rat; };
static SimdDcoTab& simd_dco_tab() { static SimdDcoTab t; return t; }

static void rtiva_search_one_simd(
    const RTIVA& R,
    const float* __restrict__ query,
    const float* __restrict__ q_rot,
    const float* __restrict__ Pq,
    size_t k, size_t nprobe, float sigma, float distK,
    ResultHeap& KNNs,
    unsigned long long& stats_cluster_visited,
    unsigned long long& stats_ti_pruned,
    unsigned long long& stats_cand,
    unsigned long long& stats_pruned,
    unsigned long long& stats_exact,
    unsigned long long& stats_sig_words)
{
    const size_t D = R.D, C = R.C, pca_dims = R.pca_dims, n_words = R.n_words;
    const size_t PW = R.prefix_words, TW = R.tail_words, CK = R.ck_words, BS = R.blk_stride, WIN = R.simd_win;
    nprobe = std::min(nprobe, C);

    ProgLutCache& L = prog_lut_cache();
    {
        std::lock_guard<std::mutex> g(L.mx);
        if (L.sigma != sigma || L.sadd != R.sigma_add || L.pd != pca_dims ||
            L.pw != PW || L.ck != CK || L.nw != n_words)
            prog_lut_build(L, sigma, R.sigma_add, pca_dims, PW, CK, n_words);
    }
    const float* luts[32];
    for (int i = 0; i < L.nck; ++i) luts[i] = L.data.data() + L.off[i];
    const float* lut0 = luts[0];

    const bool QM = R.qmask_frac > 0.f;
    const float* lutgs[32];
    for (int i = 0; i < L.nck; ++i) lutgs[i] = luts[i];
    QMaskLut& QL = qmask_lut_cache();
    if (QM) {
        std::lock_guard<std::mutex> g(QL.mx);
        if (QL.sigma != sigma || QL.sadd != R.sigma_add || QL.frac != R.qmask_frac || QL.pd != pca_dims || QL.pw != PW || QL.ck != CK)
            qmask_lut_build(QL, sigma, R.sigma_add, R.qmask_frac, L.kbits, pca_dims, PW, CK);
        for (int i = 0; i < L.nck; ++i) lutgs[i] = QL.data.data() + QL.off[i];
    }
    const float* lutg = lutgs[0];
    std::vector<uint64_t> qmask(n_words, ~uint64_t(0));
    std::vector<float> qabs(pca_dims + 16, 0.f), qtmp(pca_dims + 16, 0.f);

    SimdDcoTab& T = simd_dco_tab();
    {
        std::lock_guard<std::mutex> g(T.mx);
        if (T.D != (int)D || T.rat.empty()) {
            int nch = ((int)D + 31) / 32;
            T.rat.assign(nch + 2, 1.0f);
            for (int c = 1; c <= nch; ++c) { int ii = std::min(32 * c, (int)D); T.rat[c] = dade::ratio((int)D, ii); }
            T.D = (int)D;
        }
    }
    const float* rat = T.rat.data();

    std::vector<std::pair<float,int>> cdists(C);
    for (size_t c = 0; c < C; ++c)
        cdists[c] = std::make_pair(drift_l2_avx512(query, R.centroids + c * D, D), (int)c);
    std::partial_sort(cdists.begin(), cdists.begin() + (int)nprobe, cdists.end());

    std::vector<uint64_t> qbits(n_words);
    const size_t SVCAP = WIN * 16 + 16;
    std::vector<uint32_t> sv_slot(SVCAP); std::vector<int32_t> sv_H(SVCAP);
    std::vector<float> sv_nx(SVCAP), sv_d2c(SVCAP);
    unsigned long long ck_hist[32] = {0};
    unsigned long long dims = 0;
    const __m512i lane = _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
    const int pf_lines = (int)std::min<size_t>(4, (D * 4 + 63) / 64);

    for (size_t probe_i = 0; probe_i < nprobe; ++probe_i) {
        int   c     = cdists[probe_i].second;
        float d2_qc = cdists[probe_i].first;
        float d_qc  = std::sqrt(d2_qc);

        const float* Pcl = R.pca_centroid_proj + c * pca_dims;
        std::fill(qbits.begin(), qbits.end(), 0);
        __m512 acc = _mm512_setzero_ps(); size_t i = 0;
        for (; i + 16 <= pca_dims; i += 16) {
            __m512 v = _mm512_sub_ps(_mm512_loadu_ps(Pq + i), _mm512_loadu_ps(Pcl + i));
            acc = _mm512_fmadd_ps(v, v, acc);
            if (QM) _mm512_storeu_ps(qabs.data() + i, _mm512_abs_ps(v));
            uint64_t m = _mm512_cmp_ps_mask(v, _mm512_setzero_ps(), _CMP_GE_OQ);
            qbits[i >> 6] |= m << (i & 63);
        }
        if (i < pca_dims) {
            __mmask16 lm = (__mmask16)((1u << (pca_dims - i)) - 1);
            __m512 v = _mm512_sub_ps(_mm512_maskz_loadu_ps(lm, Pq + i), _mm512_maskz_loadu_ps(lm, Pcl + i));
            acc = _mm512_fmadd_ps(v, v, acc);
            if (QM) _mm512_mask_storeu_ps(qabs.data() + i, lm, _mm512_abs_ps(v));
            uint64_t m = _mm512_mask_cmp_ps_mask(lm, v, _mm512_setzero_ps(), _CMP_GE_OQ);
            qbits[i >> 6] |= m << (i & 63);
        }
        float norm2_q = _mm512_reduce_add_ps(acc);
        float norm_q  = std::sqrt(norm2_q);
        if (QM) {
            const float hi0 = 4.0f * norm_q / std::sqrt((float)pca_dims);
            for (size_t sgi = 0; sgi < QL.seg_keep.size(); ++sgi) {
                const size_t j0 = (size_t)QL.seg_b0[sgi] / 16, j1 = ((size_t)QL.seg_b1[sgi] + 15) / 16;
                const int target = QL.seg_keep[sgi];
                auto kept = [&](float t) {
                    const __m512 vt = _mm512_set1_ps(t); int cnt = 0;
                    for (size_t j = j0; j < j1; ++j) {
                        const uint64_t mk = _mm512_cmp_ps_mask(_mm512_loadu_ps(qabs.data() + 16 * j), vt, _CMP_GT_OQ);
                        qmask[j >> 2] = ((j & 3) == 0) ? mk : (qmask[j >> 2] | (mk << ((16 * j) & 63)));
                        cnt += _mm_popcnt_u32((unsigned)mk);
                    }
                    return cnt;
                };
                if (target >= QL.seg_b1[sgi] - QL.seg_b0[sgi]) { kept(-1.0f); continue; }
                float lo = 0.f, hi = hi0;
                if (kept(hi) > target) hi = norm_q * 1.0001f + 1e-30f;
                for (int it = 0; it < 26; ++it) {
                    const float mid = 0.5f * (lo + hi); const int cnt = kept(mid);
                    if (cnt == target) break;
                    if (cnt > target) lo = mid; else hi = mid;
                }
            }
        }

        float d_k   = (distK < std::numeric_limits<float>::max())
                      ? std::sqrt(distK) : std::numeric_limits<float>::max();
        float lo_d2 = std::max(0.0f, d_qc - d_k);  lo_d2 *= lo_d2;
        float hi_d  = d_qc + d_k;
        float hi_d2 = hi_d * hi_d;

        size_t base = R.start[c];
        size_t sz   = R.len[c];
        stats_cluster_visited += sz;
        if (sz == 0) continue;

        size_t jlo = 0, jhi = sz;
        while (jlo < jhi) {
            size_t m = (jlo + jhi) / 2;
            if (R.simd_d2c(base + m) < lo_d2) jlo = m + 1;
            else jhi = m;
        }
        size_t entered = 0;
        if (jlo < sz) {
            const size_t s0 = base + jlo, s1 = base + sz;
            size_t b = s0 >> 4; const size_t bend = (s1 - 1) >> 4;
            const __m512i v_s0 = _mm512_set1_epi32((int)(uint32_t)s0), v_s1 = _mm512_set1_epi32((int)(uint32_t)s1);
            const __m512 v_n2q = _mm512_set1_ps(norm2_q), v_2nq = _mm512_set1_ps(2.0f * norm_q);
            bool done = false;
            while (b <= bend && !done) {
                const size_t bw = std::min(bend, b + WIN - 1);
                const __m512 v_hi = _mm512_set1_ps(hi_d2), v_dk = _mm512_set1_ps(distK);
                size_t ns = 0; bool hit_hi = false;
                for (; b <= bw; ++b) {
                    const char* B = R.blk + b * BS;
                    const __m512 d2c = _mm512_load_ps((const float*)B);
                    const __m512 nx  = _mm512_load_ps((const float*)(B + 64));
                    const __m512i slot = _mm512_add_epi32(_mm512_set1_epi32((int)(uint32_t)(b << 4)), lane);
                    const __mmask16 in_cl = _mm512_cmpge_epu32_mask(slot, v_s0) & _mm512_cmplt_epu32_mask(slot, v_s1);
                    const __mmask16 m = _mm512_mask_cmp_ps_mask(in_cl, d2c, v_hi, _CMP_LE_OQ);
                    if (in_cl & ~m) hit_hi = true;
                    if (m) {
                        __m512i h0 = _mm512_setzero_si512(), h1 = _mm512_setzero_si512();
                        const char* W = B + 128;
                        for (size_t w = 0; w < PW; ++w, W += 128) {
                            const __m512i q = _mm512_set1_epi64((long long)qbits[w]), qm = _mm512_set1_epi64((long long)qmask[w]);
                            h0 = _mm512_add_epi64(h0, _mm512_popcnt_epi64(_mm512_and_si512(_mm512_xor_si512(_mm512_load_si512((const void*)W), q), qm)));
                            h1 = _mm512_add_epi64(h1, _mm512_popcnt_epi64(_mm512_and_si512(_mm512_xor_si512(_mm512_load_si512((const void*)(W + 64)), q), qm)));
                        }
                        const __m512i Hv = _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(h0)), _mm512_cvtepi64_epi32(h1), 1);
                        const __m512 cosv = _mm512_i32gather_ps(Hv, lutg, 4);
                        const __m512 lb = _mm512_sub_ps(_mm512_add_ps(v_n2q, _mm512_mul_ps(nx, nx)),
                                                        _mm512_mul_ps(_mm512_mul_ps(v_2nq, nx), cosv));
                        const __mmask16 keep = _mm512_mask_cmp_ps_mask(m, lb, v_dk, _CMP_LE_OQ);
                        const unsigned nm = (unsigned)_mm_popcnt_u32(m), nk = (unsigned)_mm_popcnt_u32(keep);
                        entered += nm; stats_pruned += (nm - nk); ck_hist[0] += (nm - nk);
                        if (keep) {
                            _mm512_mask_compressstoreu_epi32(sv_slot.data() + ns, keep, slot);
                            _mm512_mask_compressstoreu_epi32(sv_H.data()    + ns, keep, Hv);
                            _mm512_mask_compressstoreu_ps  (sv_nx.data()   + ns, keep, nx);
                            _mm512_mask_compressstoreu_ps  (sv_d2c.data()  + ns, keep, d2c);
                            if (R.simd_pf) {
                                for (unsigned t = 0; t < nk; ++t) {
                                    const size_t s = sv_slot[ns + t];
                                    const char* rp = (const char*)(R.raw_data + s * D);
                                    for (int pl = 0; pl < pf_lines; ++pl) _mm_prefetch(rp + 64 * pl, _MM_HINT_T0);
                                    if (TW) _mm_prefetch((const char*)(R.tail + s * TW), _MM_HINT_T0);
                                }
                            }
                            ns += nk;
                        }
                    }
                    if (hit_hi) { ++b; break; }
                }
                for (size_t t = 0; t < ns; ++t) {
                    if (sv_d2c[t] > hi_d2) { done = true; entered -= (ns - t); break; }
                    const float nx = sv_nx[t];
                    int Hs = sv_H[t];
                    float cos_ub = lutg[Hs];
                    float d2_lb  = norm2_q + nx * nx - 2.0f * norm_q * nx * cos_ub;
                    if (d2_lb > distK) { stats_pruned++; ck_hist[0]++; continue; }
                    const size_t slot = sv_slot[t];
                    bool dead = false; size_t w = 0;
                    if (TW) {
                        const uint64_t* tb = R.tail + slot * TW;
                        int ci = 1;
                        while (w < TW) {
                            size_t wend = std::min(w + CK, TW);
                            for (; w < wend; ++w)
                                Hs += __builtin_popcountll((qbits[PW + w] ^ tb[w]) & qmask[PW + w]);
                            cos_ub = lutgs[ci][Hs];
                            d2_lb  = norm2_q + nx * nx - 2.0f * norm_q * nx * cos_ub;
                            if (d2_lb > distK) { dead = true; ck_hist[ci]++; break; }
                            ++ci;
                        }
                        stats_sig_words += w;
                    }
                    if (dead) { stats_pruned++; continue; }
                    stats_exact++;
                    float tmp = R.simd_dco
                        ? drift_dco_avx512(distK, R.raw_data + slot * D, q_rot, (int)D, rat, dims)
                        : dade::dist_comp(distK, (void*)(R.raw_data + slot * D), (void*)q_rot, 0.0f, 0);
                    if (tmp >= 0) {
                        KNNs.emplace(tmp, (int)R.sids[slot]);
                        if (KNNs.size() > k) KNNs.pop();
                        if (KNNs.size() == k && KNNs.top().first < distK) {
                            distK = KNNs.top().first;
                            d_k   = std::sqrt(distK);
                            hi_d  = d_qc + d_k;
                            hi_d2 = hi_d * hi_d;
                        }
                    }
                }
                if (hit_hi) done = true;
            }
        }
        stats_cand      += entered;
        stats_sig_words += entered * PW;
        stats_ti_pruned += (sz - entered);
    }
#ifdef COUNT_DIMENSION
    if (R.simd_dco) dade::tot_dimension += dims;
#endif
    for (int i = 0; i < 32; ++i) rtiva_stats::ck_hist[i] += ck_hist[i];
}
#endif

static inline void rtiva_search_one(
    const float* __restrict__ query,
    const float* __restrict__ q_rot,
    const float* __restrict__ Pq,
    size_t k, size_t nprobe, float sigma, float distK,
    size_t D, size_t C, size_t pca_dims, size_t n_words, size_t cand_stride,
    const float*    centroids,
    const float*    pca_centroid_proj,
    const size_t*   starts,
    const size_t*   lens,
    const char*     cand_meta,
    const float*    raw_data,
    const uint64_t* dim_mask_arr,
    const float*    K_mask_arr,
    bool use_mask,
    ResultHeap& KNNs,
    unsigned long long& clv, unsigned long long& tip,
    unsigned long long& cand, unsigned long long& pruned,
    unsigned long long& exact)
{
#define _RTIVA_DISPATCH(M)                                                             \
    rtiva_search_one_impl<M>(query, q_rot, Pq, k, nprobe, sigma, distK,               \
        D, C, pca_dims, n_words, cand_stride,                                          \
        centroids, pca_centroid_proj,                                                  \
        starts, lens, cand_meta, raw_data, dim_mask_arr, K_mask_arr,                   \
        KNNs, clv, tip, cand, pruned, exact)
    if (use_mask) _RTIVA_DISPATCH(true);
    else          _RTIVA_DISPATCH(false);
#undef _RTIVA_DISPATCH
}


ResultHeap RTIVA::search(const float* query,
                         const float* q_rot, const float* Pq,
                         size_t k, size_t nprobe,
                         float sigma, float distK) const
{
    ResultHeap KNNs;
    unsigned long long clv = 0, tip = 0, cand = 0, pruned = 0, exact = 0;
#ifdef DRIFT_HAVE_SIMD
    if (simd) {
        unsigned long long sigw = 0;
        rtiva_search_one_simd(*this, query, q_rot, Pq, k, nprobe, sigma, distK,
                              KNNs, clv, tip, cand, pruned, exact, sigw);
        rtiva_stats::tot_sig_words += sigw;
    } else
#endif
    if (prog) {
        unsigned long long sigw = 0;
        rtiva_search_one_prog(*this, query, q_rot, Pq, k, nprobe, sigma, distK,
                              KNNs, clv, tip, cand, pruned, exact, sigw);
        rtiva_stats::tot_sig_words += sigw;
    } else {
    rtiva_search_one(query, q_rot, Pq, k, nprobe, sigma, distK,
                     D, C, pca_dims, n_words, cand_stride,
                     centroids, pca_centroid_proj,
                     start, len, cand_meta, raw_data,
                     dim_mask, K_mask,
                     use_dim_mask,
                     KNNs, clv, tip, cand, pruned, exact);
    }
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
    if (prog || simd) throw std::runtime_error("prog/simd layout: search_batch not supported");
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
                         centroids, pca_centroid_proj,
                         start, len, cand_meta, raw_data,
                         dim_mask, K_mask,
                         use_dim_mask,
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

    out.write((char*)centroids,         C * D            * sizeof(float));
    out.write((char*)pca_proj,          pca_dims * D     * sizeof(float));
    out.write((char*)pca_centroid_proj, C * pca_dims     * sizeof(float));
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

    std::cerr << "RTIVA load: N=" << N << " D=" << D << " C=" << C
              << " pca_dims=" << pca_dims << " cand_stride=" << cand_stride << std::endl;

    centroids         = new float [C * D];
    pca_proj          = new float [pca_dims * D];
    pca_centroid_proj = new float [C * pca_dims];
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
    in.read((char*)pca_full,          D * D            * sizeof(float));
    in.read((char*)lmds_full,         D                * sizeof(float));
    in.read((char*)start,             C                * sizeof(size_t));
    in.read((char*)len,               C                * sizeof(size_t));
    in.read((char*)raw_data,          N * D            * sizeof(float));
    in.read((char*)cand_meta,         N * cand_stride);
    in.read((char*)dim_mask,          C * n_words      * sizeof(uint64_t));
    in.read((char*)K_mask,            C                * sizeof(float));

    in.close();

    if (const char* e = getenv("DRIFT_PROG")) {
        if (e[0] && e[0] != '0') {
            size_t pw = 6;
            if (const char* s = getenv("DRIFT_PROG_PW")) pw = (size_t)atoi(s);
            if (const char* s = getenv("DRIFT_PROG_CK")) ck_words = (size_t)atoi(s);
            if (const char* s = getenv("DRIFT_PROG_SIGMA_ADD")) sigma_add = (float)atof(s);
            if (pw < 1) pw = 1;
            if (ck_words < 1) ck_words = 1;
            build_prog_layout(pw);
        }
    }
    if (const char* e = getenv("DRIFT_SIMD")) {
        if (e[0] && e[0] != '0') {
#ifdef DRIFT_HAVE_SIMD
            size_t pw = (n_words <= 8) ? n_words : 6;
            if (const char* s = getenv("DRIFT_PROG_PW")) pw = (size_t)atoi(s);
            if (const char* s = getenv("DRIFT_PROG_CK")) ck_words = (size_t)atoi(s);
            if (const char* s = getenv("DRIFT_PROG_SIGMA_ADD")) sigma_add = (float)atof(s);
            if (const char* s = getenv("DRIFT_SIMD_WIN")) simd_win = (size_t)atoi(s);
            if (const char* s = getenv("DRIFT_SIMD_PF"))  simd_pf  = (s[0] != '0');
            if (const char* s = getenv("DRIFT_SIMD_DCO")) simd_dco = (s[0] != '0');
            if (const char* s = getenv("DRIFT_QMASK"))    qmask_frac = (float)atof(s);
            bool huge = true; if (const char* s = getenv("DRIFT_HUGE")) huge = (s[0] != '0');
            if (pw < 1) pw = 1;
            if (ck_words < 1) ck_words = 1;
            if (simd_win < 1) simd_win = 1;
            build_simd_layout(pw, huge);
            if (qmask_frac > 0.f) std::cerr << "[qmask] frac=" << qmask_frac << std::endl;
#else
            std::cerr << "DRIFT_SIMD requested but this binary has no AVX-512 VPOPCNTDQ support; using the scalar path" << std::endl;
#endif
        }
    }
}

void RTIVA::build_simd_layout(size_t pw, bool huge) {
    prefix_words = std::min(pw, n_words);
    tail_words   = n_words - prefix_words;
    blk_stride   = 128 + 128 * prefix_words;
    const size_t nblk = (N + 15) / 16 + 2;
    const size_t HP = (size_t)2 << 20;
    void* bp = nullptr;
    size_t bbytes = ((nblk * blk_stride + HP - 1) / HP) * HP;
    if (posix_memalign(&bp, HP, bbytes) != 0) throw std::bad_alloc();
    if (huge) madvise(bp, bbytes, MADV_HUGEPAGE);
    blk = (char*)bp;
    void* ip = nullptr;
    if (posix_memalign(&ip, 64, (N + 64) * sizeof(uint32_t)) != 0) throw std::bad_alloc();
    sids = (uint32_t*)ip;
    if (tail_words) {
        void* tp = nullptr;
        size_t tbytes = ((N * tail_words * 8 + HP - 1) / HP) * HP;
        if (posix_memalign(&tp, HP, tbytes) != 0) throw std::bad_alloc();
        if (huge) madvise(tp, tbytes, MADV_HUGEPAGE);
        tail = (uint64_t*)tp;
    }
    if (huge) {
        uintptr_t a = ((uintptr_t)raw_data + HP - 1) & ~(uintptr_t)(HP - 1);
        uintptr_t z = ((uintptr_t)raw_data + N * D * sizeof(float)) & ~(uintptr_t)(HP - 1);
        if (z > a) madvise((void*)a, z - a, MADV_HUGEPAGE);
    }
    #pragma omp parallel for schedule(static)
    for (long b = 0; b < (long)nblk; ++b) {
        char* Bp = blk + (size_t)b * blk_stride;
        std::memset(Bp, 0, blk_stride);
        for (int l = 0; l < 16; ++l) ((float*)Bp)[l] = std::numeric_limits<float>::infinity();
        for (int l = 0; l < 16; ++l) {
            size_t s = (size_t)b * 16 + l;
            if (s >= N) break;
            const char* src = cand_meta + s * cand_stride;
            ((float*)Bp)[l]        = rtiva_slot_d2c(src);
            ((float*)(Bp + 64))[l] = rtiva_slot_norm(src);
            sids[s]                = rtiva_slot_id(src);
            const uint64_t* w = rtiva_slot_hcd(src);
            for (size_t kk = 0; kk < prefix_words; ++kk) ((uint64_t*)(Bp + 128 + kk * 128))[l] = w[kk];
            if (tail_words) std::memcpy(tail + s * tail_words, w + prefix_words, tail_words * 8);
        }
    }
    simd = true;
    std::cerr << "RTIVA simd layout: blocks of 16, prefix_words=" << prefix_words << " tail_words=" << tail_words
              << " blk_stride=" << blk_stride << " (" << blk_stride / 16 << " B/candidate) win=" << simd_win
              << " pf=" << simd_pf << " dco=" << simd_dco << " huge=" << huge
              << " ck_words=" << ck_words << " sigma_add=" << sigma_add << std::endl;
}

void RTIVA::build_prog_layout(size_t pw) {
    prefix_words = std::min(pw, n_words);
    tail_words   = n_words - prefix_words;
    pstride      = ((16 + 8 * prefix_words + 15) / 16) * 16;
    void* pp = nullptr;
    if (posix_memalign(&pp, 64, std::max<size_t>(N * pstride, 64)) != 0) throw std::bad_alloc();
    prefix = (char*)pp;
    if (tail_words) {
        void* tp = nullptr;
        if (posix_memalign(&tp, 64, std::max<size_t>(N * tail_words * 8, 64)) != 0) throw std::bad_alloc();
        tail = (uint64_t*)tp;
    }
    #pragma omp parallel for schedule(static)
    for (long s = 0; s < (long)N; ++s) {
        const char* src = cand_meta + (size_t)s * cand_stride;
        char* dst = prefix + (size_t)s * pstride;
        std::memset(dst, 0, pstride);
        *(float*   )(dst + 0) = rtiva_slot_d2c(src);
        *(float*   )(dst + 4) = rtiva_slot_norm(src);
        *(uint32_t*)(dst + 8) = rtiva_slot_id(src);
        const uint64_t* w = rtiva_slot_hcd(src);
        std::memcpy(dst + 16, w, prefix_words * 8);
        if (tail_words)
            std::memcpy(tail + (size_t)s * tail_words, w + prefix_words, tail_words * 8);
    }
    prog = true;
    std::cerr << "RTIVA prog layout: prefix_words=" << prefix_words
              << " tail_words=" << tail_words << " pstride=" << pstride
              << " ck_words=" << ck_words << " sigma_add=" << sigma_add << std::endl;
}
