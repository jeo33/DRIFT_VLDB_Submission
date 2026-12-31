#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace trim_dade {
inline bool enabled = false;
inline size_t D = 0;
inline unsigned delta_d = 32;
inline std::vector<float> P;
inline std::vector<double> cdf;
inline std::vector<float> eps;
inline std::vector<float> rbase;
inline thread_local std::vector<float> rquery;
inline unsigned long long tot_tests = 0, tot_rejects = 0, tot_dims = 0;
inline unsigned long long all_tests = 0, all_rejects = 0, all_dims = 0;
inline void report(long nprobe) {
    unsigned long long t = tot_tests, r = tot_rejects, d = tot_dims; all_tests += t; all_rejects += r; all_dims += d; tot_tests = tot_rejects = tot_dims = 0;
    if (enabled) { fprintf(stderr, "[dade] nprobe %ld tests %llu rejected %llu (%.4f %%) mean dims %.4f of %zu dims_total %llu\n", nprobe, t, r, t ? 100.0 * r / t : 0.0, t ? (double) d / t : 0.0, D, d); fflush(stderr); }
}

inline std::vector<float> read_fvecs(const std::string& p, size_t& n, size_t& d) {
    FILE* f = fopen(p.c_str(), "rb"); if (!f) { perror(p.c_str()); exit(1); }
    int dd = 0; if (fread(&dd, 4, 1, f) != 1) { fprintf(stderr, "bad %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET); d = (size_t) dd; n = (size_t) sz / (4 + 4 * d);
    std::vector<float> v(n * d);
    for (size_t i = 0; i < n; i++) { if (fread(&dd, 4, 1, f) != 1 || fread(v.data() + i * d, 4, d, f) != d) { fprintf(stderr, "bad %s\n", p.c_str()); exit(1); } }
    fclose(f); return v;
}

inline void init_from_env(size_t dim) {
    const char* dir = getenv("TRIM_DADE_DIR");
    if (!dir) return;
    D = dim; size_t n, d;
    P = read_fvecs(std::string(dir) + "/P.fvecs", n, d);
    if (n != D || d != D) { fprintf(stderr, "[dade] P.fvecs must be %zux%zu, got %zux%zu\n", D, D, n, d); exit(1); }
    std::vector<float> L = read_fvecs(std::string(dir) + "/LMD.fvecs", n, d);
    std::vector<float> E = read_fvecs(std::string(dir) + "/E/0.10.fvecs", n, d);
    if (L.size() != D || E.size() != D) { fprintf(stderr, "[dade] LMD/E size mismatch\n"); exit(1); }
    cdf.assign(D + 1, 0.0); for (size_t i = 0; i < D; i++) cdf[i + 1] = cdf[i] + L[i];
    eps.assign(D + 1, 0.f); eps[0] = 1e10f; for (size_t i = 0; i < D; i++) eps[i + 1] = E[i];
    if (const char* dd = getenv("TRIM_DADE_DELTA_D")) delta_d = (unsigned) atoi(dd);
    enabled = true;
    fprintf(stderr, "[dade] Tribase+DADE+: DADE global-PCA early exit from %s, D=%zu, delta_d=%u\n", dir, D, delta_d);
}

inline void rotate(const float* x, float* out) {
    for (size_t c = 0; c < D; c++) { double s = 0; for (size_t r = 0; r < D; r++) s += (double) x[r] * P[r * D + c]; out[c] = (float) s; }
}

inline int rot_threads() { const char* e = getenv("TRIM_DADE_ROT_THREADS"); int t = e ? atoi(e) : 1; return t > 0 ? t : 1; }
inline void set_base(const float* data, size_t n) {
    rbase.assign(n * D, 0.f);
    const int nt = rot_threads();
    #pragma omp parallel for schedule(static) num_threads(nt)
    for (long long i = 0; i < (long long) n; i++) rotate(data + (size_t) i * D, rbase.data() + (size_t) i * D);
    fprintf(stderr, "[dade] rotated %zu base vectors into DADE's basis\n", n);
}

inline void set_query(const float* q) { rquery.resize(D); rotate(q, rquery.data()); }

inline float ratio(size_t i) { return (float) (cdf[i] / cdf[D]) * (1.f + eps[i]) * (1.f + eps[i]); }

inline float test(float thr, const float* c, const float* q, bool& rejected) {
    rejected = false; tot_tests++;
    float res = 0.f; size_t i = 0;
    const bool inf_thr = !(thr < std::numeric_limits<float>::max() * 0.5f);
    while (i < D) {
        const size_t chk = std::min((size_t) delta_d, D - i);
        for (size_t j = 0; j < chk; j++) { const float t = c[i + j] - q[i + j]; res += t * t; }
        i += chk;
        if (!inf_thr && i < D && res >= thr * ratio(i)) { rejected = true; tot_rejects++; tot_dims += i; return res; }
    }
    tot_dims += D; return res;
}
struct ExitReport { ~ExitReport() { unsigned long long t = all_tests + tot_tests, r = all_rejects + tot_rejects, d = all_dims + tot_dims; if (enabled && t) fprintf(stderr, "[dade] tests %llu rejected %llu (%.2f %%) mean dims %.1f of %zu\n", t, r, 100.0 * r / t, (double) d / t, D); } };
inline ExitReport exit_report;
}
