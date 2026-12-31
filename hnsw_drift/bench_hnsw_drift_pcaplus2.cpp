
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <random>
#include <queue>
#include <algorithm>
#include <sys/resource.h>

#define COUNT_DIMENSION

#include "hnswlib/hnswlib.h"
#include "matrix.h"
#include "utils.h"

using std::vector;
using std::string;

static double now_user_us() {
    struct rusage ru; getrusage(RUSAGE_SELF, &ru);
    return ru.ru_utime.tv_sec * 1e6 + ru.ru_utime.tv_usec;
}

struct Sidecar {
    size_t P = 0, NW = 0, C = 0, stride = 0, N = 0;
    vector<char>  slots;
    vector<float> R;
    vector<float> cent;
    vector<float> Rc;
    double mb() const { return slots.size() / 1e6; }
};

template <class T>
static void permute_to_internal(hnswlib::HierarchicalNSW<float>* alg, std::vector<T>& a,
                                size_t stride, const char* what) {
    size_t N = alg->cur_element_count;
    if (a.size() < N * stride) { fprintf(stderr, "[perm] %s too small, skipped\n", what); return; }
    std::vector<T> out(N * stride);
    size_t moved = 0;
    #pragma omp parallel for schedule(static) reduction(+:moved)
    for (long long i = 0; i < (long long)N; i++) {
        size_t lbl = (size_t)alg->getExternalLabel((hnswlib::tableint)i);
        if (lbl != (size_t)i) moved++;
        memcpy(out.data() + (size_t)i * stride, a.data() + lbl * stride, stride * sizeof(T));
    }
    a.swap(out);
    fprintf(stderr, "[perm] %s reindexed to internal ids (%zu/%zu displaced)\n", what, moved, N);
}

static void build_sidecar(Sidecar& sc, const float* X, size_t N, size_t D,
                          const float* cent, size_t C, size_t P, unsigned seed) {
    sc.P = P; sc.NW = (P + 63) / 64; sc.C = C; sc.N = N;
    sc.stride = ((16 + 8 * sc.NW) + 31) / 32 * 32;
    sc.cent.assign(cent, cent + C * D);
    std::mt19937 rng(seed); std::normal_distribution<float> g(0.f, 1.f);
    sc.R.resize(P * D);
    for (size_t i = 0; i < P * D; i++) sc.R[i] = g(rng);

    sc.slots.assign(N * sc.stride, 0);
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)N; i++) {
        const float* x = X + (size_t)i * D;
        float bd = 1e30f; uint32_t bc = 0;
        for (size_t c = 0; c < C; c++) {
            const float* cc = cent + c * D; float s = 0.f;
            for (size_t j = 0; j < D; j++) { float t = x[j] - cc[j]; s += t * t; }
            if (s < bd) { bd = s; bc = (uint32_t)c; }
        }
        char* slot = sc.slots.data() + (size_t)i * sc.stride;
        *(float*)(slot)     = std::sqrt(bd);
        *(float*)(slot + 4) = bd;
        *(uint32_t*)(slot + 8) = bc;
        uint64_t* code = (uint64_t*)(slot + 16);
        const float* cc = cent + (size_t)bc * D;
        for (size_t p = 0; p < P; p++) {
            const float* r = sc.R.data() + p * D; float dot = 0.f;
            for (size_t j = 0; j < D; j++) dot += r[j] * (x[j] - cc[j]);
            if (dot >= 0.f) code[p >> 6] |= (uint64_t(1) << (p & 63));
        }
    }
    sc.Rc.assign(C * P, 0.f);
    #pragma omp parallel for schedule(static)
    for (long long c = 0; c < (long long)C; c++)
        for (size_t p = 0; p < P; p++) {
            const float* r = sc.R.data() + p * D; const float* cc = cent + (size_t)c * D;
            float s = 0.f; for (size_t j = 0; j < D; j++) s += r[j] * cc[j];
            sc.Rc[(size_t)c * P + p] = s;
        }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <data dir> <ds> [K=100] [nq=0] [ef list] [delta list] [P=128] [methods]\n", argv[0]);
        return 1;
    }
    string data = argv[1];
    string ds   = argv[2];
    size_t K    = argc > 3 ? atoi(argv[3]) : 100;
    size_t NQ   = argc > 4 ? atoi(argv[4]) : 0;
    string efs_s= argc > 5 ? argv[5] : "100,200,300,500,700,1000,1500";
    string dls  = argc > 6 ? argv[6] : "0.30,0.20,0.15,0.10";
    size_t P    = argc > 7 ? atoi(argv[7]) : 128;
    string methods = argc > 8 ? argv[8] : "0,1,2,3,4,5,6";
    const char* wd = getenv("WORK_DIR");
    string work = wd ? string(wd) : data;

    auto split = [](const string& s, char sep) {
        vector<string> out; size_t pos = 0;
        while (pos <= s.size()) { size_t c = s.find(sep, pos);
            string t = s.substr(pos, c == string::npos ? string::npos : c - pos);
            if (!t.empty()) out.push_back(t);
            if (c == string::npos) break; pos = c + 1; }
        return out;
    };
    vector<size_t> efs; for (auto& t : split(efs_s, ',')) efs.push_back(atoi(t.c_str()));
    vector<float> deltas; for (auto& t : split(dls, ',')) deltas.push_back(atof(t.c_str()));
    vector<int> meths; for (auto& t : split(methods, ',')) meths.push_back(atoi(t.c_str()));

    Matrix<float>    Q((char*)(data + "/" + ds + "_query.fvecs").c_str());
    Matrix<unsigned> G((char*)(data + "/" + ds + "_groundtruth.ivecs").c_str());
    Matrix<float>    Pm((char*)(data + "/P.fvecs").c_str());
    Matrix<float>    Om((char*)(data + "/O.fvecs").c_str());
    Matrix<float>    Lm((char*)(data + "/LMD.fvecs").c_str());
    Matrix<float>    Em((char*)(data + "/E/0.10.fvecs").c_str());
    Matrix<float>    Cm((char*)(data + "/" + ds + "_centroid_1000.fvecs").c_str());
    Matrix<float>    Rm((char*)(data + "/RTIVA_P_full.fvecs").c_str());
    Matrix<float>    Lp((char*)(data + "/RTIVA_LMD_full.fvecs").c_str());
    Matrix<float>    Ep((char*)(data + "/RTIVA_E/0.10.fvecs").c_str());
    size_t D = Q.d, nq = NQ ? std::min((size_t)Q.n, NQ) : (size_t)Q.n, C = Cm.n;
    dade::D = D;
    fprintf(stderr, "[cfg] D=%zu nq=%zu K=%zu nlist=%zu P=%zu\n", D, nq, K, C, P);

    vector<std::vector<unsigned>> gt(nq);
    for (size_t i = 0; i < nq; i++) { gt[i].assign(G.data + i * G.d, G.data + i * G.d + K); std::sort(gt[i].begin(), gt[i].end()); }
    auto recall_of = [&](std::priority_queue<std::pair<float, hnswlib::labeltype>>& r, size_t qi) {
        size_t hit = 0; auto tmp = r;
        while (!tmp.empty()) { unsigned id = (unsigned)tmp.top().second; tmp.pop();
            if (std::binary_search(gt[qi].begin(), gt[qi].end(), id)) hit++; }
        return hit;
    };

    auto rotate = [&](Matrix<float>& M, double& us_per_query) {
        Matrix<float> best; double bestus = 1e30;
        for (int r = 0; r < 5; r++) { StopW sw; Matrix<float> R = mul(Q, M); double u = sw.getElapsedTimeMicro();
            if (u < bestus) { bestus = u; best = R; } }
        us_per_query = bestus / Q.n; return best;
    };
    double rot_O_us = 0, rot_P_us = 0;
    Matrix<float> QO = rotate(Om, rot_O_us);
    Matrix<float> QP = rotate(Pm, rot_P_us);
    double rot_R_us = 0; Matrix<float> QR = rotate(Rm, rot_R_us);
    fprintf(stderr, "[cfg] rotation us/query: O=%.2f P=%.2f R(pooled)=%.2f\n", rot_O_us, rot_P_us, rot_R_us);

    auto project = [&](const std::vector<float>& G, size_t P, const float* Qrot, double& us_per_query) {
        std::vector<float> best((size_t)nq * P), cur((size_t)nq * P); double bestus = 1e30;
        for (int r = 0; r < 5; r++) { StopW sw;
            for (size_t i = 0; i < nq; i++) for (size_t p = 0; p < P; p++) { const float* g = G.data() + p * D; const float* q = Qrot + i * D; float s = 0.f; for (size_t j = 0; j < D; j++) s += g[j] * q[j]; cur[i * P + p] = s; }
            double u = sw.getElapsedTimeMicro(); if (u < bestus) { bestus = u; best.swap(cur); } }
        us_per_query = bestus / nq; return best;
    };
    hnswlib::L2Space space(D);
    struct Loaded { hnswlib::HierarchicalNSW<float>* alg = nullptr; };
    auto load = [&](const string& prefix) {
        string p = work + "/" + prefix + ds + "_ef500_M16.index";
        fprintf(stderr, "[load] %s\n", p.c_str());
        return new hnswlib::HierarchicalNSW<float>(&space, p, false);
    };

    bool need_raw = false, need_O = false, need_P = false, need_R = false;
    for (int m : meths) {
        if (m == 0 || m == 5 || m == 9) need_raw = true;
        if (m == 1 || m == 2) need_O = true;
        if (m == 3 || m == 4 || m == 6 || m == 13) need_P = true;
        if (m == 7 || m == 8 || m == 10 || m == 11 || m == 12) need_R = true;
    }
    hnswlib::HierarchicalNSW<float> *A_raw = need_raw ? load("") : nullptr;
    hnswlib::HierarchicalNSW<float> *A_O   = need_O   ? load("O") : nullptr;
    hnswlib::HierarchicalNSW<float> *A_P   = need_P   ? load("P") : nullptr;
    const bool SORTED = getenv("PCA_SORTED") != nullptr;
    const bool need_Ps = SORTED && (std::find(meths.begin(), meths.end(), 6) != meths.end() || std::find(meths.begin(), meths.end(), 13) != meths.end());
    Matrix<float> Pms, Lms, Ems, QPs; double rot_Ps_us = 0; hnswlib::HierarchicalNSW<float> *A_Ps = nullptr;
    if (need_Ps) {
        const string sd = data + "/PCA_sorted";
        Pms = Matrix<float>((char*)(sd + "/P.fvecs").c_str()); Lms = Matrix<float>((char*)(sd + "/LMD.fvecs").c_str());
        Ems = Matrix<float>((char*)(sd + "/E/0.10.fvecs").c_str()); Matrix<unsigned> perm((char*)(sd + "/perm.ivecs").c_str());
        if (Pms.n != D || Pms.d != D || Lms.d != D || Ems.d != D || perm.d != D) { fprintf(stderr, "[sorted] bad PCA_sorted files\n"); return 1; }
        for (size_t j = 1; j < D; j++) if (Lms.data[j] > Lms.data[j - 1] * (1.f + 1e-6f)) { fprintf(stderr, "[sorted] LMD not descending at %zu\n", j); return 1; }
        QPs = rotate(Pms, rot_Ps_us);
        A_Ps = load("P");
        const size_t NP = A_Ps->cur_element_count;
        #pragma omp parallel
        { std::vector<float> tmp(D);
          #pragma omp for schedule(static)
          for (long long i = 0; i < (long long)NP; i++) { float* v = (float*)A_Ps->getDataByInternalId((hnswlib::tableint)i);
              for (size_t j = 0; j < D; j++) tmp[j] = v[perm.data[j]]; memcpy(v, tmp.data(), D * sizeof(float)); } }
        fprintf(stderr, "[sorted] P graph copy: %zu stored vectors permuted into descending-eigenvalue order; query rotation %.2f us\n", NP, rot_Ps_us);
    }
    hnswlib::HierarchicalNSW<float> *A6 = SORTED ? A_Ps : A_P; Matrix<float>& P6 = SORTED ? Pms : Pm;
    hnswlib::HierarchicalNSW<float> *A_R   = nullptr;
    if (need_R && getenv("R_FROM_RAW")) {
        A_R = load("");
        const size_t NR = A_R->cur_element_count;
        #pragma omp parallel
        {
            std::vector<float> tmp(D);
            #pragma omp for schedule(static)
            for (long long i = 0; i < (long long)NR; i++) {
                float* v = (float*)A_R->getDataByInternalId((hnswlib::tableint)i);
                for (size_t c = 0; c < D; c++) { double acc = 0; for (size_t r = 0; r < D; r++) acc += (double)v[r] * Rm.data[r * D + c]; tmp[c] = (float)acc; }
                memcpy(v, tmp.data(), D * sizeof(float));
            }
        }
        fprintf(stderr, "[rg] pooled-frame graph = raw graph topology, %zu stored vectors rotated by RTIVA_P_full\n", NR);
    } else if (need_R) A_R = load("R");

    Sidecar sc_raw, sc_P;
    bool has5 = std::find(meths.begin(), meths.end(), 5) != meths.end();
    if (has5) {
        Matrix<float> X((char*)(data + "/" + ds + "_base.fvecs").c_str());
        fprintf(stderr, "[sidecar] raw frame ...\n");
        build_sidecar(sc_raw, X.data, X.n, D, Cm.data, C, P, 12345);
        permute_to_internal(A_raw, sc_raw.slots, sc_raw.stride, "sidecar(raw)");
        if (getenv("DRIFT_INLINE")) { A_raw->inlineDriftSlots(sc_raw.slots.data(), sc_raw.stride, sc_raw.stride); fprintf(stderr, "[inline] sc_raw: neighbour slots copied into level-0 records (%zu B/record)\n", A_raw->size_data_per_element_); }
        if (getenv("DRIFT_TWOPASS")) { A_raw->setDriftTwoPass(true); }
        if (getenv("DRIFT_PLUS")) { A_raw->setDriftPlus(true, K); }
    }
    Sidecar sc_R; bool recslot_pending = false;
    if (std::find(meths.begin(), meths.end(), 8) != meths.end()) {
        Matrix<float> XR((char*)(work + "/R" + ds + "_base.fvecs").c_str());
        Matrix<float> CR = mul(Cm, Rm);
        fprintf(stderr, "[sidecar] pooled-residual frame ...\n");
        build_sidecar(sc_R, XR.data, XR.n, D, CR.data, C, P, 12345);
        permute_to_internal(A_R, sc_R.slots, sc_R.stride, "sidecar(pooled)");
        if (getenv("DRIFT_INLINE")) { A_R->inlineDriftSlots(sc_R.slots.data(), sc_R.stride, sc_R.stride); fprintf(stderr, "[inline] sc_R: neighbour slots copied into level-0 records (%zu B/record)\n", A_R->size_data_per_element_); }
        if (getenv("DRIFT_RECSLOT")) {
            recslot_pending = true; }
        if (getenv("DRIFT_TWOPASS")) { A_R->setDriftTwoPass(true); fprintf(stderr, "[twopass] gate -> touch survivors -> DCO\n"); }
        if (getenv("DRIFT_PLUS")) { A_R->setDriftPlus(true, K); fprintf(stderr, "[plus] K-th threshold, pruned/rejected pushed by estimate, K exact answers\n"); }
    }
    if (recslot_pending) {
        if (getenv("DRIFT_SLOTFRONT")) A_R->recordDriftSlotsFront(sc_R.slots.data(), sc_R.stride);
        else A_R->recordDriftSlots(sc_R.slots.data(), sc_R.stride);
        std::vector<char>().swap(sc_R.slots);
        fprintf(stderr, "[recslot] sc_R: each vector's own slot appended to its level-0 record (%zu B/record, slot at +%zu); side table freed\n",
                A_R->size_data_per_element_, A_R->recslot_off_);
    }
    bool recslotP_pending = false;
    if (std::find(meths.begin(), meths.end(), 6) != meths.end()) {
        const size_t NP = A6->cur_element_count;
        std::vector<float> XPg(NP * D);
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < (long long)NP; i++) {
            size_t lbl = (size_t)A6->getExternalLabel((hnswlib::tableint)i);
            memcpy(XPg.data() + lbl * D, A6->getDataByInternalId((hnswlib::tableint)i), D * sizeof(float));
        }
        Matrix<float> CP = mul(Cm, P6);
        fprintf(stderr, "[sidecar] P-rotated frame (%s order, base gathered from the graph, %zu vectors) ...\n", SORTED ? "sorted" : "official", NP);
        build_sidecar(sc_P, XPg.data(), NP, D, CP.data, C, P, 12345);
        {   std::vector<double> mu(D, 0.0); for (size_t i = 0; i < NP; i++) for (size_t j = 0; j < D; j++) mu[j] += XPg[i * D + j];
            for (auto& v : mu) v /= (double)NP;
            double sres = 0, stot = 0; for (size_t i = 0; i < NP; i += 97) { sres += *(const float*)(sc_P.slots.data() + i * sc_P.stride + 4);
                double t = 0; for (size_t j = 0; j < D; j++) { double u = XPg[i * D + j] - mu[j]; t += u * u; } stot += t; }
            fprintf(stderr, "[frame] P-frame nearest-centroid / to-mean distance^2 ratio = %.3f (sampled)\n", sres / stot); }
        permute_to_internal(A6, sc_P.slots, sc_P.stride, "sidecar(P-frame)");
        if (getenv("DRIFT_RECSLOT")) recslotP_pending = true;
        if (getenv("DRIFT_TWOPASS")) { A6->setDriftTwoPass(true); }
        if (getenv("DRIFT_PLUS")) { A6->setDriftPlus(true, K); }
    }
    if (recslotP_pending) {
        if (getenv("DRIFT_SLOTFRONT")) A6->recordDriftSlotsFront(sc_P.slots.data(), sc_P.stride); else A6->recordDriftSlots(sc_P.slots.data(), sc_P.stride);
        std::vector<char>().swap(sc_P.slots);
        fprintf(stderr, "[recslot] sc_P: %s (%zu B/record, slot at +%zu, data at +%zu)\n", A6->slotfront_ ? "slot right before the 64 B-aligned vector" : "slot after the label",
                A6->size_data_per_element_, A6->recslot_off_, A6->offsetData_);
    }
    fprintf(stderr, "[sidecar] done: raw %.1f MB, P-frame %.1f MB (stride %zu B/node)\n",
            sc_raw.mb(), sc_P.mb(), sc_raw.stride ? sc_raw.stride : sc_P.stride);

    vector<float> pq_cent; vector<uint8_t> pq_codes; size_t pq_m = 0, pq_ksub = 0, pq_dsub = 0;
    if (std::find(meths.begin(), meths.end(), 9) != meths.end()) {
        FILE* f = fopen((work + "/" + ds + "_pq_centroids.bin").c_str(), "rb");
        if (!f) { fprintf(stderr, "missing PQ codebook (run train_pq.py)\n"); return 1; }
        int mm, kk, dd; if (fread(&mm,4,1,f)!=1||fread(&kk,4,1,f)!=1||fread(&dd,4,1,f)!=1) return 1;
        pq_m = mm; pq_ksub = kk; pq_dsub = dd; pq_cent.resize((size_t)mm*kk*dd);
        if (fread(pq_cent.data(), 4, pq_cent.size(), f) != pq_cent.size()) return 1;
        fclose(f);
        f = fopen((work + "/" + ds + "_pq_codes.bin").c_str(), "rb");
        long long NN; int m2; if (fread(&NN,8,1,f)!=1||fread(&m2,4,1,f)!=1) return 1;
        pq_codes.resize((size_t)NN * m2);
        if (fread(pq_codes.data(), 1, pq_codes.size(), f) != pq_codes.size()) return 1;
        fclose(f);
        permute_to_internal(A_raw, pq_codes, pq_m, "pq codes");
        fprintf(stderr, "[pq] m=%zu ksub=%zu dsub=%zu codes=%.1f MB (%zu B/vector)\n",
                pq_m, pq_ksub, pq_dsub, pq_codes.size()/1e6, pq_m);
    }

    printf("# method ef delta recall_pct qps dims dist_calc gate_cand gate_pruned prune_pct clusters_per_query\n");

    auto run = [&](const char* name, hnswlib::HierarchicalNSW<float>* alg, const float* queries,
                   int adaptive, double rot_us, float delta, const float* gq = nullptr, size_t gP = 0) {
        for (size_t ef : efs) {
            alg->setEf(ef);
            dade::clear();
            alg->drift_cand_ = alg->drift_pruned_ = alg->drift_clusters_ = 0;
            alg->drift_pop_exact_ = 0;
            if (adaptive == 7 || adaptive == 12) alg->setDriftDelta(delta);
            if (alg->drift_diag_) alg->driftDiagReset();
            size_t correct = 0;
            double t0, t1, total_us = 0;
            for (size_t i = 0; i < nq; i++) {
                if (gq) alg->setDriftQueryProjection(gq + i * gP);
                t0 = now_user_us();
                auto res = alg->searchKnn((void*)(queries + i * D), K, adaptive);
                t1 = now_user_us();
                total_us += (t1 - t0);
                correct += recall_of(res, i);
            }
            double us_q = total_us / nq + rot_us;
            double qps  = us_q > 0 ? 1e6 / us_q : 0;
            double rec  = 100.0 * correct / (double)(nq * K);
            double pr   = alg->drift_cand_ ? 100.0 * alg->drift_pruned_ / alg->drift_cand_ : 0.0;
            printf("%-20s %5zu %5.2f %8.4f %9.2f %14llu %12llu %11llu %11llu %7.2f %8.1f\n",
                   name, ef, (adaptive == 7 || adaptive == 12) ? delta : 0.0f, rec, qps,
                   (unsigned long long)(dade::tot_dimension + dade::tot_full_dist * D),
                   (unsigned long long)dade::tot_dist_calculation,
                   alg->drift_cand_, alg->drift_pruned_, pr,
                   (double)alg->drift_clusters_ / nq);
            if (alg->drift_diag_) fprintf(stderr, "[diag] %s ef=%zu delta=%.4f recall=%.4f gated=%llu accepted=%llu fp_at_delta=%llu q99=%.3f q999=%.3f q9999=%.3f max=%.3f\n",
                name, ef, delta, rec, alg->diag_gated_, alg->diag_acc_, alg->diag_fp_, alg->driftDiagQuantile(0.99), alg->driftDiagQuantile(0.999), alg->driftDiagQuantile(0.9999), alg->driftDiagMax());
            if (alg->drift_pop_exact_) fprintf(stderr, "[plus] %s ef=%zu delta=%.2f: estimate-keyed pops settled per query %.1f\n", name, ef, delta, (double)alg->drift_pop_exact_ / nq);
            fflush(stdout);
        }
    };

    auto set_ads  = [&]{ dade::first_check = 0; dade::USE_PCA = false; dade::epsilon.clear(); dade::lmds.clear(); dade::cdf_lmd.clear(); dade::epsilon0 = 2.1; };
    auto set_pool = [&]{ dade::first_check = getenv("POOL_FIRST_CP") ? (unsigned)atoi(getenv("POOL_FIRST_CP")) : 0u;
                         dade::USE_PCA = true; dade::epsilon.clear(); dade::lmds.clear(); dade::cdf_lmd.clear();
                         dade::epsilon.push_back(1.0e10);
                         for (size_t i = 0; i < D; i++) { dade::lmds.push_back(Lp.data[i]); dade::epsilon.push_back(Ep.data[i]); }
                         dade::compute_cdf_lmd(); };
    auto set_dade_s = [&]{ dade::first_check = 0; dade::USE_PCA = true; dade::epsilon.clear(); dade::lmds.clear(); dade::cdf_lmd.clear();
                         dade::epsilon.push_back(1.0e10);
                         for (size_t i = 0; i < D; i++) { dade::lmds.push_back(Lms.data[i]); dade::epsilon.push_back(Ems.data[i]); }
                         dade::compute_cdf_lmd(); };
    auto set_dade = [&]{ dade::first_check = 0; dade::USE_PCA = true; dade::epsilon.clear(); dade::lmds.clear(); dade::cdf_lmd.clear();
                         dade::epsilon.push_back(1.0e10);
                         for (size_t i = 0; i < D; i++) { dade::lmds.push_back(Lm.data[i]); dade::epsilon.push_back(Em.data[i]); }
                         dade::compute_cdf_lmd(); };

    if (const char* w = getenv("QPS_WARMUP")) {
        double secs = atof(w); if (secs > 0) { fprintf(stderr, "[warmup] %.0fs\n", secs);
            auto t0 = std::chrono::steady_clock::now(); volatile double x = 1;
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs) x = x * 1.000001 + 1; }
    }
    for (int m : meths) {
        switch (m) {
            case 0: set_ads();  run("HNSW",           A_raw, Q.data,  0, 0.0,      0); break;
            case 1: set_ads();  run("HNSW+ADS",       A_O,   QO.data, 2, rot_O_us, 0); break;
            case 2: set_ads();  run("HNSW+ADS+",      A_O,   QO.data, 1, rot_O_us, 0); break;
            case 3: set_dade(); run("HNSW+DADE",      A_P,   QP.data, 2, rot_P_us, 0); break;
            case 4: set_dade(); run("HNSW+DADE+",     A_P,   QP.data, 1, rot_P_us, 0); break;
            case 11: set_pool(); run("HNSW+poolEE+",   A_R,  QR.data, 1, rot_R_us, 0); break;
            case 5: { set_ads();
                    A_raw->setDRIFT(P, C, sc_raw.slots.data(), sc_raw.stride,
                                    sc_raw.R.data(), sc_raw.cent.data(), sc_raw.Rc.data(), 0.3f, false);
                    double g5_us = 0; auto GQ5 = project(sc_raw.R, P, Q.data, g5_us); fprintf(stderr, "[cfg] gate projection us/query (raw): %.2f\n", g5_us);
                    for (float d : deltas) run(getenv("DRIFT_PLUS") ? "DRIFT-HNSW-plus" : getenv("DRIFT_TWOPASS") ? "DRIFT-HNSW-inl-2p" : (getenv("DRIFT_INLINE") ? "DRIFT-HNSW-inl" : "DRIFT-HNSW"), A_raw, Q.data, 7, g5_us, d, GQ5.data(), P);
                    break; }
            case 7: set_pool(); run("HNSW+poolEE",   A_R,   QR.data, 2, rot_R_us, 0); break;
            case 10: set_ads(); run(getenv("R_FROM_RAW") ? "HNSW(R-graph-rg)" : "HNSW(R-graph)",  A_R,   QR.data, 0, rot_R_us, 0); break;
            case 8: { set_pool();
                    A_R->setDRIFT(P, C, A_R->recslot_ ? (const char*)(A_R->data_level0_memory_ + A_R->recslot_off_) : sc_R.slots.data(),
                                  A_R->recslot_ ? A_R->size_data_per_element_ : sc_R.stride,
                                  sc_R.R.data(), sc_R.cent.data(), sc_R.Rc.data(), 0.3f, true);
                    A_R->drift_upper_ee_ = getenv("DRIFT_UPPER_EE") != nullptr; A_R->drift_diag_ = getenv("DRIFT_DIAG") != nullptr;
                    fprintf(stderr, "[rsplus] method 8: P=%zu C=%zu plus=%d upper_ee=%d diag=%d recslot=%d\n", P, C, (int)(getenv("DRIFT_PLUS") != nullptr), (int)A_R->drift_upper_ee_, (int)A_R->drift_diag_, (int)A_R->recslot_);
                    double g8_us = 0; auto GQ8 = project(sc_R.R, P, QR.data, g8_us); fprintf(stderr, "[cfg] gate projection us/query (pooled): %.2f\n", g8_us);
                    static std::string rsname = std::string("DRIFT-HNSW-full-rs-2p") + (A_R->drift_upper_ee_ ? "-ue" : "") + (A_R->slotfront_ ? "-sf" : "");
                    static std::string fcl = std::string("DRIFT-HNSW-full-plus") + (getenv("POOL_FIRST_CP") ? std::string("-fc") + getenv("POOL_FIRST_CP") : std::string("")) + (getenv("R_FROM_RAW") ? "-rg" : "");
                    fprintf(stderr, "[fc] pooled-basis early exit: first hypothesis test at %u dims\n", dade::first_check);
                    for (float d : deltas) run(getenv("DRIFT_PLUS") ? fcl.c_str() : (getenv("DRIFT_TWOPASS") && A_R->recslot_) ? rsname.c_str() : getenv("DRIFT_TWOPASS") ? "DRIFT-HNSW-full-inl-2p" : (getenv("DRIFT_INLINE") ? "DRIFT-HNSW-full-inl" : "DRIFT-HNSW-full"), A_R, QR.data, 7, rot_R_us + g8_us, d, GQ8.data(), P);
                    break; }
            case 12: { set_pool();
                    if (getenv("DRIFT_PLUS")) { fprintf(stderr, "[vp] DRIFT_PLUS is not implemented for method 12 (it always runs method 8's plain two-pass rules); unset it\n"); return 2; }
                    bool has8 = std::find(meths.begin(), meths.end(), 8) != meths.end();
                    hnswlib::HierarchicalNSW<float>* A12 = has8 ? load("R") : A_R;
                    if (has8) fprintf(stderr, "[vp] method 8 present in this run: vertex-pivot slots built on a separate copy of the R graph\n");
                    std::vector<float> Gvp((size_t)P * D);
                    { std::mt19937 rng(12345); std::normal_distribution<float> g(0.f, 1.f); for (auto& x : Gvp) x = g(rng); }
                    A12->buildVertexPivotSlots(Gvp.data(), P, 0.20f, true);
                    fprintf(stderr, "[vp] vertex-pivot records: %zu B/record = old + Gv %zu B + %zu slots x %zu B\n", A12->size_data_per_element_, P * 4, A12->maxM0_, A12->vp_slot_);
                    double g12_us = 0; auto GQ12 = project(Gvp, P, QR.data, g12_us); fprintf(stderr, "[cfg] gate projection us/query (vp): %.2f\n", g12_us);
                    for (float d : deltas) run("DRIFT-HNSW-vp-2p", A12, QR.data, 12, rot_R_us + g12_us, d, GQ12.data(), P);
                    break; }
            case 9: set_ads();
                    A_raw->setPQ(pq_m, pq_ksub, pq_dsub, pq_cent.data(), pq_codes.data(), std::max((size_t)10*K, (size_t)1));
                    run("HNSW+PQ", A_raw, Q.data, 8, 0.0, 0);
                    break;
            case 6: { if (SORTED) set_dade_s(); else set_dade();
                    A6->setDRIFT(P, C, A6->recslot_ ? (const char*)(A6->data_level0_memory_ + A6->recslot_off_) : sc_P.slots.data(),
                                 A6->recslot_ ? A6->size_data_per_element_ : sc_P.stride, sc_P.R.data(), sc_P.cent.data(), sc_P.Rc.data(), 0.3f, true);
                    A6->drift_upper_ee_ = getenv("DRIFT_UPPER_EE") != nullptr; A6->drift_diag_ = getenv("DRIFT_DIAG") != nullptr;
                    const float* Q6 = SORTED ? QPs.data : QP.data; const double rot6 = SORTED ? rot_Ps_us : rot_P_us;
                    static std::string n6 = std::string(getenv("DRIFT_PLUS") ? "DRIFT-HNSW-pca-plus" : "DRIFT-HNSW+EE") + (SORTED ? "-sorted" : "") + (A6->slotfront_ ? "-sf" : "");
                    fprintf(stderr, "[pcaplus2] method 6 %s: P=%zu C=%zu plus=%d upper_ee=%d diag=%d recslot=%d slotfront=%d sorted=%d\n", n6.c_str(), P, C,
                            (int)(getenv("DRIFT_PLUS") != nullptr), (int)A6->drift_upper_ee_, (int)A6->drift_diag_, (int)A6->recslot_, (int)A6->slotfront_, (int)SORTED);
                    double g6_us = 0; auto GQ6 = project(sc_P.R, P, Q6, g6_us); fprintf(stderr, "[cfg] gate projection us/query (P-frame): %.2f\n", g6_us);
                    for (float d : deltas) run(n6.c_str(), A6, Q6, 7, rot6 + g6_us, d, GQ6.data(), P);
                    break; }
            case 13: { if (!SORTED) { fprintf(stderr, "method 13 needs PCA_SORTED=1\n"); return 1; }
                    set_dade_s(); run("HNSW+DADE+sorted", A_Ps, QPs.data, 1, rot_Ps_us, 0); break; }
        }
    }
    return 0;
}
