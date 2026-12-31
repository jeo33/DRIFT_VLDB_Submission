#include "hnswlib/hnswlib.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <sys/resource.h>
#include <omp.h>
static double user_us() { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_utime.tv_sec * 1e6 + r.ru_utime.tv_usec; }
static std::vector<float> read_fvecs(const char* p, int& d, long& n) {
    FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fread(&d, 4, 1, f); fseek(f, 0, SEEK_END); n = ftell(f) / (4 + 4L * d); fseek(f, 0, SEEK_SET);
    std::vector<float> v((size_t)n * d); for (long i = 0; i < n; i++) { int dd; fread(&dd, 4, 1, f); fread(&v[(size_t)i * d], 4, d, f); } fclose(f); return v; }
static std::vector<int> read_ivecs(const char* p, int& d, long& n) {
    FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fread(&d, 4, 1, f); fseek(f, 0, SEEK_END); n = ftell(f) / (4 + 4L * d); fseek(f, 0, SEEK_SET);
    std::vector<int> v((size_t)n * d); for (long i = 0; i < n; i++) { int dd; fread(&dd, 4, 1, f); fread(&v[(size_t)i * d], 4, d, f); } fclose(f); return v; }
int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: base query gt K efs [nq] [M] [efC] [threads]\n"); return 1; }
    int D, gd; long N, nq, ng; auto X = read_fvecs(argv[1], D, N); auto Q = read_fvecs(argv[2], D, nq); auto G = read_ivecs(argv[3], gd, ng);
    size_t K = atoi(argv[4]); std::vector<size_t> efs; for (char* t = strtok(argv[5], ","); t; t = strtok(nullptr, ",")) efs.push_back(atoi(t));
    if (argc > 6 && atol(argv[6]) > 0) nq = std::min(nq, atol(argv[6]));
    size_t M = argc > 7 ? atoi(argv[7]) : 16, efC = argc > 8 ? atoi(argv[8]) : 500; int thr = argc > 9 ? atoi(argv[9]) : 32;
    fprintf(stderr, "[cfg] N=%ld D=%d nq=%ld K=%zu M=%zu efC=%zu\n", N, D, nq, K, M, efC);
    hnswlib::L2Space space(D);
    auto* alg = new hnswlib::HierarchicalNSW<float>(&space, N, M, efC, 100UL, false, true);
    auto t0 = std::chrono::steady_clock::now();
    alg->addPoint(X.data(), 0);
    #pragma omp parallel for num_threads(thr) schedule(dynamic, 256)
    for (long i = 1; i < N; i++) alg->addPoint(X.data() + (size_t)i * D, i);
    fprintf(stderr, "[build] %.0f s with %d threads (untimed)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), thr);
    if (const char* w = getenv("QPS_WARMUP")) { double s = atof(w); auto a = std::chrono::steady_clock::now(); volatile double x = 1; while (std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count() < s) x = x * 1.000001 + 1; }
    printf("# method ef tri_ef recall_pct qps\n");
    for (size_t ef : efs) {
        alg->setEf(ef);
        size_t settings[4] = {0, ef - 1, ef / 2, K};
        const char* names[4] = {"TriHNSW-off(HNSW)", "TriHNSW-lossless", "TriHNSW-ef/2", "TriHNSW-K"};
        const char* want = getenv("TRI_VARIANTS");
        for (int s = 0; s < 4; s++) {
            if (s == 3 && K >= ef / 2) continue;
            if (want) { const char* key[4] = {"off", "lossless", "ef/2", "K"}; if (!strstr(want, key[s])) continue; }
            size_t hit = 0; double us = 0;
            for (long i = 0; i < nq; i++) {
                double a = user_us(); auto res = alg->searchKnn(Q.data() + (size_t)i * D, K, nullptr, settings[s]); us += user_us() - a;
                std::vector<int> gt(G.begin() + (size_t)i * gd, G.begin() + (size_t)i * gd + K); std::sort(gt.begin(), gt.end());
                while (!res.empty()) { if (std::binary_search(gt.begin(), gt.end(), (int)res.top().second)) hit++; res.pop(); }
            }
            printf("%-18s %5zu %6zu %8.4f %9.2f\n", names[s], ef, settings[s], 100.0 * hit / (double)(nq * K), 1e6 * nq / us); fflush(stdout);
        }
    }
    return 0;
}
