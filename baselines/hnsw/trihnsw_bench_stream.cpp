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
static double mem_avail_gb() {
    FILE* f = fopen("/proc/meminfo", "r"); char k[64]; long v; char u[16]; double r = -1;
    while (f && fscanf(f, "%63s %ld %15s", k, &v, u) == 3) if (!strcmp(k, "MemAvailable:")) { r = v * 1024.0 / 1e9; break; }
    if (f) fclose(f); return r; }
static double rss_gb() {
    FILE* f = fopen("/proc/self/status", "r"); char line[256]; double r = -1;
    while (f && fgets(line, sizeof line, f)) if (!strncmp(line, "VmRSS:", 6)) { r = atol(line + 6) * 1024.0 / 1e9; break; }
    if (f) fclose(f); return r; }
int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: base query gt \"K:efs;K:efs\" outprefix [nq] [M] [efC] [threads]\n"); return 1; }
    int D, gd; long N, nq, ng; auto Q = read_fvecs(argv[2], D, nq); auto G = read_ivecs(argv[3], gd, ng);
    std::vector<std::pair<size_t, std::vector<size_t>>> runs;
    { const std::string spec = argv[4]; size_t p = 0;
      while (p < spec.size()) {
          size_t q = spec.find(';', p); if (q == std::string::npos) q = spec.size();
          const std::string piece = spec.substr(p, q - p); const size_t c = piece.find(':');
          if (c == std::string::npos) { fprintf(stderr, "bad run spec '%s' (want K:ef,ef,..)\n", piece.c_str()); return 1; }
          std::vector<size_t> efs; size_t s = c + 1;
          while (s < piece.size()) { size_t e = piece.find(',', s); if (e == std::string::npos) e = piece.size(); efs.push_back(atol(piece.substr(s, e - s).c_str())); s = e + 1; }
          runs.push_back({(size_t)atol(piece.substr(0, c).c_str()), efs}); p = q + 1; } }
    const std::string outp = argv[5];
    if (argc > 6 && atol(argv[6]) > 0) nq = std::min(nq, atol(argv[6]));
    size_t M = argc > 7 ? atoi(argv[7]) : 16, efC = argc > 8 ? atoi(argv[8]) : 500; int thr = argc > 9 ? atoi(argv[9]) : 32;
    const long CHUNK = getenv("CHUNK") ? atol(getenv("CHUNK")) : 1000000; const double guard = getenv("MEM_GUARD_GB") ? atof(getenv("MEM_GUARD_GB")) : 3.0;
    FILE* fb = fopen(argv[1], "rb"); if (!fb) { perror(argv[1]); return 1; }
    int Db; fread(&Db, 4, 1, fb); fseek(fb, 0, SEEK_END); N = ftell(fb) / (4 + 4L * Db); fseek(fb, 0, SEEK_SET);
    if (Db != D) { fprintf(stderr, "base D=%d != query D=%d\n", Db, D); return 1; }
    fprintf(stderr, "[cfg] N=%ld D=%d nq=%ld runs=%zu M=%zu efC=%zu chunk=%ld guard=%.1f GB avail=%.1f GB\n", N, D, nq, runs.size(), M, efC, CHUNK, guard, mem_avail_gb());
    hnswlib::L2Space space(D);
    auto* alg = new hnswlib::HierarchicalNSW<float>(&space, N, M, efC, 100UL, false, true);
    std::vector<float> buf((size_t)std::min(CHUNK, N) * D);
    auto t0 = std::chrono::steady_clock::now();
    for (long s = 0; s < N; s += CHUNK) {
        long n = std::min(CHUNK, N - s);
        for (long i = 0; i < n; i++) { int dd; if (fread(&dd, 4, 1, fb) != 1 || dd != D || fread(&buf[(size_t)i * D], 4, D, fb) != (size_t)D) { fprintf(stderr, "read error at %ld\n", s + i); return 1; } }
        long i0 = 0;
        if (s == 0) { alg->addPoint(buf.data(), 0); i0 = 1; }
        #pragma omp parallel for num_threads(thr) schedule(dynamic, 256)
        for (long i = i0; i < n; i++) alg->addPoint(buf.data() + (size_t)i * D, s + i);
        double av = mem_avail_gb();
        if ((s / CHUNK) % 10 == 0 || s + n == N) fprintf(stderr, "[build] %ld/%ld  %.0f s  rss %.1f GB  avail %.1f GB\n", s + n, N, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), rss_gb(), av);
        if (av >= 0 && av < guard) { fprintf(stderr, "[guard] MemAvailable %.1f GB < %.1f GB -> abort\n", av, guard); return 3; }
    }
    fclose(fb); std::vector<float>().swap(buf);
    fprintf(stderr, "[build] %.0f s with %d threads (untimed)  rss %.1f GB  avail %.1f GB\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), thr, rss_gb(), mem_avail_gb());
    for (auto& run : runs) {
        const size_t K = run.first; std::string op = outp + "_K" + std::to_string(K) + ".out";
        FILE* out = fopen(op.c_str(), "w"); if (!out) { perror(op.c_str()); return 1; }
        if (const char* w = getenv("QPS_WARMUP")) { double s = atof(w); auto a = std::chrono::steady_clock::now(); volatile double x = 1; while (std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count() < s) x = x * 1.000001 + 1; }
        fprintf(out, "# method ef tri_ef recall_pct qps\n");
        for (size_t ef : run.second) {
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
                fprintf(out, "%-18s %5zu %6zu %8.4f %9.2f\n", names[s], ef, settings[s], 100.0 * hit / (double)(nq * K), 1e6 * nq / us); fflush(out);
            }
        }
        fclose(out); fprintf(stderr, "[done] K=%zu -> %s\n", K, op.c_str());
    }
    return 0;
}
